//! Local typed decisions with Cloudflare's open-weight Clef-flash (9B,
//! Qwen3.5 + vision, Apache-2.0): a state (text, optionally a screenshot)
//! plus typed questions in, one calibrated probability per allowed option
//! out, from a single prefill — no text generation.
//!
//! Runs entirely on this machine (never Cloudflare's hosted API): the HF
//! release directory (`Cloudflare/clef-flash`: safetensors shards,
//! joint_head.safetensors, tokenizer.json, config.json) is memory-mapped,
//! the backbone's linear layers are quantized at load (Q4K default, cached
//! on disk when `cache_dir` is set), the embedding table and LM head stay in
//! the page cache (rows gathered per request), the vision tower and the
//! joint schema head run on the GPU in bf16. Q4K: ~4.5 GB VRAM text-only,
//! ~5.4 GB with vision; ~50 ms per text decision, ~125 ms with a 640×360
//! screenshot on an RTX 4090.
//!
//! Prompt layout and head math follow joint_schema_model.py exactly.
//! Never logs states, questions or answers.

// Prototype API: not every entry point is wired into the overlay yet.
#![allow(dead_code)]

mod head;
#[cfg(feature = "cuda")]
mod kernels;
#[cfg(not(feature = "cuda"))]
mod kernels {
    pub fn available() -> bool {
        false
    }
    pub fn gated_delta(
        _: &candle_core::Tensor,
        _: &candle_core::Tensor,
        _: &candle_core::Tensor,
        _: &candle_core::Tensor,
        _: &candle_core::Tensor,
    ) -> candle_core::Result<candle_core::Tensor> {
        candle_core::bail!("fused gated-delta kernel needs the cuda feature")
    }
}
mod text;
mod tokenizer;
mod vision;
mod weights;

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use image::RgbaImage;

pub use weights::Quant;

/// One typed question. Keys must be unique within a call.
#[derive(Clone, Debug)]
pub enum Question {
    /// Yes/no; answer options "true", "false".
    Noul { key: String, instructions: String },
    /// Named options: (id, criteria).
    Choice { key: String, instructions: String, options: Vec<(String, String)> },
    /// Ordered levels; answer options "0".."n-1".
    Score { key: String, instructions: String, levels: Vec<String> },
}

impl Question {
    pub fn noul(key: &str, instructions: &str) -> Self {
        Self::Noul { key: key.into(), instructions: instructions.into() }
    }

    pub fn choice(key: &str, instructions: &str, options: &[(&str, &str)]) -> Self {
        Self::Choice {
            key: key.into(),
            instructions: instructions.into(),
            options: options.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(),
        }
    }

    pub fn score(key: &str, instructions: &str, levels: &[&str]) -> Self {
        Self::Score { key: key.into(), instructions: instructions.into(), levels: levels.iter().map(|s| s.to_string()).collect() }
    }

    fn key(&self) -> &str {
        match self {
            Self::Noul { key, .. } | Self::Choice { key, .. } | Self::Score { key, .. } => key,
        }
    }
}

/// Probabilities for one question, in schema order (noul: true, false;
/// choice: option ids sorted; score: "0".."n-1").
#[derive(Clone, Debug)]
pub struct Answer {
    pub key: String,
    pub probs: Vec<(String, f32)>,
}

impl Answer {
    pub fn prob(&self, id: &str) -> f32 {
        self.probs.iter().find(|(o, _)| o == id).map_or(0.0, |(_, p)| *p)
    }

    /// Noul: probability of "true".
    pub fn yes(&self) -> f32 {
        self.prob("true")
    }

    pub fn best(&self) -> (&str, f32) {
        self.probs
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(("", 0.0), |(o, p)| (o.as_str(), *p))
    }

    /// Score: expected level.
    pub fn expected(&self) -> f32 {
        self.probs.iter().map(|(o, p)| o.parse::<f32>().unwrap_or(0.0) * p).sum()
    }
}

#[derive(Clone, Debug)]
pub struct DecideOptions {
    pub quant: Quant,
    /// Load the vision tower (+0.9 GB VRAM). Without it, images are refused.
    pub vision: bool,
    /// Images are resized to at most this many pixels (multiple-of-32 sides).
    pub max_image_pixels: u64,
    /// Prompt cap; the state is truncated to fit.
    pub max_tokens: usize,
    /// CPU threads for load-time quantization (each needs ~0.6 GB RAM).
    pub threads: usize,
    /// Directory for the quantized-weight cache (`clef-<quant>.qcache`,
    /// weights only). Without it every load re-quantizes (Q4K: ~1 min).
    pub cache_dir: Option<std::path::PathBuf>,
}

impl Default for DecideOptions {
    fn default() -> Self {
        Self { quant: Quant::Q4K, vision: true, max_image_pixels: 640 * 360, max_tokens: 4096, threads: 4, cache_dir: None }
    }
}

/// Wall-clock split of the last call (no content).
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    pub tokens: usize,
    pub image_tokens: usize,
    pub encode: Duration,
    pub vision: Duration,
    pub backbone: Duration,
    pub head: Duration,
}

pub struct Decider {
    dev: Device,
    tok: tokenizer::Tokenizer,
    store: weights::Store,
    text: text::TextModel,
    vision: Option<vision::VisionModel>,
    head: head::JointHead,
    ids: SpecialIds,
    opts: DecideOptions,
}

struct SpecialIds {
    vision_start: u32,
    vision_end: u32,
    image_pad: u32,
}

const SYSTEM_PROMPT: &str = "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";
const EMBED: &str = "model.language_model.embed_tokens.weight";
const LM_HEAD: &str = "lm_head.weight";

/// A question after encoding: token spans and option ids.
struct Encoded {
    ids: Vec<u32>,
    /// `(offset of the first image token, image tokens)`
    image: Option<(usize, usize)>,
    questions: Vec<EncodedQuestion>,
}

struct EncodedQuestion {
    qtype: u32,
    span: (usize, usize),
    option_spans: Vec<(usize, usize)>,
    option_ids: Vec<String>,
}

impl Decider {
    /// Loads a Clef release directory (blocking; seconds to tens of seconds).
    pub fn load(dir: &Path, opts: DecideOptions) -> Result<Self> {
        let dev = Device::new_cuda(0).context("CUDA device")?;
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("reading config.json")?)?;
        let head_cfg: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("joint_head_config.json")).context("reading joint_head_config.json")?,
        )?;
        let tok = tokenizer::Tokenizer::load(&dir.join("tokenizer.json"))?;
        let shards = weights::Store::shard_names(dir)?;
        let store = weights::Store::open(dir, &shards.iter().map(String::as_str).collect::<Vec<_>>())?;
        let cache = opts.cache_dir.as_ref().map(|d| d.join(format!("clef-{}.qcache", format!("{:?}", opts.quant).to_lowercase())));
        let text = text::TextModel::load(&store, text::TextConfig::from_json(&cfg)?, opts.quant, &dev, opts.threads, cache.as_deref())?;
        let vision = if opts.vision {
            Some(vision::VisionModel::load(&store, vision::VisionConfig::from_json(&cfg)?, &dev)?)
        } else {
            None
        };
        let head = head::JointHead::load(&dir.join("joint_head.safetensors"), &head_cfg, &dev)?;
        let special = |s: &str| tok.token_id(s).with_context(|| format!("tokenizer lacks {s}"));
        let ids = SpecialIds {
            vision_start: special("<|vision_start|>")?,
            vision_end: special("<|vision_end|>")?,
            image_pad: special("<|image_pad|>")?,
        };
        let d = Self { dev, tok, store, text, vision, head, ids, opts };
        // First call pays for cuBLAS handles, PTX loads and the NVRTC kernel.
        d.decide("warm-up", None, &[Question::noul("ok", "Is this a warm-up?")])?;
        Ok(d)
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn decide(&self, state: &str, image: Option<&RgbaImage>, questions: &[Question]) -> Result<Vec<Answer>> {
        Ok(self.decide_timed(state, image, questions)?.0)
    }

    pub fn decide_timed(&self, state: &str, image: Option<&RgbaImage>, questions: &[Question]) -> Result<(Vec<Answer>, Timings)> {
        let t0 = Instant::now();
        let mut tm = Timings::default();
        let patches = match (image, &self.vision) {
            (Some(img), Some(v)) => Some(vision::preprocess(img, &v.cfg, self.opts.max_image_pixels)?),
            (Some(_), None) => bail!("decider loaded without vision"),
            (None, _) => None,
        };
        let merge = self.vision.as_ref().map_or(2, |v| v.cfg.merge);
        let enc = self.encode(state, patches.as_ref().map(|p| p.tokens(merge)), questions)?;
        tm.tokens = enc.ids.len();
        tm.image_tokens = enc.image.map_or(0, |(_, n)| n);
        let mut embeds = self.store.rows(EMBED, &enc.ids, &self.dev)?;
        let mut positions: Vec<[u32; 3]> = (0..enc.ids.len() as u32).map(|i| [i, i, i]).collect();
        tm.encode = t0.elapsed();
        if let (Some(p), Some(v), Some((off, n))) = (&patches, &self.vision, enc.image) {
            let t = Instant::now();
            let img = v.forward(p)?.to_dtype(DType::BF16)?;
            let total = enc.ids.len();
            embeds = Tensor::cat(&[embeds.narrow(0, 0, off)?, img, embeds.narrow(0, off + n, total - off - n)?], 0)?;
            // M-RoPE: image tokens get (t, row, col) offsets from the text
            // position; text after the image resumes at start + max(h, w).
            let (lh, lw) = (p.grid_h / merge, p.grid_w / merge);
            let start = off as u32;
            for (k, pos) in positions[off..off + n].iter_mut().enumerate() {
                *pos = [start, start + (k / lw) as u32, start + (k % lw) as u32];
            }
            let resume = start + lh.max(lw) as u32;
            for (k, pos) in positions[off + n..].iter_mut().enumerate() {
                let x = resume + k as u32;
                *pos = [x, x, x];
            }
            self.dev.synchronize()?;
            tm.vision = t.elapsed();
        }
        let t = Instant::now();
        let hidden = self.text.forward(&embeds, &positions)?;
        self.dev.synchronize()?;
        tm.backbone = t.elapsed();
        let t = Instant::now();
        // Lexical option vectors: mean LM-head row over each option's tokens.
        let mut all = Vec::new();
        for q in &enc.questions {
            for &(s, e) in &q.option_spans {
                all.extend_from_slice(&enc.ids[s..e]);
            }
        }
        let rows = self.store.rows(LM_HEAD, &all, &self.dev)?.to_dtype(DType::F32)?;
        let mut off = 0;
        let mut hq = Vec::with_capacity(enc.questions.len());
        for q in &enc.questions {
            let lex = q
                .option_spans
                .iter()
                .map(|&(s, e)| {
                    let r = rows.narrow(0, off, e - s)?.mean(0)?;
                    off += e - s;
                    Ok(r)
                })
                .collect::<Result<Vec<_>>>()?;
            hq.push(head::HeadQuestion {
                qtype: q.qtype,
                span: q.span,
                option_spans: q.option_spans.clone(),
                lexical: Tensor::stack(&lex, 0)?,
            });
        }
        let logits = self.head.forward(&hidden, &hq)?;
        tm.head = t.elapsed();
        let answers = enc
            .questions
            .iter()
            .zip(questions)
            .zip(logits)
            .map(|((eq, q), l)| Answer { key: q.key().to_string(), probs: eq.option_ids.iter().cloned().zip(softmax(&l)).collect() })
            .collect();
        Ok((answers, tm))
    }

    /// `encode_record` from joint_schema_model.py (pieces tokenized
    /// separately, exactly as there).
    fn encode(&self, state: &str, image_tokens: Option<usize>, questions: &[Question]) -> Result<Encoded> {
        if questions.is_empty() {
            bail!("no questions");
        }
        let mut keys: Vec<&str> = questions.iter().map(Question::key).collect();
        keys.sort_unstable();
        if keys.windows(2).any(|w| w[0] == w[1]) {
            bail!("duplicate question key");
        }
        let t = |s: &str| self.tok.encode(s);
        let mut schema = t("\n\nSCHEMA FIELDS:\n");
        let mut qs = Vec::with_capacity(questions.len());
        for (qi, q) in questions.iter().enumerate() {
            let (kind, instr, opts): (&str, &str, Vec<(String, Option<String>)>) = match q {
                Question::Noul { instructions, .. } => (
                    "noul",
                    instructions,
                    vec![
                        ("true".into(), Some("The proposition is true or the answer is yes.".into())),
                        ("false".into(), Some("The proposition is false or the answer is no.".into())),
                    ],
                ),
                Question::Choice { instructions, options, .. } => {
                    if options.is_empty() {
                        bail!("choice question without options");
                    }
                    let mut o: Vec<_> = options.iter().map(|(id, c)| (id.clone(), Some(c.clone()))).collect();
                    o.sort_by(|a, b| a.0.cmp(&b.0));
                    ("choice", instructions, o)
                }
                Question::Score { instructions, levels, .. } => {
                    if levels.is_empty() {
                        bail!("score question without levels");
                    }
                    ("score", instructions, levels.iter().enumerate().map(|(i, l)| (i.to_string(), Some(l.clone()))).collect())
                }
            };
            let key = q.key();
            schema.extend(t(&format!("\nFIELD {}\nID: {key}\nTYPE: {kind}\nINSTRUCTION: ", qi + 1)));
            let qs0 = schema.len();
            schema.extend(t(if instr.is_empty() { key } else { instr }));
            let span = (qs0, schema.len());
            schema.extend(t("\nALLOWED OPTIONS:\n"));
            let mut option_spans = Vec::with_capacity(opts.len());
            let mut option_ids = Vec::with_capacity(opts.len());
            for (oi, (id, desc)) in opts.into_iter().enumerate() {
                schema.extend(t(&format!("OPTION {}: ", oi + 1)));
                let s0 = schema.len();
                let sem = match &desc {
                    Some(d) => format!("{{\"description\":{},\"option_id\":{}}}", json_str(d), json_str(&id)),
                    None => format!("{{\"option_id\":{}}}", json_str(&id)),
                };
                schema.extend(t(&sem));
                option_spans.push((s0, schema.len()));
                option_ids.push(id);
                schema.extend(t("\n"));
            }
            schema.extend(t("END FIELD\n"));
            qs.push(EncodedQuestion { qtype: match kind { "noul" => 0, "choice" => 1, _ => 2 }, span, option_spans, option_ids });
        }
        let mut prefix = t(&format!("<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"));
        let suffix = t("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:");
        let mut image = None;
        if let Some(n) = image_tokens {
            let off = prefix.len() + 1;
            prefix.push(self.ids.vision_start);
            prefix.extend(std::iter::repeat_n(self.ids.image_pad, n));
            prefix.push(self.ids.vision_end);
            prefix.extend(t("\n"));
            image = Some((off, n));
        }
        let fixed = prefix.len() + schema.len() + suffix.len();
        if fixed > self.opts.max_tokens {
            bail!("schema needs {fixed} tokens; max_tokens is {}", self.opts.max_tokens);
        }
        let mut state_ids = t(state);
        state_ids.truncate(self.opts.max_tokens - fixed);
        let schema_off = prefix.len() + state_ids.len();
        for q in &mut qs {
            q.span = (q.span.0 + schema_off, q.span.1 + schema_off);
            for s in &mut q.option_spans {
                *s = (s.0 + schema_off, s.1 + schema_off);
            }
        }
        let mut ids = prefix;
        ids.extend(state_ids);
        ids.extend(schema);
        ids.extend(suffix);
        Ok(Encoded { ids, image, questions: qs })
    }

}

/// Python `json.dumps(s, ensure_ascii=False)` for a string.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn softmax(l: &[f32]) -> Vec<f32> {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = l.iter().map(|x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|x| x / s).collect()
}

/// `translate test-decide MODEL_DIR [IMAGE] [--cache DIR]`: loads the model
/// (quantized-weight cache defaults to ~/.cache/translate/clef, like the
/// daemon), runs the model card's example (plus an image question when
/// IMAGE is given) and prints probabilities and timings. Dev tool, stdout only.
pub fn debug_cli(args: &[String]) -> Result<()> {
    let mut pos = Vec::new();
    let mut cache_dir = directories::ProjectDirs::from("", "", "translate").map(|d| d.cache_dir().join("clef"));
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--cache" {
            cache_dir = Some(it.next().context("--cache needs a directory")?.into());
        } else {
            pos.push(a.as_str());
        }
    }
    let dir = pos.first().context("usage: test-decide MODEL_DIR [IMAGE] [--cache DIR]")?;
    let t = Instant::now();
    let d = Decider::load(Path::new(dir), DecideOptions { cache_dir, ..DecideOptions::default() })?;
    println!("loaded in {:?}", t.elapsed());
    let qs = [
        Question::choice("status", "What is the invoice status?", &[("paid", "Invoice is paid."), ("overdue", "Invoice is past due."), ("draft", "Not sent.")]),
        Question::noul("large", "Is the total above 1000 USD?"),
    ];
    let state = r#"{"invoice":{"currency":"USD","status":"overdue","total":1250.0,"vendor":"Acme"}}"#;
    for _ in 0..3 {
        let (ans, tm) = d.decide_timed(state, None, &qs)?;
        println!("{ans:?}\n  {tm:?}");
    }
    if let Some(p) = pos.get(1) {
        let img = image::open(p).context("opening image")?.to_rgba8();
        let q = [Question::choice("language", "Which language is the text shown in this game screenshot written in?", &[("ja", "Japanese (kana/kanji)"), ("en", "English"), ("other", "another language or no readable text")])];
        let (ans, tm) = d.decide_timed("A screenshot of a video game.", Some(&img), &q)?;
        println!("{ans:?}\n  {tm:?}");
    }
    Ok(())
}

#[doc(hidden)]
pub fn debug_tokenize(dir: &Path, texts: &[String]) -> Result<Vec<Vec<u32>>> {
    let tok = tokenizer::Tokenizer::load(&dir.join("tokenizer.json"))?;
    Ok(texts.iter().map(|t| tok.encode(t)).collect())
}
