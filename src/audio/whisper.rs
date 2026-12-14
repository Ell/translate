//! Whisper-architecture ASR on candle (the same candle-core/candle-nn that
//! mistralrs already builds with CUDA, so no extra CUDA compile).
//!
//! Loads a Hugging Face `WhisperForConditionalGeneration` directory:
//! config.json, vocab.json, *.safetensors, plus added_tokens.json and
//! generation_config.json when present (special-token ids, suppression
//! lists). Default model: litagin/anime-whisper (kotoba-whisper-v2.0
//! fine-tuned on game/anime voice lines; 32-layer encoder, 2-layer
//! decoder), but any Whisper checkpoint in that layout works.
//!
//! Model code follows candle-transformers' whisper (MIT/Apache-2.0),
//! trimmed to what we use plus a self-attention KV cache.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use candle_core::{D, DType, Device, Module, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Embedding, LayerNorm, Linear, VarBuilder};
use realfft::{RealFftPlanner, RealToComplex};
use serde::Deserialize;

pub const SAMPLE_RATE: usize = 16_000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const N_SAMPLES: usize = 30 * SAMPLE_RATE;
const N_FRAMES: usize = N_SAMPLES / HOP;
/// Generated-token cap regardless of length (n_text_ctx is 448).
const MAX_NEW_TOKENS: usize = 224;
/// Bans repeating any 5-token sequence: the setting anime-whisper was
/// evaluated with, and what stops Whisper's repetition loops.
const NO_REPEAT_NGRAM: usize = 5;

#[derive(Debug, Deserialize)]
struct Config {
    num_mel_bins: usize,
    d_model: usize,
    encoder_attention_heads: usize,
    encoder_layers: usize,
    decoder_attention_heads: usize,
    decoder_layers: usize,
    vocab_size: usize,
    max_target_positions: usize,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct GenerationConfig {
    suppress_tokens: Vec<u32>,
    begin_suppress_tokens: Option<Vec<u32>>,
}

pub struct Transcript {
    pub text: String,
    /// Mean log-probability of the generated tokens (incl. end of text).
    pub avg_logprob: f32,
    /// P(<|nospeech|>) at the start-of-transcript position.
    pub no_speech_prob: f32,
    pub tokens: usize,
    pub mel_ms: f32,
    pub encode_ms: f32,
    pub decode_ms: f32,
}

pub struct Asr {
    encoder: Encoder,
    decoder: Decoder,
    device: Device,
    dtype: DType,
    n_mels: usize,
    mel: MelFrontend,
    /// Token id → raw bytes (byte-level BPE undone). Empty for specials.
    vocab: Vec<Vec<u8>>,
    prompt: [u32; 4],
    eot: u32,
    no_speech: Option<u32>,
    /// true = never generate (special tokens, generation_config's list).
    suppress: Vec<bool>,
    begin_suppress: Vec<u32>,
}

impl Asr {
    /// `path`: the model directory, or any file inside it.
    pub fn load(path: &Path) -> Result<Self> {
        let dir = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent().map(Path::to_path_buf).unwrap_or_default()
        };
        let read = |name: &str| -> Result<String> {
            std::fs::read_to_string(dir.join(name))
                .with_context(|| format!("ASR model: read {}", dir.join(name).display()))
        };
        let cfg: Config = serde_json::from_str(&read("config.json")?).context("config.json")?;
        let gen_cfg: GenerationConfig = match read("generation_config.json") {
            Ok(s) => serde_json::from_str(&s).context("generation_config.json")?,
            Err(_) => GenerationConfig::default(),
        };

        // Byte-level BPE vocab + special tokens.
        let mut by_name: HashMap<String, u32> =
            serde_json::from_str(&read("vocab.json")?).context("vocab.json")?;
        if let Ok(s) = read("added_tokens.json") {
            let added: HashMap<String, u32> =
                serde_json::from_str(&s).context("added_tokens.json")?;
            by_name.extend(added);
        }
        let special = |name: &str| -> Result<u32> {
            by_name
                .get(name)
                .copied()
                .ok_or_else(|| anyhow!("ASR model: tokenizer has no {name}"))
        };
        let eot = special("<|endoftext|>")?;
        let prompt = [
            special("<|startoftranscript|>")?,
            special("<|ja|>")?,
            special("<|transcribe|>")?,
            special("<|notimestamps|>")?,
        ];
        let no_speech = special("<|nospeech|>")
            .or_else(|_| special("<|nocaptions|>"))
            .ok();
        let byte_of = unicode_to_byte();
        let mut vocab = vec![Vec::new(); cfg.vocab_size];
        let mut suppress = vec![false; cfg.vocab_size];
        for (tok, &id) in &by_name {
            let Some(slot) = vocab.get_mut(id as usize) else { continue };
            if id >= eot {
                continue;
            }
            *slot = tok.chars().filter_map(|c| byte_of.get(&c).copied()).collect();
        }
        // Everything from <|endoftext|> up is special or a timestamp; we
        // only ever want text tokens and the end marker itself.
        for s in suppress.iter_mut().skip(eot as usize + 1) {
            *s = true;
        }
        for &id in &gen_cfg.suppress_tokens {
            if let Some(s) = suppress.get_mut(id as usize) {
                *s = true;
            }
        }
        let begin_suppress = gen_cfg.begin_suppress_tokens.unwrap_or_else(|| vec![220, eot]);

        let (device, dtype) = match Device::new_cuda_with_stream(0) {
            // Own stream so ASR kernels don't queue behind the LLM's.
            Ok(d) => (d, DType::F16),
            Err(e) => {
                eprintln!("audio: CUDA unavailable ({e}); ASR on CPU will be slow");
                (Device::Cpu, DType::F32)
            }
        };
        // Convert on the CPU so only the final dtype ever reaches the GPU
        // (fp32 checkpoints would otherwise leave 3 GB of transients in
        // the CUDA memory pool).
        let weights = weight_files(&dir)?;
        // SAFETY: mmapped read-only; the files aren't modified while loaded.
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::multi(&weights)? };
        let mut tensors = HashMap::new();
        for (name, _) in st.tensors() {
            if !name.starts_with("model.") {
                continue;
            }
            let t = st.load(&name, &Device::Cpu)?.to_dtype(dtype)?.to_device(&device)?;
            tensors.insert(name, t);
        }
        drop(st);
        let vb = VarBuilder::from_tensors(tensors, dtype, &device);
        let encoder = Encoder::load(vb.pp("model.encoder"), &cfg)?;
        let decoder = Decoder::load(vb.pp("model.decoder"), &cfg)?;

        Ok(Self {
            encoder,
            decoder,
            device,
            dtype,
            n_mels: cfg.num_mel_bins,
            mel: MelFrontend::new(cfg.num_mel_bins),
            vocab,
            prompt,
            eot,
            no_speech,
            suppress,
            begin_suppress,
        })
    }

    pub fn on_gpu(&self) -> bool {
        self.device.is_cuda()
    }

    /// Transcribes ≤ 30 s of 16 kHz mono audio (longer is truncated).
    /// Greedy, Japanese, no timestamps.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<Transcript> {
        let t0 = Instant::now();
        let mel = self.mel.log_mel(pcm);
        let mel = Tensor::from_vec(mel, (1, self.n_mels, N_FRAMES), &self.device)?
            .to_dtype(self.dtype)?;
        let t1 = Instant::now();
        let audio = self.encoder.forward(&mel)?;
        // Kernels are async; sync so the timings mean something.
        self.device.synchronize()?;
        let t2 = Instant::now();

        let secs = pcm.len().min(N_SAMPLES) as f32 / SAMPLE_RATE as f32;
        // Fast speech is ~10 tokens/s; anything far beyond is a loop.
        let max_new = ((secs * 20.0) as usize + 16)
            .min(MAX_NEW_TOKENS)
            .min(self.decoder.n_ctx - self.prompt.len() - 1);
        self.decoder.reset(&audio)?;
        let input = Tensor::new(&self.prompt[..], &self.device)?.unsqueeze(0)?;
        let hidden = self.decoder.forward(&input, 0)?;

        let mut no_speech_prob = 0.0;
        if let Some(ns) = self.no_speech {
            let first = self.decoder.logits(&hidden.narrow(1, 0, 1)?)?;
            no_speech_prob = softmax_at(&first, ns as usize);
        }
        let mut logits = self.decoder.logits(&hidden.narrow(1, self.prompt.len() - 1, 1)?)?;
        let mut out: Vec<u32> = Vec::new();
        let mut sum_logprob = 0.0f32;
        let mut n_logprob = 0usize;
        for step in 0..max_new {
            for (l, &s) in logits.iter_mut().zip(&self.suppress) {
                if s {
                    *l = f32::NEG_INFINITY;
                }
            }
            if step == 0 {
                for &id in &self.begin_suppress {
                    if let Some(l) = logits.get_mut(id as usize) {
                        *l = f32::NEG_INFINITY;
                    }
                }
            }
            ban_repeated_ngrams(&out, &mut logits);
            let (next, best) = logits
                .iter()
                .copied()
                .enumerate()
                .fold((self.eot as usize, f32::NEG_INFINITY), |acc, (i, l)| {
                    if l > acc.1 { (i, l) } else { acc }
                });
            sum_logprob += best - log_sum_exp(&logits);
            n_logprob += 1;
            if next as u32 == self.eot {
                break;
            }
            out.push(next as u32);
            let pos = self.prompt.len() + out.len() - 1;
            let input = Tensor::new(&[next as u32], &self.device)?.unsqueeze(0)?;
            let hidden = self.decoder.forward(&input, pos)?;
            logits = self.decoder.logits(&hidden)?;
        }
        let t3 = Instant::now();

        let mut bytes = Vec::new();
        for &id in &out {
            if let Some(b) = self.vocab.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f32() * 1000.0;
        Ok(Transcript {
            text: String::from_utf8_lossy(&bytes).trim().to_string(),
            avg_logprob: if n_logprob > 0 { sum_logprob / n_logprob as f32 } else { 0.0 },
            no_speech_prob,
            tokens: out.len(),
            mel_ms: ms(t0, t1),
            encode_ms: ms(t1, t2),
            decode_ms: ms(t2, t3),
        })
    }
}

fn weight_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("ASR model: read dir {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("ASR model: no .safetensors in {}", dir.display());
    }
    Ok(files)
}

fn log_sum_exp(xs: &[f32]) -> f32 {
    let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        return m;
    }
    m + xs.iter().map(|&x| (x - m).exp()).sum::<f32>().ln()
}

fn softmax_at(xs: &[f32], i: usize) -> f32 {
    match xs.get(i) {
        Some(&x) => (x - log_sum_exp(xs)).exp(),
        None => 0.0,
    }
}

/// No-repeat-n-gram: any token that would complete an n-gram already in
/// `out` is banned.
fn ban_repeated_ngrams(out: &[u32], logits: &mut [f32]) {
    let n = NO_REPEAT_NGRAM;
    if out.len() < n {
        return;
    }
    let prefix = &out[out.len() - (n - 1)..];
    for w in out.windows(n) {
        if &w[..n - 1] == prefix {
            if let Some(l) = logits.get_mut(w[n - 1] as usize) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
}

/// GPT-2's bytes_to_unicode, inverted: the printable stand-in char each
/// byte is spelled with in vocab.json → that byte.
fn unicode_to_byte() -> HashMap<char, u8> {
    let mut map = HashMap::new();
    let mut n = 0u32;
    for b in 0..=255u8 {
        let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        let c = if printable {
            b as u32
        } else {
            n += 1;
            255 + n
        };
        map.insert(char::from_u32(c).unwrap(), b);
    }
    map
}

// --- log-mel front end (matches openai/whisper and HF's feature extractor)

struct MelFrontend {
    n_mels: usize,
    /// [n_mels][N_FFT/2 + 1], Slaney mel scale + Slaney area norm.
    filters: Vec<f32>,
    window: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl MelFrontend {
    fn new(n_mels: usize) -> Self {
        let window = (0..N_FFT)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos())
            .collect();
        Self {
            n_mels,
            filters: mel_filters(n_mels),
            window,
            fft: RealFftPlanner::<f32>::new().plan_fft_forward(N_FFT),
        }
    }

    /// Pads/truncates to 30 s, centred STFT (reflect padding), power
    /// spectrum → mel → log10, clamp to max − 8, (x + 4) / 4.
    /// Returns [n_mels][N_FRAMES].
    fn log_mel(&self, pcm: &[f32]) -> Vec<f32> {
        let pcm = &pcm[..pcm.len().min(N_SAMPLES)];
        let n_bins = N_FFT / 2 + 1;
        let half = (N_FFT / 2) as isize;
        // Sample i of the zero-padded 30 s signal, reflect-padded by N_FFT/2.
        let sample = |i: isize| -> f32 {
            let n = N_SAMPLES as isize;
            let j = if i < 0 {
                -i
            } else if i >= n {
                2 * n - 2 - i
            } else {
                i
            };
            pcm.get(j as usize).copied().unwrap_or(0.0)
        };
        // Frames past the audio are all zeros: skip their FFT.
        let live = ((pcm.len() + N_FFT) / HOP + 1).min(N_FRAMES);
        let mut mel = vec![(1e-10f32).log10(); self.n_mels * N_FRAMES];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = vec![0f32; n_bins];
        for t in 0..live {
            let start = (t * HOP) as isize - half;
            for (k, x) in input.iter_mut().enumerate() {
                *x = sample(start + k as isize) * self.window[k];
            }
            if self
                .fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .is_err()
            {
                continue;
            }
            for (p, c) in power.iter_mut().zip(&spectrum) {
                *p = c.norm_sqr();
            }
            for m in 0..self.n_mels {
                let f = &self.filters[m * n_bins..(m + 1) * n_bins];
                let e: f32 = f.iter().zip(&power).map(|(a, b)| a * b).sum();
                mel[m * N_FRAMES + t] = e.max(1e-10).log10();
            }
        }
        let floor = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
        for v in &mut mel {
            *v = (v.max(floor) + 4.0) / 4.0;
        }
        mel
    }
}

/// librosa.filters.mel(sr=16000, n_fft=400, n_mels, fmin=0, fmax=8000,
/// htk=False, norm="slaney").
fn mel_filters(n_mels: usize) -> Vec<f32> {
    let n_bins = N_FFT / 2 + 1;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    let hz_to_mel = |f: f64| {
        if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / f_sp }
    };
    let mel_to_hz = |m: f64| {
        if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { m * f_sp }
    };
    let fmax = SAMPLE_RATE as f64 / 2.0;
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(fmax));
    let pts: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let mut w = vec![0f32; n_mels * n_bins];
    for m in 0..n_mels {
        let enorm = 2.0 / (pts[m + 2] - pts[m]);
        for k in 0..n_bins {
            let f = fmax * k as f64 / (n_bins - 1) as f64;
            let lower = (f - pts[m]) / (pts[m + 1] - pts[m]);
            let upper = (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]);
            w[m * n_bins + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

// --- model

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    n_head: usize,
    /// Self-attention: K/V of all positions so far. Cross-attention: K/V
    /// of the encoder output (computed once per utterance).
    cache: Option<(Tensor, Tensor)>,
}

impl Attention {
    fn load(n_state: usize, n_head: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q: candle_nn::linear(n_state, n_state, vb.pp("q_proj"))?,
            k: candle_nn::linear_no_bias(n_state, n_state, vb.pp("k_proj"))?,
            v: candle_nn::linear(n_state, n_state, vb.pp("v_proj"))?,
            out: candle_nn::linear(n_state, n_state, vb.pp("out_proj"))?,
            n_head,
            cache: None,
        })
    }

    /// Encoder self-attention: no mask, no cache.
    fn forward_full(&self, x: &Tensor) -> Result<Tensor> {
        let (q, k, v) = (self.q.forward(x)?, self.k.forward(x)?, self.v.forward(x)?);
        self.attend(&q, &k, &v, None)
    }

    /// Decoder self-attention over the cache plus `x`'s new positions.
    fn forward_cached(&mut self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let q = self.q.forward(x)?;
        let (mut k, mut v) = (self.k.forward(x)?, self.v.forward(x)?);
        if let Some((pk, pv)) = &self.cache {
            k = Tensor::cat(&[pk, &k], 1)?;
            v = Tensor::cat(&[pv, &v], 1)?;
        }
        self.cache = Some((k.clone(), v.clone()));
        self.attend(&q, &k, &v, mask)
    }

    fn set_cross(&mut self, xa: &Tensor) -> Result<()> {
        self.cache = Some((self.k.forward(xa)?, self.v.forward(xa)?));
        Ok(())
    }

    fn forward_cross(&self, x: &Tensor) -> Result<Tensor> {
        let (k, v) = self.cache.as_ref().ok_or_else(|| anyhow!("cross-attention not primed"))?;
        self.attend(&self.q.forward(x)?, k, v, None)
    }

    fn heads(&self, x: &Tensor) -> Result<Tensor> {
        let (b, n, c) = x.dims3()?;
        Ok(x.reshape((b, n, self.n_head, c / self.n_head))?.transpose(1, 2)?)
    }

    fn attend(&self, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (_, _, c) = q.dims3()?;
        let scale = ((c / self.n_head) as f64).powf(-0.25);
        let q = (self.heads(q)? * scale)?.contiguous()?;
        let k = (self.heads(k)?.transpose(2, 3)? * scale)?.contiguous()?;
        let v = self.heads(v)?.contiguous()?;
        let mut w = q.matmul(&k)?;
        if let Some(mask) = mask {
            w = w.broadcast_add(mask)?;
        }
        let w = candle_nn::ops::softmax_last_dim(&w)?;
        let o = w.matmul(&v)?.transpose(1, 2)?.flatten_from(2)?;
        Ok(self.out.forward(&o)?)
    }
}

struct Block {
    attn: Attention,
    attn_ln: LayerNorm,
    cross: Option<(Attention, LayerNorm)>,
    fc1: Linear,
    fc2: Linear,
    mlp_ln: LayerNorm,
}

impl Block {
    fn load(n_state: usize, n_head: usize, cross: bool, vb: VarBuilder) -> Result<Self> {
        let cross = if cross {
            Some((
                Attention::load(n_state, n_head, vb.pp("encoder_attn"))?,
                candle_nn::layer_norm(n_state, 1e-5, vb.pp("encoder_attn_layer_norm"))?,
            ))
        } else {
            None
        };
        Ok(Self {
            attn: Attention::load(n_state, n_head, vb.pp("self_attn"))?,
            attn_ln: candle_nn::layer_norm(n_state, 1e-5, vb.pp("self_attn_layer_norm"))?,
            cross,
            fc1: candle_nn::linear(n_state, 4 * n_state, vb.pp("fc1"))?,
            fc2: candle_nn::linear(4 * n_state, n_state, vb.pp("fc2"))?,
            mlp_ln: candle_nn::layer_norm(n_state, 1e-5, vb.pp("final_layer_norm"))?,
        })
    }

    fn mlp(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.fc1.forward(&self.mlp_ln.forward(x)?)?.gelu_erf()?;
        Ok((x + self.fc2.forward(&h)?)?)
    }

    fn forward_encoder(&self, x: &Tensor) -> Result<Tensor> {
        let x = (x + self.attn.forward_full(&self.attn_ln.forward(x)?)?)?;
        self.mlp(&x)
    }

    fn forward_decoder(&mut self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let mut x = (x + self.attn.forward_cached(&self.attn_ln.forward(x)?, mask)?)?;
        if let Some((attn, ln)) = &self.cross {
            x = (&x + attn.forward_cross(&ln.forward(&x)?)?)?;
        }
        self.mlp(&x)
    }
}

struct Encoder {
    conv1: Conv1d,
    conv2: Conv1d,
    pos: Tensor,
    blocks: Vec<Block>,
    ln: LayerNorm,
}

impl Encoder {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let n = cfg.d_model;
        let c1 = Conv1dConfig { padding: 1, ..Default::default() };
        let c2 = Conv1dConfig { padding: 1, stride: 2, ..Default::default() };
        Ok(Self {
            conv1: candle_nn::conv1d(cfg.num_mel_bins, n, 3, c1, vb.pp("conv1"))?,
            conv2: candle_nn::conv1d(n, n, 3, c2, vb.pp("conv2"))?,
            pos: vb.get((N_FRAMES / 2, n), "embed_positions.weight")?,
            blocks: (0..cfg.encoder_layers)
                .map(|i| Block::load(n, cfg.encoder_attention_heads, false, vb.pp(format!("layers.{i}"))))
                .collect::<Result<_>>()?,
            ln: candle_nn::layer_norm(n, 1e-5, vb.pp("layer_norm"))?,
        })
    }

    /// mel [1, n_mels, 3000] → [1, 1500, d_model]
    fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let x = self.conv1.forward(mel)?.gelu_erf()?;
        let x = self.conv2.forward(&x)?.gelu_erf()?.transpose(1, 2)?;
        let mut x = x.broadcast_add(&self.pos)?;
        for b in &self.blocks {
            x = b.forward_encoder(&x)?;
        }
        Ok(self.ln.forward(&x)?)
    }
}

struct Decoder {
    embed: Embedding,
    pos: Tensor,
    blocks: Vec<Block>,
    ln: LayerNorm,
    n_ctx: usize,
}

impl Decoder {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let n = cfg.d_model;
        Ok(Self {
            embed: candle_nn::embedding(cfg.vocab_size, n, vb.pp("embed_tokens"))?,
            pos: vb.get((cfg.max_target_positions, n), "embed_positions.weight")?,
            blocks: (0..cfg.decoder_layers)
                .map(|i| Block::load(n, cfg.decoder_attention_heads, true, vb.pp(format!("layers.{i}"))))
                .collect::<Result<_>>()?,
            ln: candle_nn::layer_norm(n, 1e-5, vb.pp("layer_norm"))?,
            n_ctx: cfg.max_target_positions,
        })
    }

    /// New utterance: drop self-attention caches, prime cross-attention.
    fn reset(&mut self, audio: &Tensor) -> Result<()> {
        for b in &mut self.blocks {
            b.attn.cache = None;
            if let Some((attn, _)) = &mut b.cross {
                attn.set_cross(audio)?;
            }
        }
        Ok(())
    }

    /// tokens [1, n] at positions offset.. → hidden [1, n, d_model].
    fn forward(&mut self, tokens: &Tensor, offset: usize) -> Result<Tensor> {
        let n = tokens.dim(D::Minus1)?;
        let x = self.embed.forward(tokens)?;
        let mut x = x.broadcast_add(&self.pos.narrow(0, offset, n)?)?;
        // Causal mask only matters for the multi-token prompt pass.
        let mask = if n > 1 {
            let m: Vec<f32> = (0..n)
                .flat_map(|i| (0..n).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
                .collect();
            Some(Tensor::from_vec(m, (n, n), x.device())?.to_dtype(x.dtype())?)
        } else {
            None
        };
        for b in &mut self.blocks {
            x = b.forward_decoder(&x, mask.as_ref())?;
        }
        Ok(self.ln.forward(&x)?)
    }

    /// hidden [1, 1, d_model] → logits (f32, on the CPU).
    fn logits(&self, h: &Tensor) -> Result<Vec<f32>> {
        let w = self.embed.embeddings();
        let l = h.squeeze(0)?.matmul(&w.t()?)?;
        Ok(l.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
    }
}
