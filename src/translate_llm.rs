// mistral.rs GGUF backend. The model loads (and warms the prefix cache)
// in `new`, then stays resident until the translator is dropped.

use crate::config;
use crate::ocr::OcrBox;
use crate::overlay;
use crate::translate::{self, Cancelled, TranslatedBox, Translator};
use anyhow::{Context, Result, anyhow, bail};
use mistralrs::{
    ChatCompletionChunkResponse, GgufModelBuilder, MemoryGpuConfig, Model,
    PagedAttentionMetaBuilder, RequestBuilder, Response, TextMessageRole, TextMessages,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError, RwLock};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};
use tokio::runtime::Runtime;

/// Held for the whole load so concurrent builds can't both pull ~9 GB
/// onto the GPU.
static LOAD_LOCK: Mutex<()> = Mutex::new(());

/// Completed sequences whose KV the prefix cacher keeps on the GPU
/// (mistral.rs defaults to 16 — several GB). Every request shares the
/// static system prompt + preamble, so the last two always cover it.
const PREFIX_CACHE_N: usize = 2;
/// PagedAttention KV pool, in tokens shared by all sequences (~0.6 GB for
/// an 8B model). One request is ~1–2.5K tokens with the max_tokens cap.
const KV_POOL_TOKENS: usize = 4096;
/// Concurrent sequences (screen and voice-subtitle requests can overlap).
const MAX_SEQS: usize = 8;

/// Translation-memory entries (JP line → EN), in memory only.
const MEMORY_CAP: usize = 512;
/// Learned name-plate spellings (JP → EN).
const NAMES_CAP: usize = 64;
/// Most names injected per request; with none relevant, the most
/// recently used `NAMES_FALLBACK` go in instead.
const NAMES_MAX: usize = 8;
const NAMES_FALLBACK: usize = 3;
/// Previous dialogue lines given as context, and their truncation.
const CONTEXT_LINES: usize = 3;
const CONTEXT_JP_CHARS: usize = 36;
const CONTEXT_EN_CHARS: usize = 100;
/// Most glossary entries injected per request (longest keys first).
const GLOSSARY_MAX: usize = 12;

const PARTIAL_THROTTLE: Duration = Duration::from_millis(80);

/// Auxiliary completions (`complete`, e.g. dub-cast traits): answers are
/// short, so a stuck queue can't hold the caller for long.
const AUX_TIMEOUT: Duration = Duration::from_secs(8);
const AUX_MAX_TOKENS: usize = 256;
/// Prompt budget (`approx_tokens`), so one auxiliary request can't crowd
/// translations out of the shared KV pool. Its blocks join the paged
/// prefix cache as LRU-evictable blocks; the translation prefix, reused
/// by every request, stays the most recently used.
const AUX_MAX_PROMPT: usize = 1536;

const SYSTEM_PROMPT: &str = "You translate Japanese text from video games (visual novels, JRPGs,\n\
     simulation games) to natural English. Inputs come from local OCR\n\
     and arrive as one or more on-screen text boxes per capture.\n\
     \n\
     # Box types\n\
     \n\
     - Character NAME PLATES: SHORT isolated text (≤6 characters,\n\
       width under ~140px). Almost ALWAYS a Japanese given name.\n\
       ROMANIZE — use the standard NAME reading, NEVER translate\n\
       the kanji as common nouns. A short kanji-only box is a name\n\
       even if the kanji *could* mean something (晶 means \"crystal\"\n\
       but 晶也 is the name \"Akiya\", not \"shiny\"). Worked examples:\n\
         雪菜 → Yukina     (NOT \"snowy vegetable\")\n\
         椿  → Tsubaki    (NOT \"camellia\")\n\
         晶也 → Akiya     (NOT \"shiny\"/\"crystal\")\n\
         拓也 → Takuya    (NOT \"pioneer\")\n\
         大樹 → Daiki     (NOT \"big tree\")\n\
         千尋 → Chihiro   (NOT \"thousand fathoms\")\n\
         翔  → Shō        (NOT \"soar\")\n\
         葵  → Aoi        (NOT \"hollyhock\")\n\
       When unsure of the reading, pick the most common modern\n\
       given-name reading (美雪 → Miyuki). If the name's romaji is\n\
       shown on screen (\"Romaji on screen\"), use that reading.\n\
       Never invent English words, a different name, or a surname\n\
       that isn't in the text.\n\
     - DIALOG / narration: wider boxes (width >200px), often quoted\n\
       with 「」. Translate naturally; preserve speaker voice.\n\
     - VERTICAL text: tall narrow boxes (taller than wide, marked\n\
       \"(vertical)\") are Japanese columns read top-to-bottom.\n\
       Translate them like dialog.\n\
     - UI / menu labels: short text already in English or katakana\n\
       (SAVE, LOAD, Q.SAVE, EXIT, スタート). Keep their canonical\n\
       English form (\"Save\", \"Load\", \"Quick Save\", \"Exit\", \"Start\").\n\
       Title-menu idioms: はじめから → New Game, つづきから → Continue,\n\
       コンフィグ → Settings, ゲーム終了 → Quit Game.\n\
     - System / status messages: short Japanese phrases (アイテム入手,\n\
       レベルアップ). Translate concisely.\n\
     - DATE stamps: a bracketed weekday kanji after a date —\n\
       （月）（火）（水）（木）（金）（土）（日） — is the day of the\n\
       week: Mon, Tue, Wed, Thu, Fri, Sat, Sun (4月12日（水） →\n\
       April 12 (Wed)). Never Moon/Fire/Water/Wood/Gold/Earth.\n\
     \n\
     # Names inside dialog\n\
     \n\
     Names that appear inside dialog text (vocatives, references)\n\
     must use the SAME romanization as their name-plate would —\n\
     e.g. if the speaker plate is 晶也 (Akiya), then \"晶也、…\"\n\
     inside a line becomes \"Akiya, …\", not \"crystal, …\".\n\
     \n\
     # OCR noise tolerance\n\
     \n\
     The OCR is sometimes imperfect — missing dakuten/handakuten\n\
     marks (こ↔ご, ガ→カ, パ→ハ), visually-similar character swaps (川↔別,\n\
     悪↔無), and dropped/duplicated chars at line boundaries. Use\n\
     Japanese language priors to recover the intended sentence, then\n\
     translate that.\n\
     \n\
     Old (1980s–90s) games often write everything in kana, with\n\
     spaces between words and no kanji; katakana-only lines may be\n\
     given converted to hiragana. Read them as ordinary Japanese\n\
     sentences, not as loanwords or names.\n\
     \n\
     # Output format\n\
     \n\
     One [N] line per input segment, same order, NOTHING ELSE —\n\
     no preamble, no markdown, no commentary. When one sentence\n\
     spans several segments, each line gets only its own part —\n\
     never repeat the same translation on two lines.";

/// Static head of every user message — kept byte-identical so the prefix
/// cache (warmed with exactly this) always hits. The per-request hints
/// and `SEGMENTS_HEADER` + segments follow it.
const USER_PREAMBLE: &str = "Translate the Japanese segments below to English. Each line is\n\
     labeled [N], followed by the box geometry on screen (width × height\n\
     at x,y in pixels), then the OCR'd text. Use the geometry as a hint\n\
     for what kind of text it is.\n\
     \n\
     Output: one [N] line per input segment, in the SAME order,\n\
     NOTHING ELSE — no preamble, no commentary, no markdown.\n\
     \n\
     Example input (note short box = name, romanized; do NOT translate\n\
     the kanji as a common noun):\n\
     [1] 51x21 at 164,505: 晶也\n\
     [2] 906x30 at 92,558: 「晶也、ごめんね。\n\
     [3] 60x18 at 1200,520: SAVE\n\
     \n\
     Example output:\n\
     [1] Akiya\n\
     [2] \"Akiya, sorry.\n\
     [3] Save\n\
     \n";

const SEGMENTS_HEADER: &str = "Now translate these segments:\n";

pub struct LlmTranslator {
    model: Model,
    /// Cap for the per-request generation budget (`set_max_tokens`).
    max_tokens: AtomicU32,
    /// User glossary, swapped whole by `set_glossary`. Read and written
    /// only while holding the session lock, so a request's glossary and
    /// session generation always agree.
    glossary: RwLock<Arc<Glossary>>,
}

impl LlmTranslator {
    pub fn new(cfg: &config::Translation) -> Result<Self> {
        if cfg.model_path.is_empty() {
            return Err(anyhow!(
                "translation.model_path is empty — set it via the settings window \
                 or download a model first."
            ));
        }
        let path = PathBuf::from(&cfg.model_path);
        if !path.exists() {
            return Err(anyhow!(
                "translation.model_path {:?} does not exist",
                path.display()
            ));
        }
        let dir = path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("model_path has no filename"))?
            .to_string();
        let rt = runtime()?;

        let _load = LOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        eprintln!(
            "translate: loading LLM from {} (this can take a while)",
            path.display()
        );
        let t0 = Instant::now();
        // PagedAttention: CUDA-graph decode, a fixed KV pool, and correct
        // batching when requests overlap (mistral.rs 0.9's plain KV cache
        // garbled concurrently decoded sequences of different lengths).
        let paged = PagedAttentionMetaBuilder::default()
            .with_gpu_memory(MemoryGpuConfig::ContextSize(KV_POOL_TOKENS))
            .build()
            .map_err(|e| anyhow!("paged attention config: {e:#}"))?;
        let model = rt
            .block_on(
                GgufModelBuilder::new(dir.to_string_lossy().to_string(), vec![filename])
                    .with_prefix_cache_n(Some(PREFIX_CACHE_N))
                    .with_paged_attn(paged)
                    .with_max_num_seqs(MAX_SEQS)
                    .build(),
            )
            .map_err(|e| anyhow!("mistralrs gguf load: {e:#}"))?;
        let load_time = t0.elapsed();

        // One-token request over the static prompt: initialises the CUDA
        // kernels and leaves the shared prefix in the prefix cache.
        let t1 = Instant::now();
        let warm = request(USER_PREAMBLE.to_string()).set_sampler_max_len(1);
        rt.block_on(model.send_chat_request(warm))
            .map_err(|e| anyhow!("llm warm-up: {e:#}"))?;
        eprintln!(
            "translate: LLM ready — load {load_time:?}, warm-up {:?}",
            t1.elapsed()
        );

        // Memory from a previous model shouldn't leak into this one.
        session().clear();
        Ok(Self {
            model,
            max_tokens: AtomicU32::new(cfg.max_tokens),
            glossary: RwLock::default(),
        })
    }

    fn glossary(&self) -> Arc<Glossary> {
        self.glossary.read().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

/// Shared runtime for driving requests from caller threads. mistral.rs
/// runs its engine on its own thread + runtime, so current-thread is
/// enough. Process-global so a translator drop never drops a runtime
/// (which panics inside async contexts).
fn runtime() -> Result<&'static Runtime> {
    static RT: OnceLock<Runtime> = OnceLock::new();
    if let Some(rt) = RT.get() {
        return Ok(rt);
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("build tokio runtime for llm")?;
    Ok(RT.get_or_init(|| rt))
}

/// Chat request for `user`; greedy (top-k 1) sampling from `From<TextMessages>`.
fn request(user: String) -> RequestBuilder {
    let messages = TextMessages::new()
        .add_message(TextMessageRole::System, SYSTEM_PROMPT)
        .add_message(TextMessageRole::User, user);
    // Disable reasoning via the chat template (Qwen3 pre-fills an empty
    // <think></think>); templates without the variable ignore it, so this
    // is safe for non-Qwen models like shisa/Llama.
    RequestBuilder::from(messages).enable_thinking(false)
}

impl Translator for LlmTranslator {
    fn translate(&self, boxes: &[OcrBox]) -> Result<Vec<TranslatedBox>> {
        let epoch = translate::epoch();
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        let start = Instant::now();

        // Resolved without the LLM, first match wins: a box that is exactly
        // a glossary term; a non-Japanese box (a hint only, rendered as
        // nothing); a known UI label, or a button-row legend (nothing); a
        // line seen before. Only the rest are sent.
        let romaji = romaji_on_screen(boxes);
        let (mut out, generation, glossary, counts, hints) = {
            let mut session = session();
            let glossary = self.glossary();
            let mut counts = LocalCounts::default();
            let out: Vec<Option<String>> = boxes
                .iter()
                .map(|b| {
                    let t = trim_brackets(&b.text);
                    if let Some(en) = glossary.get(t) {
                        counts.glossary += 1;
                        Some(en.to_string())
                    } else if !crate::ocr::has_japanese(&b.text) {
                        counts.other += 1;
                        Some(String::new())
                    } else if let Some(en) = ui_label(t) {
                        counts.ui += 1;
                        Some(en.to_string())
                    } else if is_ui_legend(&b.text) {
                        counts.ui += 1;
                        Some(String::new())
                    } else {
                        let hit = session.memory.get(&b.text);
                        counts.cached += usize::from(hit.is_some());
                        hit
                    }
                })
                .collect();
            let sent: Vec<&OcrBox> = boxes
                .iter()
                .zip(&out)
                .filter_map(|(b, t)| t.is_none().then_some(b))
                .collect();
            // A cached name plate isn't sent, so say who is speaking (a
            // glossary name, or a confirmed learned one).
            let speaker = layout(boxes).0.filter(|&p| out[p].is_some()).and_then(|p| {
                let jp = trim_brackets(&boxes[p].text);
                glossary.get(jp).map(str::to_string).or_else(|| session.names.get(jp))
            });
            let hints = (!sent.is_empty())
                .then(|| session.hints(&sent, speaker.as_deref(), &glossary, &romaji));
            (out, session.generation, glossary, counts, hints)
        };
        let pending: Vec<usize> = (0..boxes.len()).filter(|&i| out[i].is_none()).collect();
        // Blank renderings (hint-only boxes, legends) aren't translations.
        let mut good: Vec<Option<String>> =
            out.iter().map(|t| t.clone().filter(|t| !t.is_empty())).collect();
        let Some(hints) = hints else {
            session().learn(generation, boxes, &good, &glossary);
            eprintln!(
                "translate: {} segs, none sent ({}) ({:?})",
                boxes.len(),
                counts,
                start.elapsed()
            );
            return Ok(assemble(boxes, &out));
        };

        let mut user = String::from(USER_PREAMBLE);
        user.push_str(&hints.text);
        user.push_str(SEGMENTS_HEADER);
        let mut jp_chars = 0usize;
        let mut kana_converted = 0usize;
        for (n, &i) in pending.iter().enumerate() {
            let b = &boxes[i];
            jp_chars += b.text.chars().count();
            let vertical = if crate::ocr::is_vertical(b) { " (vertical)" } else { "" };
            let text = prompt_text(b);
            kana_converted += usize::from(matches!(text, Cow::Owned(_)));
            user.push_str(&format!(
                "[{}] {}x{} at {},{}{vertical}: {text}\n",
                n + 1,
                b.w,
                b.h,
                b.x,
                b.y,
            ));
        }
        // Budget scales with the input instead of one fixed total; each
        // segment also costs ~6 tokens of "[N] " prefix + newline.
        let cap = self.max_tokens.load(Ordering::Relaxed).max(1) as usize;
        let max_len = (32 + 4 * jp_chars + 6 * pending.len()).max(64).min(cap);
        let req = request(user).set_sampler_max_len(max_len);

        let sources: Vec<&str> = pending.iter().map(|&i| boxes[i].text.as_str()).collect();
        let mut on_partial = |buf: &str| {
            let mut merged = out.clone();
            let mut slots = parse_numbered_output(buf, pending.len(), true);
            collapse_duplicates(&mut slots, &sources);
            for (slot, &i) in slots.into_iter().zip(&pending) {
                if slot.is_some() {
                    merged[i] = slot;
                }
            }
            overlay::send_partial(assemble(boxes, &merged));
        };
        let segments = pending.len();
        let done = |text: &str, chunk: &str| {
            chunk.contains(['\n', '(', '[']) && answer_complete(text, segments)
        };
        let res = runtime()?.block_on(stream_to_end(
            &self.model,
            req,
            Some(epoch),
            &done,
            &mut on_partial,
        ));
        let s = match res {
            Ok(s) => s,
            Err(e) => {
                if translate::is_cancelled(&e) {
                    eprintln!(
                        "translate: cancelled after {:?} ({} segs sent)",
                        start.elapsed(),
                        pending.len()
                    );
                }
                return Err(e);
            }
        };

        // On truncation only slots finished by a newline-terminated line —
        // and untouched by the cut-off tail — are safe to remember.
        let mut parsed = parse_numbered_output(&s.text, pending.len(), false);
        // Slots of a duplicate run: shown, but not remembered per line.
        let dup = collapse_duplicates(&mut parsed, &sources);
        let blanked = parsed.iter().filter(|t| t.as_deref() == Some("")).count();
        let complete = if s.truncated {
            let end = s.text.rfind('\n').map_or(0, |i| i + 1);
            parse_numbered_output(&s.text[..end], pending.len(), false)
        } else {
            parsed.clone()
        };
        // `good`: cache hits plus complete, real translations — what the
        // session may learn from.
        let mut missing = 0usize;
        // Glossary terms the output didn't use. Logged only: a retry would
        // cost more latency than the occasional miss is worth.
        let mut glossary_misses = 0usize;
        for ((slot, done), &i) in parsed.into_iter().zip(complete).zip(&pending) {
            match slot {
                Some(en) => {
                    if done.as_ref() == Some(&en) && !en.is_empty() && en != boxes[i].text {
                        good[i] = Some(en.clone());
                    }
                    if !en.is_empty() {
                        glossary_misses += missed_terms(&hints.glossary, &boxes[i].text, &en);
                    }
                    out[i] = Some(en);
                }
                None => missing += 1,
            }
        }
        let cached = {
            let mut session = session();
            let mut cached = 0usize;
            if session.generation == generation {
                for (&i, &dup) in pending.iter().zip(&dup) {
                    if let Some(en) = good[i].as_ref().filter(|_| !dup) {
                        session.memory.put(boxes[i].text.clone(), en.clone());
                        cached += 1;
                    }
                }
            }
            session.learn(generation, boxes, &good, &glossary);
            cached
        };

        let glossary_note = if glossary.is_empty() {
            String::new()
        } else {
            format!(
                "; glossary {} entries, {} used",
                glossary.len(),
                hints.glossary.len() + counts.glossary
            )
        };
        eprintln!(
            "translate: {} segs ({counts}, {} sent; {} names, {} romaji, {} ctx lines, \
             {kana_converted} kana→hiragana{glossary_note}) — \
             first token {:?}, total {:?}, {} (max {max_len})",
            boxes.len(),
            pending.len(),
            hints.names,
            hints.romaji,
            hints.context,
            s.first_token.unwrap_or_default(),
            start.elapsed(),
            if s.stopped_early {
                "stopped after the answer".to_string()
            } else {
                format!("{} prompt + {} gen toks", s.prompt_toks, s.gen_toks)
            },
        );
        if s.truncated {
            eprintln!(
                "translate: hit max_len {max_len}; output truncated \
                 ({cached}/{} complete segments cached)",
                pending.len()
            );
        }
        if missing > 0 {
            eprintln!(
                "translate: {missing}/{} segments missing from llm output",
                pending.len()
            );
        }
        if blanked > 0 {
            eprintln!("translate: {blanked} duplicate segment translations blanked");
        }
        if glossary_misses > 0 {
            eprintln!(
                "translate: {glossary_misses} glossary term uses missing from the output \
                 ({} terms injected)",
                hints.glossary.len()
            );
        }
        Ok(assemble(boxes, &out))
    }

    fn set_max_tokens(&self, n: u32) {
        self.max_tokens.store(n, Ordering::Relaxed);
    }

    fn set_glossary(&self, glossary: &BTreeMap<String, String>) {
        let new = Arc::new(Glossary::new(glossary));
        // Session lock first (as in `translate`), so no request can mix the
        // old glossary with the cleaned-up session.
        let mut session = session();
        let old = std::mem::replace(
            &mut *self.glossary.write().unwrap_or_else(PoisonError::into_inner),
            new.clone(),
        );
        let changed = old.changed_keys(&new);
        let (lines, names) = session.apply_glossary(&new, &changed);
        drop(session);
        eprintln!(
            "translate: glossary {} entries ({} changed; dropped {lines} cached lines, \
             {names} names)",
            new.len(),
            changed.len()
        );
    }

    fn complete(&self, system: &str, user: &str, max_tokens: usize) -> Result<String> {
        let approx = approx_tokens(system) + approx_tokens(user);
        if approx > AUX_MAX_PROMPT {
            bail!("auxiliary prompt too long (~{approx} tokens, max {AUX_MAX_PROMPT})");
        }
        let max_len = max_tokens.clamp(1, AUX_MAX_TOKENS);
        let start = Instant::now();
        let run = || -> Result<StreamOutcome> {
            let mut messages = TextMessages::new();
            if !system.trim().is_empty() {
                messages = messages.add_message(TextMessageRole::System, system);
            }
            let req = RequestBuilder::from(messages.add_message(TextMessageRole::User, user))
                .enable_thinking(false)
                .set_sampler_max_len(max_len);
            // No epoch: screen-job cancellation must not abort it. Stops
            // once a JSON answer closes (chatty models add notes after).
            let done = |text: &str, chunk: &str| {
                chunk.contains('}') && json_object_end(text).is_some()
            };
            let mut no_partials = |_: &str| {};
            let stream = stream_to_end(&self.model, req, None, &done, &mut no_partials);
            runtime()?
                .block_on(async { tokio::time::timeout(AUX_TIMEOUT, stream).await })
                .map_err(|_| anyhow!("auxiliary completion timed out after {AUX_TIMEOUT:?}"))?
        };
        // block_on panics inside an async context; hop to a helper thread.
        let res = if tokio::runtime::Handle::try_current().is_ok() {
            std::thread::scope(|s| s.spawn(run).join())
                .map_err(|_| anyhow!("auxiliary completion thread panicked"))?
        } else {
            run()
        };
        let mut s = match res {
            Ok(s) => s,
            Err(e) => {
                eprintln!("translate: aux completion failed after {:?}", start.elapsed());
                return Err(e);
            }
        };
        if s.stopped_early {
            if let Some(end) = json_object_end(&s.text) {
                s.text.truncate(end);
            }
        }
        eprintln!(
            "translate: aux completion — first token {:?}, total {:?}, {} (max {max_len}{})",
            s.first_token.unwrap_or_default(),
            start.elapsed(),
            if s.stopped_early {
                "stopped after the JSON answer".to_string()
            } else {
                format!("{} prompt + {} gen toks", s.prompt_toks, s.gen_toks)
            },
            if s.truncated { ", truncated" } else { "" },
        );
        Ok(s.text.trim().to_string())
    }

    fn speaker(&self, boxes: &[OcrBox], out: &[TranslatedBox]) -> Option<String> {
        let p = layout(boxes).0?;
        let plate = &boxes[p];
        let jp = trim_brackets(&plate.text);
        // The glossary rendering is what `translate` displays for it.
        if let Some(en) = self.glossary().get(jp) {
            return Some(en.to_string());
        }
        let shown = out
            .get(p)
            .filter(|t| t.original == plate.text)
            .or_else(|| {
                out.iter().find(|t| t.original == plate.text && (t.x, t.y) == (plate.x, plate.y))
            })
            .map(|t| trim_brackets(&t.translated))
            .filter(|en| looks_like_name(en));
        match shown {
            Some(en) => Some(en.to_string()),
            None => session().names.peek(jp).cloned(),
        }
    }

    fn plate(&self, boxes: &[OcrBox]) -> Option<String> {
        let shaped = |b: &OcrBox| is_name_plate(b) || is_hidden_plate(b);
        let dialogue: Vec<usize> = (0..boxes.len())
            .filter(|&i| !shaped(&boxes[i]) && is_dialogue(&boxes[i]))
            .collect();
        let mut plates = (0..boxes.len())
            .filter(|&p| shaped(&boxes[p]) && dialogue.iter().any(|&d| labels(&boxes[p], &boxes[d])))
            .map(|p| trim_brackets(&boxes[p].text).to_string());
        let first = plates.next()?;
        // The OCR sometimes reports one box twice: still one plate.
        plates.all(|p| p == first).then_some(first)
    }
}

/// User glossary (JP term → EN rendering), longest key first so 魔王城
/// claims its text before 魔王 can. Never logged beyond counts.
#[derive(Default)]
struct Glossary {
    entries: Vec<(String, String)>,
}

impl Glossary {
    fn new(map: &BTreeMap<String, String>) -> Self {
        let mut entries: Vec<(String, String)> = map
            .iter()
            .map(|(jp, en)| (jp.trim().to_string(), en.trim().to_string()))
            .filter(|(jp, en)| !jp.is_empty() && !en.is_empty())
            .collect();
        entries.sort_by(|a, b| {
            b.0.chars().count().cmp(&a.0.chars().count()).then_with(|| a.0.cmp(&b.0))
        });
        entries.dedup_by(|a, b| a.0 == b.0);
        Self { entries }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn get(&self, jp: &str) -> Option<&str> {
        self.entries.iter().find(|(k, _)| k == jp).map(|(_, en)| en.as_str())
    }

    /// Keys added, removed or re-rendered between `self` and `new`.
    fn changed_keys(&self, new: &Glossary) -> Vec<String> {
        let added = new.entries.iter().filter(|(k, en)| self.get(k) != Some(en.as_str()));
        let removed = self.entries.iter().filter(|(k, _)| new.get(k).is_none());
        added.chain(removed).map(|(k, _)| k.clone()).collect()
    }

    /// Entries occurring in `texts`, longest first, at most `GLOSSARY_MAX`.
    /// A key found only inside a longer matched key doesn't count.
    fn matching(&self, texts: &[&str]) -> Vec<(String, String)> {
        let mut texts: Vec<String> = texts.iter().map(|t| t.to_string()).collect();
        let mut used = Vec::new();
        for (jp, en) in &self.entries {
            if used.len() == GLOSSARY_MAX {
                break;
            }
            let mut hit = false;
            for t in &mut texts {
                hit |= claim(t, jp);
            }
            if hit {
                used.push((jp.clone(), en.clone()));
            }
        }
        used
    }
}

/// Mask every occurrence of `key` in `text` so shorter keys can't match
/// inside it; true if there was one.
fn claim(text: &mut String, key: &str) -> bool {
    if !text.contains(key) {
        return false;
    }
    *text = text.replace(key, "\u{0}");
    true
}

/// How many of `terms` (longest first) occur in `jp` but whose rendering
/// is missing from `en` (case-insensitive).
fn missed_terms(terms: &[(String, String)], jp: &str, en: &str) -> usize {
    if terms.is_empty() {
        return 0;
    }
    let en = en.to_lowercase();
    let mut jp = jp.to_string();
    terms
        .iter()
        .filter(|(k, v)| claim(&mut jp, k) && !en.contains(&v.to_lowercase()))
        .count()
}

/// `TranslatedBox` per input box; missing translations fall back to the
/// original text.
fn assemble(boxes: &[OcrBox], translations: &[Option<String>]) -> Vec<TranslatedBox> {
    boxes
        .iter()
        .zip(translations)
        .map(|(b, t)| TranslatedBox {
            x: b.x,
            y: b.y,
            w: b.w,
            h: b.h,
            original: b.text.clone(),
            translated: t.clone().unwrap_or_else(|| b.text.clone()),
        })
        .collect()
}

#[derive(Default)]
struct StreamOutcome {
    text: String,
    /// Generation stopped at max_len rather than EOS.
    truncated: bool,
    /// We dropped the stream once the answer was complete (usage unknown).
    stopped_early: bool,
    first_token: Option<Duration>,
    prompt_toks: usize,
    gen_toks: usize,
}

/// Stream tokens, calling `on_partial` (throttled) with the text so far.
/// With an `epoch`, returns `Cancelled` as soon as the translate epoch
/// moves; dropping the stream makes the engine cancel the sequence on its
/// next send. Stops early once `done(text so far, latest chunk)` says the
/// answer is complete (e.g. the model drifting into commentary, see
/// `answer_complete`).
async fn stream_to_end(
    model: &Model,
    request: RequestBuilder,
    epoch: Option<u64>,
    done: &dyn Fn(&str, &str) -> bool,
    on_partial: &mut dyn FnMut(&str),
) -> Result<StreamOutcome> {
    let t0 = Instant::now();
    let mut stream = model
        .stream_chat_request(request)
        .await
        .map_err(|e| anyhow!("stream_chat_request: {e:#}"))?;

    let mut out = StreamOutcome::default();
    let mut last_partial_emit = Instant::now();
    loop {
        let next = tokio::select! {
            biased;
            () = cancel_signal(epoch) => return Err(Cancelled.into()),
            next = stream.next() => next,
        };
        let Some(resp) = next else { break };
        match resp {
            Response::Chunk(ChatCompletionChunkResponse { choices, usage, .. }) => {
                if let Some(u) = usage {
                    out.prompt_toks = u.prompt_tokens;
                    out.gen_toks = u.completion_tokens;
                }
                let Some(choice) = choices.into_iter().next() else {
                    continue;
                };
                if let Some(content) = choice.delta.content {
                    out.first_token.get_or_insert_with(|| t0.elapsed());
                    out.text.push_str(&content);
                    if done(&out.text, &content) {
                        out.stopped_early = true;
                        break;
                    }
                    if last_partial_emit.elapsed() >= PARTIAL_THROTTLE {
                        if epoch.is_some_and(|e| translate::epoch() != e) {
                            return Err(Cancelled.into());
                        }
                        on_partial(&out.text);
                        last_partial_emit = Instant::now();
                    }
                }
                if let Some(reason) = choice.finish_reason {
                    out.truncated = reason == "length";
                    break;
                }
            }
            Response::Done(_) | Response::CompletionDone(_) => break,
            Response::ModelError(e, _) | Response::CompletionModelError(e, _) => {
                bail!("llm model error: {e}");
            }
            Response::InternalError(e) | Response::ValidationError(e) => {
                bail!("llm error: {e:#}");
            }
            other => {
                // Unexpected variant (e.g. a mis-detected chat template).
                eprintln!(
                    "translate: llm unexpected response variant {:?}",
                    std::mem::discriminant(&other)
                );
            }
        }
    }
    Ok(out)
}

/// Resolves once the translate epoch moves past `epoch`; never without one.
async fn cancel_signal(epoch: Option<u64>) {
    match epoch {
        Some(epoch) => translate::cancelled(epoch).await,
        None => std::future::pending().await,
    }
}

/// Byte index just past the first complete top-level `{…}` in `text`
/// (string- and escape-aware), if it has closed yet.
fn json_object_end(text: &str) -> Option<usize> {
    let start = text.find('{')?;
    let (mut depth, mut in_str, mut escaped) = (0usize, false, false);
    for (i, c) in text[start..].char_indices() {
        if in_str {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(start + i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Rough token count (1 per non-ASCII char, 1 per 4 ASCII) for budgeting.
fn approx_tokens(s: &str) -> usize {
    let ascii = s.bytes().filter(u8::is_ascii).count();
    s.chars().count() - ascii + ascii.div_ceil(4)
}

/// Parse `[N] body`, `N.`, `N)`, `N:` prefixes into `n` slots; unprefixed
/// lines append to the previous slot. Once a `[N]` prefix has been seen,
/// only bracketed indices count (so menu text like `1. Start` stays a
/// continuation). Commentary lines (`Note: …`) end the slot. While
/// `streaming`, an unterminated last line that is only the start of a
/// prefix (`[1`, `12`) is skipped rather than glued onto the previous slot.
fn parse_numbered_output(text: &str, n: usize, streaming: bool) -> Vec<Option<String>> {
    let (complete, tail) = match (streaming, text.rfind('\n')) {
        (false, _) => (text, ""),
        (true, Some(i)) => (&text[..i], &text[i + 1..]),
        (true, None) => ("", text),
    };
    let tail = Some(tail.trim()).filter(|t| !is_partial_prefix(t));

    let mut translations: Vec<Option<String>> = vec![None; n];
    let mut last_idx: Option<usize> = None;
    let mut bracketed = false;
    for raw in complete.lines().chain(tail) {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let prefix = parse_index_prefix(line).filter(|&(_, _, b)| b || !bracketed);
        if let Some((idx, body, b)) = prefix {
            bracketed |= b;
            last_idx = (1..=n).contains(&idx).then_some(idx);
            if let Some(idx) = last_idx {
                translations[idx - 1] = Some(body.to_string());
            }
        } else if is_commentary_line(line) {
            // Drop the note and anything else until the next index.
            last_idx = None;
        } else if let Some(idx) = last_idx {
            // Continuation of the previous translation.
            if let Some(prev) = translations[idx - 1].as_mut() {
                if !prev.is_empty() {
                    prev.push(' ');
                }
                prev.push_str(line);
            }
        }
    }
    translations
        .into_iter()
        .map(|t| {
            t.as_deref()
                .map(strip_commentary)
                .filter(|t| !t.is_empty())
                .map(str::to_string)
        })
        .collect()
}

/// True for an index prefix still being streamed: `[`, `[1`, `12`.
fn is_partial_prefix(line: &str) -> bool {
    let digits = line.strip_prefix('[').unwrap_or(line);
    !line.contains(']') && digits.trim().chars().all(|c| c.is_ascii_digit())
}

/// `Note: …`, `*(Note …`, `[Note …` — a model aside, not translation.
fn is_commentary_line(line: &str) -> bool {
    let l = line.trim_start_matches(['*', '_']);
    match l.strip_prefix(['(', '[']) {
        Some(rest) => rest
            .strip_prefix("Note")
            .is_some_and(|r| !r.starts_with(char::is_alphabetic)),
        None => l.starts_with("Note:") || l.starts_with("Note -"),
    }
}

const COMMENTARY_MARKERS: [&str; 3] = ["(Note:", "(Note -", "[Note:"];

/// True once the last segment's `[n]` line is finished and the model has
/// moved on to a blank line or commentary, or starts an inline note on that
/// line. Chatty fine-tunes (shisa) append notes after the answer; stopping
/// here skips decoding them (often 50+ tokens).
fn answer_complete(text: &str, n: usize) -> bool {
    let marker = format!("[{n}]");
    let Some(start) = text
        .match_indices(marker.as_str())
        .map(|(i, _)| i)
        .filter(|&i| i == 0 || text[..i].ends_with('\n'))
        .last()
    else {
        return false;
    };
    let (line, rest) = match text[start..].split_once('\n') {
        Some((line, rest)) => (line, Some(rest)),
        None => (&text[start..], None),
    };
    if COMMENTARY_MARKERS.iter().any(|m| line.contains(m)) {
        return true;
    }
    rest.is_some_and(|rest| {
        rest.starts_with('\n') || is_commentary_line(rest.split('\n').next().unwrap_or(""))
    })
}

/// Drop trailing model commentary like `*(Note: …)*` that chatty fine-tunes
/// (e.g. shisa) append despite the "NOTHING ELSE" instruction.
fn strip_commentary(s: &str) -> &str {
    let cut = COMMENTARY_MARKERS.iter().filter_map(|m| s.find(m)).min().unwrap_or(s.len());
    s[..cut].trim_end_matches(|c: char| c == '*' || c.is_whitespace())
}

/// `(idx, body, bracketed)` if the line starts with a recognized prefix.
fn parse_index_prefix(line: &str) -> Option<(usize, &str, bool)> {
    let bytes = line.as_bytes();
    if bytes.first() == Some(&b'[') {
        let close = line.find(']')?;
        let idx: usize = line[1..close].trim().parse().ok()?;
        return Some((idx, line[close + 1..].trim_start(), true));
    }
    let digit_end = line.find(|c: char| !c.is_ascii_digit())?;
    if digit_end == 0 {
        return None;
    }
    let rest = &line[digit_end..];
    let sep = rest.chars().next()?;
    if !matches!(sep, '.' | ')' | ':') {
        return None;
    }
    let idx: usize = line[..digit_end].parse().ok()?;
    Some((idx, line[digit_end + sep.len_utf8()..].trim_start(), false))
}

/// Per-session memory shared by every translator. In memory only — never
/// persisted, never logged beyond counts; cleared by `reset_session`.
struct Session {
    /// Bumped on reset so results of a request that started before it
    /// aren't learned afterwards.
    generation: u64,
    /// Translation memory: JP line → EN.
    memory: Lru<String>,
    /// Name plates: JP name → EN spelling.
    names: Lru<String>,
    /// Unconfirmed plates: JP → (EN, sightings, hash of the dialogue it
    /// was last seen with). Promoted to `names` on a second sighting with
    /// the same spelling next to different dialogue.
    candidates: Lru<(String, u32, u64)>,
    /// Last few dialogue lines, oldest first.
    context: VecDeque<ContextLine>,
}

struct ContextLine {
    jp: String,
    en: String,
    speaker: Option<String>,
}

/// Name/context block for one request plus counts for the log.
struct Hints {
    text: String,
    names: usize,
    context: usize,
    /// Glossary entries injected, longest key first.
    glossary: Vec<(String, String)>,
    romaji: usize,
}

/// Boxes resolved without the LLM, by source (for the log).
#[derive(Default)]
struct LocalCounts {
    cached: usize,
    glossary: usize,
    ui: usize,
    /// Non-Japanese boxes: hints only.
    other: usize,
}

impl std::fmt::Display for LocalCounts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} cached, {} glossary, {} ui, {} non-JP",
            self.cached, self.glossary, self.ui, self.other
        )
    }
}

static SESSION: LazyLock<Mutex<Session>> = LazyLock::new(|| {
    Mutex::new(Session {
        generation: 0,
        memory: Lru::new(MEMORY_CAP),
        names: Lru::new(NAMES_CAP),
        candidates: Lru::new(NAMES_CAP),
        context: VecDeque::new(),
    })
});

fn session() -> MutexGuard<'static, Session> {
    SESSION.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn reset_session() {
    let mut s = session();
    let (lines, names) = (s.memory.len(), s.names.len());
    s.clear();
    eprintln!("translate: session reset ({lines} lines, {names} names forgotten)");
}

impl Session {
    fn clear(&mut self) {
        self.generation += 1;
        self.memory.clear();
        self.names.clear();
        self.candidates.clear();
        self.context.clear();
    }

    /// "Glossary" + "Known names" + "Previous lines" for the segments about
    /// to be sent. Goes after the static preamble, so it never breaks the
    /// prefix cache.
    fn hints(
        &mut self,
        sent: &[&OcrBox],
        speaker: Option<&str>,
        glossary: &Glossary,
        romaji: &[&str],
    ) -> Hints {
        let texts: Vec<&str> = sent.iter().map(|b| b.text.as_str()).collect();
        let terms = glossary.matching(&texts);
        let on_screen = |jp: &str| sent.iter().any(|b| b.text.contains(jp));
        let learned = |jp: &str| glossary.get(jp).is_none();
        let relevant = self.names.iter().any(|(jp, _, _)| learned(jp) && on_screen(jp));
        // With none on screen (OCR may have garbled one), offer the most
        // recently used few instead.
        let mut names: Vec<(u64, String, String)> = self
            .names
            .iter()
            .filter(|(jp, _, _)| learned(jp) && (!relevant || on_screen(jp)))
            .map(|(jp, en, used)| (used, jp.clone(), en.clone()))
            .collect();
        names.sort_by_key(|&(used, _, _)| std::cmp::Reverse(used));
        names.truncate(if relevant { NAMES_MAX } else { NAMES_FALLBACK });
        if relevant {
            for (_, jp, _) in &names {
                self.names.touch(jp);
            }
        }
        // Stable order keeps consecutive prompts sharing a longer prefix.
        names.sort_by(|a, b| a.1.cmp(&b.1));

        let mut text = String::new();
        if !terms.is_empty() {
            // Sorted by key, like the names, for a stabler prefix.
            let mut list: Vec<String> =
                terms.iter().map(|(jp, en)| format!("{jp} = {en}")).collect();
            list.sort();
            text.push_str("Glossary (always use exactly these renderings): ");
            text.push_str(&list.join("; "));
            text.push_str("\n\n");
        }
        if !romaji.is_empty() {
            text.push_str("Romaji on screen: ");
            text.push_str(&romaji.join("; "));
            text.push_str("\n\n");
        }
        if !names.is_empty() {
            text.push_str("Known names (keep these spellings): ");
            let list: Vec<String> =
                names.iter().map(|(_, jp, en)| format!("{jp} = {en}")).collect();
            text.push_str(&list.join("; "));
            text.push_str("\n\n");
        }
        // Skip lines still on screen (also catches a typewriter line that
        // has since grown).
        let context: Vec<&ContextLine> = self
            .context
            .iter()
            .filter(|c| !sent.iter().any(|b| b.text.contains(c.jp.as_str())))
            .collect();
        if !context.is_empty() {
            text.push_str("Previous lines (context only — do NOT output these):\n");
            for c in &context {
                if let Some(speaker) = &c.speaker {
                    text.push_str(speaker);
                    text.push_str(": ");
                }
                text.push_str(&truncate(&c.jp, CONTEXT_JP_CHARS));
                text.push_str(" → ");
                text.push_str(&truncate(&c.en, CONTEXT_EN_CHARS));
                text.push('\n');
            }
            text.push('\n');
        }
        if let Some(speaker) = speaker {
            text.push_str("Speaker of these segments: ");
            text.push_str(speaker);
            text.push_str("\n\n");
        }
        Hints {
            text,
            names: names.len(),
            context: context.len(),
            glossary: terms,
            romaji: romaji.len(),
        }
    }

    /// Make the session consistent with a new glossary: learned names never
    /// shadow a glossary key, and remembered lines / context rendered under
    /// a `changed` key are retranslated. Returns (lines, names) dropped.
    fn apply_glossary(&mut self, glossary: &Glossary, changed: &[String]) -> (usize, usize) {
        let names = self.names.len();
        for (jp, _) in &glossary.entries {
            self.names.remove(jp);
            self.candidates.remove(jp);
        }
        let names = names - self.names.len();
        if changed.is_empty() {
            return (0, names);
        }
        // A request already in flight used the old glossary: don't let it
        // learn or cache anything.
        self.generation += 1;
        let touched = |jp: &str| changed.iter().any(|k| jp.contains(k.as_str()));
        let lines = self.memory.len();
        self.memory.retain(|jp| !touched(jp));
        self.context.retain(|c| !touched(&c.jp));
        (lines - self.memory.len(), names)
    }

    /// Count a sighting of an unconfirmed plate; returns its spelling once
    /// confirmed (same EN twice, next to different dialogue). First
    /// confirmed spelling wins — consistency is the point.
    fn sight_candidate(
        &mut self,
        jp: &str,
        en: &str,
        boxes: &[OcrBox],
        dialogue: &[usize],
    ) -> Option<String> {
        let mut h = std::hash::DefaultHasher::new();
        for &i in dialogue {
            std::hash::Hash::hash(&boxes[i].text, &mut h);
        }
        let dialogue_hash = std::hash::Hasher::finish(&h);
        let seen = match self.candidates.get(jp) {
            Some((prev, n, last)) if prev == en => n + u32::from(last != dialogue_hash),
            _ => 1,
        };
        if seen < 2 {
            self.candidates.put(jp.to_string(), (en.to_string(), seen, dialogue_hash));
            return None;
        }
        self.candidates.remove(jp);
        self.names.put(jp.to_string(), en.to_string());
        Some(en.to_string())
    }

    /// Learn from one capture's good translations (`None` = unknown): the
    /// name plate's spelling when the capture looks like plate + dialogue,
    /// and the dialogue lines as context for the next request.
    /// A glossary plate is never learned; its rendering is the speaker.
    fn learn(
        &mut self,
        generation: u64,
        boxes: &[OcrBox],
        good: &[Option<String>],
        glossary: &Glossary,
    ) {
        if generation != self.generation {
            return;
        }
        let (plate, dialogue) = layout(boxes);
        let mut speaker = None;
        if let Some(p) = plate {
            let jp = trim_brackets(&boxes[p].text);
            if let Some(en) = glossary.get(jp) {
                speaker = Some(en.to_string());
            } else if let Some(en) =
                good[p].as_deref().map(trim_brackets).filter(|en| looks_like_name(en))
            {
                speaker = self.names.get(jp);
                if speaker.is_none() {
                    speaker = self.sight_candidate(jp, en, boxes, &dialogue);
                }
            }
        }
        for &i in &dialogue {
            let Some(en) = &good[i] else { continue };
            let jp = &boxes[i].text;
            self.context.retain(|c| !jp.contains(c.jp.as_str()));
            self.context.push_back(ContextLine {
                jp: jp.clone(),
                en: en.clone(),
                speaker: speaker.clone(),
            });
            if self.context.len() > CONTEXT_LINES {
                self.context.pop_front();
            }
        }
    }
}

/// UI/HUD labels (some look like name plates) and their canonical
/// English. ASCII ones only count towards button-row legends.
const UI_LABELS: &[(&str, &str)] = &[
    ("オート", "Auto"), ("スキップ", "Skip"), ("ログ", "Log"), ("バックログ", "Backlog"),
    ("セーブ", "Save"), ("ロード", "Load"), ("クイックセーブ", "Quick Save"),
    ("クイックロード", "Quick Load"), ("Qセーブ", "Q.Save"), ("Qロード", "Q.Load"),
    ("Q.セーブ", "Q.Save"), ("Q.ロード", "Q.Load"), ("メニュー", "Menu"), ("設定", "Settings"),
    ("システム", "System"), ("オプション", "Options"), ("コンフィグ", "Settings"),
    ("タイトル", "Title"), ("ボイス", "Voice"), ("履歴", "History"), ("ヘルプ", "Help"),
    ("戻る", "Back"), ("閉じる", "Close"), ("終了", "Exit"), ("次へ", "Next"), ("決定", "OK"),
    ("キャンセル", "Cancel"), ("はい", "Yes"), ("いいえ", "No"), ("既読", "Read"),
    ("非表示", "Hide"), ("早送り", "Fast-forward"), ("自動", "Auto"), ("ウィンドウ", "Window"),
    ("Q.SAVE", "Q.Save"), ("Q.LOAD", "Q.Load"), ("QSAVE", "Q.Save"), ("QLOAD", "Q.Load"),
    ("SAVE", "Save"), ("LOAD", "Load"), ("AUTO", "Auto"), ("SKIP", "Skip"), ("LOG", "Log"),
    ("BACKLOG", "Backlog"), ("MENU", "Menu"), ("CONFIG", "Settings"), ("SYSTEM", "System"),
    ("OPTION", "Options"), ("TITLE", "Title"), ("HIDE", "Hide"), ("CLOSE", "Close"),
    ("BACK", "Back"), ("VOICE", "Voice"), ("EXIT", "Exit"),
];

/// Canonical English for a known UI label (ASCII case-insensitive).
fn ui_label(t: &str) -> Option<&'static str> {
    let t = t.trim();
    UI_LABELS.iter().find(|(jp, _)| jp.eq_ignore_ascii_case(t)).map(|(_, en)| *en)
}

/// A button row / legend OCR'd as one line ("台ログ8オート自早り",
/// "Qセーブ Qロード オート スキップ"): at least two UI labels covering at
/// least half its letters, no sentence punctuation, at most one stray
/// hiragana. Sent, the model only invents labels for it.
fn is_ui_legend(text: &str) -> bool {
    let chars: Vec<char> = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if chars.iter().any(|c| "。、！？!?「」『』".contains(*c)) {
        return false;
    }
    let (mut labels, mut covered, mut other, mut stray_kana) = (0usize, 0usize, 0usize, 0usize);
    let mut i = 0;
    while i < chars.len() {
        let rest = &chars[i..];
        let label = UI_LABELS
            .iter()
            .map(|(jp, _)| jp.chars().count())
            .zip(UI_LABELS)
            .filter(|&(n, (jp, _))| n <= rest.len() && rest[..n].iter().copied().eq(jp.chars()))
            .map(|(n, _)| n)
            .max();
        if let Some(n) = label {
            labels += 1;
            covered += n;
            i += n;
            continue;
        }
        let c = chars[i];
        // Digits and ASCII marks are usually icons or separators.
        if !(c.is_ascii_digit() || c.is_ascii_punctuation()) {
            other += 1;
            stray_kana += usize::from(is_hiragana(c));
        }
        i += 1;
    }
    labels >= 2 && covered >= other && stray_kana <= 1
}

/// Latin text in the capture that reads as a romanized Japanese name
/// ("MIYUKI SONE", "Akiya"), offered as a reading hint; at most 4.
fn romaji_on_screen(boxes: &[OcrBox]) -> Vec<&str> {
    let mut found: Vec<&str> = Vec::new();
    for b in boxes {
        let t = b.text.trim();
        if found.len() == 4 || found.contains(&t) || crate::ocr::has_japanese(t) {
            continue;
        }
        let words: Vec<&str> = t.split_whitespace().collect();
        let letters = t.chars().filter(|c| c.is_alphabetic()).count();
        // One word must be name-length; two or three read as given + family name.
        let shaped = match words.len() {
            1 => letters >= 5,
            2 | 3 => letters >= 4,
            _ => false,
        };
        if shaped
            && t.len() <= 32
            && words.iter().all(|w| is_romaji_word(w) && ui_label(w).is_none())
        {
            found.push(t);
        }
    }
    found
}

/// Spelled like Hepburn romaji — consonant(+y/h) + vowel syllables, n,
/// doubled consonants, macrons ("Shō", "SONE", "Kenta"; not "SAVE",
/// "SKIP", "CONTINUE").
fn is_romaji_word(w: &str) -> bool {
    let w: Vec<char> = w
        .trim_matches(['.', ',', '-', '\''])
        .chars()
        .flat_map(char::to_lowercase)
        .map(|c| match c {
            'ā' | 'â' => 'a',
            'ī' | 'î' => 'i',
            'ū' | 'û' => 'u',
            'ē' | 'ê' => 'e',
            'ō' | 'ô' => 'o',
            c => c,
        })
        .collect();
    let vowel = |c: char| "aeiou".contains(c);
    w.len() >= 2
        && w.iter().enumerate().all(|(i, &c)| {
            if vowel(c) || c == 'n' {
                return true;
            }
            let Some(&next) = w.get(i + 1) else { return false };
            match c {
                'c' => next == 'h',
                'b' | 'd' | 'f' | 'g' | 'h' | 'j' | 'k' | 'm' | 'p' | 'r' | 's' | 't' | 'w'
                | 'y' | 'z' => {
                    vowel(next)
                        || (next == 'y' && "kgnhbpmrj".contains(c))
                        || (next == 'h' && c == 's')
                        || (next == 's' && c == 't')
                        || (next == 'c' && c == 't')
                        || (next == c && "kstp".contains(c))
                }
                _ => false,
            }
        })
}

/// Katakana-only text (old games without kanji) reads better to the model
/// as hiragana. Words with ー or small vowel kana (loanwords: ゲーム,
/// ティー) stay katakana, and so do name-plate-shaped boxes. Display and
/// cache keys keep the original.
fn prompt_text(b: &OcrBox) -> Cow<'_, str> {
    let t = b.text.as_str();
    let katakana = t.chars().filter(|&c| is_katakana(c)).count();
    if katakana < 4 || t.chars().any(|c| is_hiragana(c) || is_kanji(c)) || is_name_plate(b) {
        return Cow::Borrowed(t);
    }
    let mut out = String::with_capacity(t.len());
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        if word.chars().any(|c| "ーァィゥェォヴ".contains(c)) {
            out.push_str(word);
        } else {
            out.extend(word.chars().map(to_hiragana));
        }
        word.clear();
    };
    for c in t.chars() {
        if c.is_whitespace() || "、。，．！？!?「」『』…・".contains(c) {
            flush(&mut word, &mut out);
            out.push(c);
        } else {
            word.push(c);
        }
    }
    flush(&mut word, &mut out);
    if out == t { Cow::Borrowed(t) } else { Cow::Owned(out) }
}

fn is_katakana(c: char) -> bool {
    ('\u{30A1}'..='\u{30FA}').contains(&c)
}

fn is_hiragana(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c)
}

fn is_kanji(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}' | '々')
}

fn to_hiragana(c: char) -> char {
    match c {
        '\u{30A1}'..='\u{30F6}' | '\u{30FD}'..='\u{30FE}' => {
            char::from_u32(c as u32 - 0x60).unwrap_or(c)
        }
        _ => c,
    }
}

/// One sentence OCR'd as several boxes sometimes comes back with the whole
/// translation on every line. Keep it (its longest variant) in the first
/// slot of each run of adjacent near-duplicates and blank the rest. Slots
/// with the same source text are left alone. Returns the slots in a run.
fn collapse_duplicates(slots: &mut [Option<String>], sources: &[&str]) -> Vec<bool> {
    let mut dup = vec![false; slots.len()];
    let mut anchor: Option<usize> = None;
    for j in 0..slots.len() {
        let Some(t) = slots[j].as_deref() else { continue };
        let run = anchor.and_then(|a| {
            let prev = slots[a].as_deref()?;
            (sources[a] != sources[j] && near_duplicate(prev, t))
                .then(|| (a, letters(t).len() > letters(prev).len()))
        });
        let Some((a, longer)) = run else {
            anchor = Some(j);
            continue;
        };
        if longer {
            slots.swap(a, j);
        }
        slots[j] = Some(String::new());
        dup[a] = true;
        dup[j] = true;
    }
    dup
}

/// Lowercase letters and digits only.
fn letters(s: &str) -> Vec<char> {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// Same words modulo case/punctuation, one inside the other, or ≥ 80%
/// shared character bigrams — for lines of at least 12 letters.
fn near_duplicate(a: &str, b: &str) -> bool {
    let (a, b) = (letters(a), letters(b));
    let (short, long) = if a.len() <= b.len() { (&a, &b) } else { (&b, &a) };
    if short.len() < 12 {
        return false;
    }
    if long.windows(short.len()).any(|w| w == short.as_slice()) {
        return true;
    }
    let mut grams: HashMap<(char, char), usize> = HashMap::new();
    for w in a.windows(2) {
        *grams.entry((w[0], w[1])).or_default() += 1;
    }
    let mut shared = 0usize;
    for w in b.windows(2) {
        if let Some(n) = grams.get_mut(&(w[0], w[1])).filter(|n| **n > 0) {
            *n -= 1;
            shared += 1;
        }
    }
    let total = (a.len() - 1) + (b.len() - 1);
    shared * 2 * 5 >= total * 4
}

/// `(plate, dialogue)`: the capture's speaker plate — exactly one
/// plate-shaped box directly above or left of a dialogue box — and the
/// dialogue boxes.
fn layout(boxes: &[OcrBox]) -> (Option<usize>, Vec<usize>) {
    let shaped: Vec<usize> = (0..boxes.len()).filter(|&i| is_name_plate(&boxes[i])).collect();
    let dialogue: Vec<usize> = (0..boxes.len())
        .filter(|i| !shaped.contains(i) && is_dialogue(&boxes[*i]))
        .collect();
    let mut plates = shaped
        .into_iter()
        .filter(|&p| dialogue.iter().any(|&d| labels(&boxes[p], &boxes[d])));
    let plate = plates.next().filter(|_| plates.next().is_none());
    (plate, dialogue)
}

/// `p` sits just above `d` (anywhere over its box: games put the plate on
/// the speaker's side, and a short line's text ends well before the box's
/// right edge — so the reach is in plate heights, not the text's width) or
/// just left of its first line — where a speaker plate goes.
fn labels(p: &OcrBox, d: &OcrBox) -> bool {
    let (px, py, pw, ph) = (p.x as i64, p.y as i64, p.w as i64, p.h as i64);
    let (dx, dy, dw) = (d.x as i64, d.y as i64, d.w as i64);
    let above_gap = dy - (py + ph);
    let above = (-ph / 2..=3 * ph).contains(&above_gap)
        && px < dx + dw.max(36 * ph)
        && px + pw > dx - 4 * ph;
    let left_gap = dx - (px + pw);
    let left = (-ph / 2..=4 * ph).contains(&left_gap) && (py - dy).abs() <= ph;
    above || left
}

/// Short, punctuation-free, horizontal Japanese box that isn't a known UI
/// label — the prompt's name-plate shape.
fn is_name_plate(b: &OcrBox) -> bool {
    let t = trim_brackets(&b.text);
    let n = t.chars().count();
    (1..=6).contains(&n)
        && crate::ocr::has_japanese(t)
        && !t.chars().any(|c| {
            c.is_ascii_alphanumeric() || "。、，,.！？!?「」『』（）()…‥：:".contains(c)
        })
        && !crate::ocr::is_vertical(b)
        && b.w <= b.h.saturating_mul(8)
        && ui_label(t).is_none()
}

/// A plate hiding the speaker's name: "？？？" (1–4 question marks), plate-
/// shaped.
fn is_hidden_plate(b: &OcrBox) -> bool {
    let t = trim_brackets(&b.text);
    (1..=4).contains(&t.chars().count())
        && t.chars().all(|c| matches!(c, '?' | '？'))
        && !crate::ocr::is_vertical(b)
        && b.w <= b.h.saturating_mul(8)
}

/// A line of dialogue: six or more characters, or a short one with
/// sentence punctuation ("だな。", "あ?").
fn is_dialogue(b: &OcrBox) -> bool {
    crate::ocr::has_japanese(&b.text)
        && (b.text.chars().count() >= 6 || b.text.contains(['。', '!', '?', '！', '？', '…', '、']))
}

/// 1–3 capitalised words, letters only — "Akiya", "Shō", "Mr. Tanaka".
fn looks_like_name(en: &str) -> bool {
    let words: Vec<&str> = en.split_whitespace().collect();
    (1..=3).contains(&words.len())
        && en.chars().count() <= 32
        && words.iter().all(|w| w.starts_with(char::is_uppercase))
        && en.chars().all(|c| c.is_alphabetic() || matches!(c, ' ' | '-' | '\'' | '.'))
        && !crate::ocr::has_japanese(en)
}

fn trim_brackets(s: &str) -> &str {
    s.trim()
        .trim_matches(['【', '】', '［', '］', '〔', '〕', '《', '》', '[', ']', '"'])
        .trim()
}

fn truncate(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((cut, _)) => format!("{}…", &s[..cut]),
        None => s.to_string(),
    }
}

/// String-keyed map with least-recently-used eviction.
struct Lru<V> {
    map: HashMap<String, (V, u64)>,
    tick: u64,
    cap: usize,
}

impl<V: Clone> Lru<V> {
    fn new(cap: usize) -> Self {
        Self { map: HashMap::new(), tick: 0, cap }
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn clear(&mut self) {
        self.map.clear();
    }

    fn get(&mut self, k: &str) -> Option<V> {
        self.tick += 1;
        let tick = self.tick;
        self.map.get_mut(k).map(|(v, used)| {
            *used = tick;
            v.clone()
        })
    }

    fn touch(&mut self, k: &str) {
        let _ = self.get(k);
    }

    /// Like `get`, without counting as a use.
    fn peek(&self, k: &str) -> Option<&V> {
        self.map.get(k).map(|(v, _)| v)
    }

    fn remove(&mut self, k: &str) {
        self.map.remove(k);
    }

    fn retain(&mut self, mut keep: impl FnMut(&str) -> bool) {
        self.map.retain(|k, _| keep(k));
    }

    fn put(&mut self, k: String, v: V) {
        self.tick += 1;
        self.map.insert(k, (v, self.tick));
        if self.map.len() > self.cap {
            let oldest = self
                .map
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest {
                self.map.remove(&k);
            }
        }
    }

    fn iter(&self) -> impl Iterator<Item = (&String, &V, u64)> {
        self.map.iter().map(|(k, (v, used))| (k, v, *used))
    }
}
