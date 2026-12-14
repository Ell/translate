use crate::config;
use crate::ocr::OcrBox;
use anyhow::Result;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::Notify;

#[derive(Debug, Clone)]
pub struct TranslatedBox {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub original: String,
    pub translated: String,
}

pub trait Translator: Send + Sync {
    fn translate(&self, boxes: &[OcrBox]) -> Result<Vec<TranslatedBox>>;
    /// Upper bound on generated tokens per request (live-adjustable).
    fn set_max_tokens(&self, n: u32);
    /// Replace the user glossary (JP term → required EN rendering). It
    /// beats learned names; remembered lines using a changed term are
    /// retranslated.
    fn set_glossary(&self, glossary: &BTreeMap<String, String>);
    /// Auxiliary greedy completion (`system` + `user` → reply text), e.g.
    /// the dub cast's character-trait questions. Its own path: never
    /// cancelled by `cancel_inflight`, bounded by a short timeout, never
    /// touches the translation session. Never logs text.
    fn complete(&self, system: &str, user: &str, max_tokens: usize) -> Result<String>;
    /// Romanized speaker of the dialogue in `boxes` (`out` = this
    /// capture's translations, same order): the name plate as displayed
    /// (glossary rendering first), else the confirmed learned name. None
    /// for narration, unknown speakers and UI. No model call.
    fn speaker(&self, boxes: &[OcrBox], out: &[TranslatedBox]) -> Option<String>;
    /// The dialogue's name plate as OCR'd (source text, brackets trimmed):
    /// the speaker's stable identity, whatever `speaker` renders it as. A
    /// hidden speaker's "？？？" plate counts too. None without a plate.
    /// No model call.
    fn plate(&self, boxes: &[OcrBox]) -> Option<String>;
}

/// Loads the model and warms the prefix cache with the static prompt.
/// Blocking (seconds) — call off the UI thread.
pub fn build(cfg: &config::Translation) -> Result<Box<dyn Translator>> {
    Ok(Box::new(crate::translate_llm::LlmTranslator::new(cfg)?))
}

/// Bumped by `cancel_inflight`. A translate() call remembers the epoch it
/// started under and aborts once it changes.
static EPOCH: AtomicU64 = AtomicU64::new(0);
static CANCEL_WAKE: Notify = Notify::const_new();

/// Abort any translate() call currently in flight; it returns an error
/// for which `is_cancelled` is true.
pub fn cancel_inflight() {
    EPOCH.fetch_add(1, Ordering::SeqCst);
    CANCEL_WAKE.notify_waiters();
}

/// Forget all in-memory session state: learned names, recent dialogue
/// context and the translation memory. Nothing is persisted either way.
pub fn reset_session() {
    crate::translate_llm::reset_session();
}

pub fn is_cancelled(err: &anyhow::Error) -> bool {
    err.chain().any(|e| e.is::<Cancelled>())
}

#[derive(Debug)]
pub(crate) struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("translation cancelled")
    }
}

impl std::error::Error for Cancelled {}

pub(crate) fn epoch() -> u64 {
    EPOCH.load(Ordering::SeqCst)
}

/// Resolves once `cancel_inflight` has been called since `epoch`.
pub(crate) async fn cancelled(epoch: u64) {
    loop {
        // Register before checking so a bump in between isn't missed.
        let mut wake = std::pin::pin!(CANCEL_WAKE.notified());
        wake.as_mut().enable();
        if EPOCH.load(Ordering::SeqCst) != epoch {
            return;
        }
        wake.await;
    }
}
