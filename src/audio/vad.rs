//! Voice activity detection + utterance segmentation over 16 kHz mono.
//!
//! Silero VAD (ONNX, CPU: ~0.1 ms per 32 ms frame) when a model path is
//! configured, else an energy gate with an adaptive noise floor. The
//! energy gate can't tell voice from music, so with BGM it leans on the
//! ASR's no-speech / hallucination filtering.

use std::collections::VecDeque;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use ort::session::Session;
use ort::session::builder::SessionBuilder;
use ort::value::{Tensor, TensorRef};

use super::SAMPLE_RATE;

/// Samples per VAD frame (Silero's fixed window at 16 kHz: 32 ms).
pub const FRAME: usize = 512;
/// Silero v5 wants the previous frame's last 64 samples prepended.
const CONTEXT: usize = 64;

const START_PROB: f32 = 0.5;
const END_PROB: f32 = 0.35;
/// Audio kept from before the speech onset (soft consonants, breaths).
const PRE_ROLL: usize = SAMPLE_RATE * 3 / 10;
/// Trailing non-speech that ends an utterance. Voiced lines pause
/// mid-sentence for effect; shorter cuts split them into fragments that
/// translate badly.
const END_SILENCE: usize = SAMPLE_RATE * 8 / 10;
/// Past SOFT_MAX a short pause is enough to cut; MAX cuts regardless.
const SOFT_MAX: usize = SAMPLE_RATE * 10;
const SOFT_SILENCE: usize = SAMPLE_RATE / 5;
const MAX: usize = SAMPLE_RATE * 15;
/// Non-speech kept after the last speech frame.
const TRAIL_PAD: usize = SAMPLE_RATE / 5;
/// Utterances with less detected speech than this are dropped.
const MIN_SPEECH: usize = SAMPLE_RATE * 2 / 5;

pub enum Vad {
    Silero {
        session: Session,
        state: Vec<f32>,
        input: Vec<f32>,
    },
    Energy {
        /// Running noise floor estimate, dBFS.
        floor: f32,
    },
}

impl Vad {
    /// Empty path = energy gate.
    pub fn new(model_path: &str) -> Result<Self> {
        if model_path.is_empty() {
            return Ok(Self::Energy { floor: -60.0 });
        }
        let path = Path::new(model_path);
        if !path.is_file() {
            bail!("VAD model not found: {}", path.display());
        }
        let ort_err = |e: ort::Error<SessionBuilder>| anyhow!(ort::Error::<()>::from(e));
        // Tiny model: one CPU thread, no GPU.
        let session = Session::builder()?
            .with_intra_threads(1)
            .map_err(ort_err)?
            .with_inter_threads(1)
            .map_err(ort_err)?
            .with_intra_op_spinning(false)
            .map_err(ort_err)?
            .commit_from_file(path)
            .with_context(|| format!("load {}", path.display()))?;
        Ok(Self::Silero {
            session,
            state: vec![0.0; 2 * 128],
            input: vec![0.0; CONTEXT + FRAME],
        })
    }

    pub fn reset(&mut self) {
        match self {
            Self::Silero { state, input, .. } => {
                state.fill(0.0);
                input.fill(0.0);
            }
            Self::Energy { floor } => *floor = -60.0,
        }
    }

    /// Speech probability of one FRAME-sample frame.
    pub fn prob(&mut self, frame: &[f32]) -> Result<f32> {
        match self {
            Self::Silero { session, state, input } => {
                // Slide: last CONTEXT samples of the previous frame + this one.
                input.copy_within(FRAME.., 0);
                input[CONTEXT..].copy_from_slice(frame);
                let x = TensorRef::from_array_view(([1usize, CONTEXT + FRAME], &input[..]))?;
                let s = TensorRef::from_array_view(([2usize, 1, 128], &state[..]))?;
                let sr = Tensor::from_array(((), vec![SAMPLE_RATE as i64]))?;
                let out = session.run(ort::inputs!["input" => x, "state" => s, "sr" => sr])?;
                let (_, p) = out[0].try_extract_tensor::<f32>()?;
                let p = p.first().copied().unwrap_or(0.0);
                let (_, st) = out[1].try_extract_tensor::<f32>()?;
                if st.len() == state.len() {
                    state.copy_from_slice(st);
                }
                Ok(p)
            }
            Self::Energy { floor } => {
                let ms = frame.iter().map(|x| x * x).sum::<f32>() / frame.len().max(1) as f32;
                let db = 10.0 * ms.max(1e-12).log10();
                // Floor follows dips immediately, rises ~1.5 dB/s.
                *floor = if db < *floor { db } else { *floor + 0.05 };
                Ok(if db > (*floor + 12.0).max(-50.0) { 1.0 } else { 0.0 })
            }
        }
    }
}

/// Turns a frame stream into utterances.
pub struct Segmenter {
    vad: Vad,
    pre: VecDeque<f32>,
    cur: Vec<f32>,
    in_speech: bool,
    /// Non-speech samples since the last speech frame.
    silence: usize,
    /// Speech samples in `cur`.
    speech: usize,
    /// Samples pushed since the last reset; where `cur` starts; where the
    /// last returned utterance started.
    seen: usize,
    start: usize,
    last_start: usize,
}

impl Segmenter {
    pub fn new(vad: Vad) -> Self {
        Self {
            vad,
            pre: VecDeque::with_capacity(PRE_ROLL + FRAME),
            cur: Vec::new(),
            in_speech: false,
            silence: 0,
            speech: 0,
            seen: 0,
            start: 0,
            last_start: 0,
        }
    }

    /// Stream time (s) where the last returned utterance starts.
    pub fn last_start(&self) -> f32 {
        self.last_start as f32 / SAMPLE_RATE as f32
    }

    /// Forget any partial utterance (stream restart).
    pub fn reset(&mut self) {
        self.vad.reset();
        self.pre.clear();
        self.cur.clear();
        self.in_speech = false;
        self.silence = 0;
        self.speech = 0;
        self.seen = 0;
    }

    /// Feeds one FRAME-sample frame; returns a finished utterance, if any.
    pub fn push(&mut self, frame: &[f32]) -> Result<Option<Vec<f32>>> {
        let p = self.vad.prob(frame)?;
        let pos = self.seen;
        self.seen += frame.len();
        if !self.in_speech {
            if p >= START_PROB {
                self.in_speech = true;
                self.start = pos - self.pre.len();
                self.cur.clear();
                self.cur.extend(self.pre.drain(..));
                self.cur.extend_from_slice(frame);
                self.speech = frame.len();
                self.silence = 0;
            } else {
                self.pre.extend(frame);
                let excess = self.pre.len().saturating_sub(PRE_ROLL);
                self.pre.drain(..excess);
            }
            return Ok(None);
        }

        self.cur.extend_from_slice(frame);
        if p >= END_PROB {
            self.speech += frame.len();
            self.silence = 0;
        } else {
            self.silence += frame.len();
        }
        let ended = self.silence >= END_SILENCE
            || (self.cur.len() >= SOFT_MAX && self.silence >= SOFT_SILENCE);
        if ended {
            return Ok(self.finish());
        }
        if self.cur.len() >= MAX {
            // Mid-speech cut: the next utterance continues seamlessly.
            let out = self.take();
            self.in_speech = true;
            self.start = self.seen;
            return Ok(out);
        }
        Ok(None)
    }

    /// End of stream: flush whatever is in progress.
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        if self.in_speech { self.finish() } else { None }
    }

    fn finish(&mut self) -> Option<Vec<f32>> {
        let keep = self.cur.len() - self.silence.saturating_sub(TRAIL_PAD).min(self.cur.len());
        self.cur.truncate(keep);
        self.pre.clear();
        let out = self.take();
        self.in_speech = false;
        out
    }

    fn take(&mut self) -> Option<Vec<f32>> {
        let speech = std::mem::take(&mut self.speech);
        self.silence = 0;
        self.last_start = self.start;
        let cur = std::mem::take(&mut self.cur);
        (speech >= MIN_SPEECH).then_some(cur)
    }
}
