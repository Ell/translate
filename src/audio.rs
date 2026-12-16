//! Spoken-line subtitles: game audio → VAD → Japanese ASR.
//!
//! Two threads. Capture + VAD: a `parec` child streams 16 kHz mono f32
//! (audio/capture.rs), Silero VAD or an energy gate cuts it into
//! utterances (audio/vad.rs). ASR: a Whisper-architecture model on the
//! GPU via candle (audio/whisper.rs). A small queue between them drops the
//! oldest utterance when ASR falls behind. Transcripts only ever go to
//! `on_utterance` (and to stdout in `test-audio`); logs carry counts and
//! timings. Our own dub playback is never transcribed: capture that can
//! hear it (a monitor) is dropped while it plays.

#[cfg(unix)]
mod capture;
#[cfg(windows)]
#[path = "audio/capture_win32.rs"]
mod capture;
mod vad;
mod whisper;

use std::collections::VecDeque;
use std::io::Read;
use std::path::Path;
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};

use crate::config;
use vad::{FRAME, Segmenter, Vad};
use whisper::{Asr, Transcript};

const SAMPLE_RATE: usize = whisper::SAMPLE_RATE;
/// Utterances waiting for ASR; beyond this the oldest is dropped.
const QUEUE_CAP: usize = 3;
/// How often the capture thread re-checks which stream to record.
const WATCH_EVERY: Duration = Duration::from_secs(3);
/// Longest stop()/drop() waits for the threads.
const STOP_WAIT: Duration = Duration::from_millis(1500);
/// Capture stays muted this long after the dub stops speaking (playback
/// and parec latency): its tail must not reach the ASR either.
const DUB_TAIL: Duration = Duration::from_millis(300);
/// Whisper's silence rule: likely <|nospeech|> and unsure text.
const NO_SPEECH_PROB: f32 = 0.6;
const NO_SPEECH_LOGPROB: f32 = -1.0;
/// Below this mean token log-prob the text is mostly guesswork.
const MIN_AVG_LOGPROB: f32 = -1.2;
/// Things Whisper-family models "hear" in music, noise and silence (from
/// YouTube outros in the training data). Compared without punctuation or
/// spaces; an utterance that is nothing but these is dropped.
const HALLUCINATIONS: &[&str] = &[
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "ご清聴ありがとうございました",
    "最後までご視聴いただきありがとうございました",
    "最後までご視聴頂きありがとうございました",
    "ご覧いただきありがとうございます",
    "チャンネル登録よろしくお願いします",
    "チャンネル登録お願いします",
    "チャンネル登録",
    "高評価",
    "字幕",
];

/// Running capture + ASR pipeline. Stops on `stop()` or drop: kills the
/// parec child, joins both threads, frees the model.
pub struct AudioHandle {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl AudioHandle {
    pub fn stop(self) {}
}

impl Drop for AudioHandle {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        if let Some(mut child) = self.shared.child.lock().unwrap().take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        // Under the queue lock, so the ASR thread can't miss the wakeup
        // between its stop check and its wait.
        {
            let _q = self.shared.queue.lock().unwrap();
            self.shared.cv.notify_all();
        }
        // Both threads notice within ~100 ms, except mid-transcription
        // (~0.1 s on GPU, seconds on a CPU fallback). Past the deadline
        // they're left to exit on their own; the ASR thread frees the
        // model when it does.
        let deadline = Instant::now() + STOP_WAIT;
        while Instant::now() < deadline && !self.threads.iter().all(|t| t.is_finished()) {
            std::thread::sleep(Duration::from_millis(10));
        }
        for t in self.threads.drain(..) {
            if t.is_finished() {
                let _ = t.join();
            }
        }
    }
}

// The overlay keeps the handle in a static.
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<AudioHandle>();
};

struct Shared {
    stop: AtomicBool,
    queue: Mutex<VecDeque<Utterance>>,
    cv: Condvar,
    /// The live parec, so stop() can unblock the capture thread's read.
    child: Mutex<Option<Child>>,
}

impl Shared {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    /// Sleeps up to `d`, returning early (true) on stop.
    fn sleep(&self, d: Duration) -> bool {
        let end = Instant::now() + d;
        while Instant::now() < end {
            if self.stopped() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        self.stopped()
    }

    fn enqueue(&self, pcm: Vec<f32>) {
        let mut q = self.queue.lock().unwrap();
        if q.len() >= QUEUE_CAP {
            q.pop_front();
            eprintln!("audio: ASR behind, dropped the oldest utterance");
        }
        q.push_back(Utterance { pcm, ended: Instant::now() });
        self.cv.notify_one();
    }
}

struct Utterance {
    pcm: Vec<f32>,
    ended: Instant,
}

/// What the ASR thread reports per utterance (test-audio prints all of
/// it; start() forwards only accepted text).
struct Heard {
    transcript: Transcript,
    accepted: bool,
    secs: f32,
    /// Utterance end → transcript ready.
    latency_ms: f32,
}

/// Captures audio, segments speech, transcribes Japanese and calls
/// `on_utterance(jp_text)` once per finished utterance from a background
/// thread. Never logs transcripts.
///
/// Blocking: loads and warms up the ASR model (a few seconds, ~1.5 GB
/// VRAM) before returning, so call it off the UI thread. Capture problems
/// (no matching app yet, parec exiting) don't fail start(): the capture
/// thread logs and retries every few seconds.
pub fn start(
    cfg: &config::Audio,
    on_utterance: Box<dyn Fn(String) + Send + Sync>,
) -> Result<AudioHandle> {
    if cfg!(windows) {
        bail!("Voice subtitles aren't supported on Windows yet.");
    }
    start_inner(
        cfg,
        Box::new(move |h: Heard| {
            if h.accepted {
                on_utterance(h.transcript.text);
            }
        }),
    )
}

fn start_inner(cfg: &config::Audio, sink: Box<dyn Fn(Heard) + Send>) -> Result<AudioHandle> {
    let seg = Segmenter::new(Vad::new(&cfg.vad_model_path)?);
    let asr = load_asr(cfg)?;
    let shared = Arc::new(Shared {
        stop: AtomicBool::new(false),
        queue: Mutex::new(VecDeque::new()),
        cv: Condvar::new(),
        child: Mutex::new(None),
    });
    let source = cfg.source.clone();
    let s = shared.clone();
    let capture = std::thread::Builder::new()
        .name("audio-capture".into())
        .spawn(move || capture_loop(&s, &source, seg))?;
    let s = shared.clone();
    let asr = std::thread::Builder::new()
        .name("audio-asr".into())
        .spawn(move || asr_loop(&s, asr, sink))?;
    Ok(AudioHandle { shared, threads: vec![capture, asr] })
}

fn load_asr(cfg: &config::Audio) -> Result<Asr> {
    if cfg.asr_model_path.is_empty() {
        bail!("[audio] asr_model_path is not set");
    }
    let mut asr = Asr::load(Path::new(&cfg.asr_model_path))?;
    // First run loads kernels / cuBLAS handles: keep that off the first line.
    asr.transcribe(&vec![0.0; SAMPLE_RATE])?;
    Ok(asr)
}

fn capture_loop(shared: &Shared, source: &str, mut seg: Segmenter) {
    let mut buf = vec![0u8; FRAME * 4];
    let mut frame = vec![0f32; FRAME];
    let mut warned = false;
    while !shared.stopped() {
        let started = capture::resolve(source).and_then(|t| Ok((capture::spawn(&t)?, t)));
        let (mut child, target) = match started {
            Ok(c) => c,
            Err(e) => {
                if !warned {
                    eprintln!("audio: capture not started: {e:#} (retrying)");
                    warned = true;
                }
                // Short: the game's first line plays right as its stream appears.
                shared.sleep(Duration::from_secs(1));
                continue;
            }
        };
        warned = false;
        let Some(mut out) = child.stdout.take() else { break };
        {
            let mut slot = shared.child.lock().unwrap();
            if shared.stopped() {
                let _ = child.kill();
                let _ = child.wait();
                break;
            }
            *slot = Some(child);
        }
        eprintln!("audio: capturing {}", target.kind());
        seg.reset();
        // A device / monitor also carries our dub playback; one app's own
        // stream doesn't (and is never the dub's, see capture::resolve).
        let hears_dub = !matches!(target, capture::Target::SinkInput(_));
        let mut muted_until: Option<Instant> = None;
        let ended = AtomicBool::new(false);
        std::thread::scope(|scope| {
            // parec doesn't exit when the app's stream or the device goes
            // away (it just stops delivering), and a restarted game gets a
            // new stream: re-resolve now and then, and restart parec (by
            // killing it, which ends the read below) when the answer changes.
            scope.spawn(|| {
                let mut next = Instant::now() + WATCH_EVERY;
                while !ended.load(Ordering::SeqCst) && !shared.stopped() {
                    std::thread::sleep(Duration::from_millis(100));
                    if Instant::now() < next {
                        continue;
                    }
                    next = Instant::now() + WATCH_EVERY;
                    if capture::resolve(source).ok().as_ref() != Some(&target) {
                        if let Some(child) = shared.child.lock().unwrap().as_mut() {
                            let _ = child.kill();
                        }
                        break;
                    }
                }
            });
            while out.read_exact(&mut buf).is_ok() {
                if hears_dub {
                    if crate::dub::is_speaking() {
                        if muted_until.is_none() {
                            // The utterance the dub cut into goes too.
                            seg.reset();
                        }
                        muted_until = Some(Instant::now() + DUB_TAIL);
                        continue;
                    }
                    if let Some(until) = muted_until {
                        if Instant::now() < until {
                            continue;
                        }
                        muted_until = None;
                        // No pre-roll from the dub's last frames.
                        seg.reset();
                    }
                }
                for (x, b) in frame.iter_mut().zip(buf.chunks_exact(4)) {
                    *x = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
                match seg.push(&frame) {
                    Ok(Some(pcm)) => shared.enqueue(pcm),
                    Ok(None) => {}
                    Err(e) => {
                        eprintln!("audio: VAD failed: {e:#}");
                        break;
                    }
                }
            }
            ended.store(true, Ordering::SeqCst);
        });
        if let Some(mut child) = shared.child.lock().unwrap().take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if shared.stopped() {
            break;
        }
        if let Some(pcm) = seg.flush() {
            shared.enqueue(pcm);
        }
        // App closed its stream, device vanished, default output changed,
        // pulse restarted...
        eprintln!("audio: capture stream ended; reconnecting");
        shared.sleep(Duration::from_secs(1));
    }
}

fn asr_loop(shared: &Shared, mut asr: Asr, sink: Box<dyn Fn(Heard) + Send>) {
    loop {
        let utt = {
            let mut q = shared.queue.lock().unwrap();
            while q.is_empty() && !shared.stopped() {
                q = shared.cv.wait(q).unwrap();
            }
            if shared.stopped() {
                return;
            }
            q.pop_front().unwrap()
        };
        let secs = utt.pcm.len() as f32 / SAMPLE_RATE as f32;
        match asr.transcribe(&utt.pcm) {
            // Nothing reaches the caller after stop().
            Ok(_) if shared.stopped() => return,
            Ok(transcript) => {
                let accepted = accept(&transcript, secs);
                let latency_ms = utt.ended.elapsed().as_secs_f32() * 1000.0;
                sink(Heard { transcript, accepted, secs, latency_ms });
            }
            Err(e) => eprintln!("audio: ASR failed: {e:#}"),
        }
    }
}

/// Hallucination / non-speech filter.
fn accept(t: &Transcript, secs: f32) -> bool {
    if t.no_speech_prob > NO_SPEECH_PROB && t.avg_logprob < NO_SPEECH_LOGPROB {
        return false;
    }
    if t.avg_logprob < MIN_AVG_LOGPROB {
        return false;
    }
    // Runaway decode (repetition loop) even past the n-gram ban.
    if t.text.chars().count() as f32 > secs * 20.0 + 10.0 {
        return false;
    }
    // Words only: no stage directions like "(拍手)" / "【音楽】", no
    // punctuation or symbols, no stock outro phrases.
    let mut depth = 0usize;
    let mut core = String::new();
    for c in t.text.chars() {
        match c {
            '(' | '（' | '[' | '［' | '【' => depth += 1,
            ')' | '）' | ']' | '］' | '】' => depth = depth.saturating_sub(1),
            _ if depth == 0 && !is_noise_char(c) => core.push(c),
            _ => {}
        }
    }
    for h in HALLUCINATIONS {
        core = core.replace(h, "");
    }
    !core.is_empty()
}

/// Punctuation, symbols, spaces: what's left of "♪～" once you look for
/// actual words.
fn is_noise_char(c: char) -> bool {
    c.is_whitespace()
        || c.is_ascii_punctuation()
        || matches!(c,
            '\u{3000}'..='\u{303F}' // CJK punctuation: 、。「」『』【】〜
            | '\u{FF01}'..='\u{FF0F}' | '\u{FF1A}'..='\u{FF20}'
            | '\u{FF3B}'..='\u{FF40}' | '\u{FF5B}'..='\u{FF65}'
            | '\u{2000}'..='\u{206F}' // general punctuation: …‥―
            | '\u{2190}'..='\u{2BFF}' // arrows, shapes, ♪
            | '\u{30FB}') // ・
}

/// `translate test-audio [SECONDS] [WAV]`: transcribe a WAV file (any
/// rate/channels; first SECONDS only if given) or SECONDS (default 30) of
/// live capture, printing each utterance with timings to stdout.
pub fn debug_cli(args: &[String]) -> Result<()> {
    if cfg!(windows) {
        bail!("Voice subtitles aren't supported on Windows yet.");
    }
    let mut secs: Option<f32> = None;
    let mut wav: Option<&str> = None;
    for a in args {
        match a.parse::<f32>() {
            Ok(s) if secs.is_none() && s > 0.0 => secs = Some(s),
            _ if wav.is_none() => wav = Some(a),
            _ => bail!("usage: translate test-audio [SECONDS] [WAV]"),
        }
    }
    let cfg = config::load().audio;
    println!(
        "ASR model: {}\nVAD: {}",
        cfg.asr_model_path,
        if cfg.vad_model_path.is_empty() { "energy gate" } else { "silero" }
    );
    match wav {
        Some(path) => test_wav(&cfg, Path::new(path), secs),
        None => test_live(&cfg, secs.unwrap_or(30.0)),
    }
}

fn print_heard(at: Option<f32>, h: &Heard) {
    let t = &h.transcript;
    let at = at.map(|a| format!("@{a:6.2}s ")).unwrap_or_default();
    println!(
        "{at}len {:5.2}s  latency {:4.0} ms (mel {:3.0} enc {:4.0} dec {:4.0}, {:3} tok)  \
         lp {:5.2} ns {:4.2}  {} {}",
        h.secs,
        h.latency_ms,
        t.mel_ms,
        t.encode_ms,
        t.decode_ms,
        t.tokens,
        t.avg_logprob,
        t.no_speech_prob,
        if h.accepted { "|" } else { "x" },
        t.text,
    );
}

fn test_live(cfg: &config::Audio, secs: f32) -> Result<()> {
    let t0 = Instant::now();
    let handle = start_inner(cfg, Box::new(|h: Heard| print_heard(None, &h)))?;
    println!("loaded in {:.0} ms; listening for {secs} s ('|' = shown, 'x' = filtered)", ms(t0));
    std::thread::sleep(Duration::from_secs_f32(secs));
    handle.stop();
    Ok(())
}

fn test_wav(cfg: &config::Audio, path: &Path, secs: Option<f32>) -> Result<()> {
    let mut pcm = read_wav(path)?;
    if let Some(s) = secs {
        pcm.truncate((s * SAMPLE_RATE as f32) as usize);
    }
    let t0 = Instant::now();
    let mut asr = load_asr(cfg)?;
    println!(
        "loaded in {:.0} ms on {}; {:.1} s of audio ('|' = shown, 'x' = filtered)",
        ms(t0),
        if asr.on_gpu() { "GPU" } else { "CPU" },
        pcm.len() as f32 / SAMPLE_RATE as f32
    );
    let mut seg = Segmenter::new(Vad::new(&cfg.vad_model_path)?);
    let t_vad = Instant::now();
    let mut utts = Vec::new();
    for frame in pcm.chunks_exact(FRAME) {
        if let Some(u) = seg.push(frame)? {
            utts.push((seg.last_start(), u));
        }
    }
    if let Some(u) = seg.flush() {
        utts.push((seg.last_start(), u));
    }
    println!("VAD: {} utterances in {:.0} ms", utts.len(), ms(t_vad));
    let (mut total_ms, mut total_audio) = (0.0, 0.0);
    for (start, u) in utts {
        let t = Instant::now();
        let transcript = asr.transcribe(&u)?;
        let secs = u.len() as f32 / SAMPLE_RATE as f32;
        let latency_ms = ms(t);
        total_ms += latency_ms;
        total_audio += secs;
        let accepted = accept(&transcript, secs);
        print_heard(Some(start), &Heard { transcript, accepted, secs, latency_ms });
    }
    println!("ASR total {total_ms:.0} ms for {total_audio:.1} s of speech");
    Ok(())
}

fn ms(t: Instant) -> f32 {
    t.elapsed().as_secs_f32() * 1000.0
}

/// Any PCM WAV → 16 kHz mono f32.
fn read_wav(path: &Path) -> Result<Vec<f32>> {
    use rubato::{FftFixedIn, Resampler};

    let mut r = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = r.spec();
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|s| s as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    let ch = spec.channels.max(1) as usize;
    let mono: Vec<f32> =
        interleaved.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect();
    let rate = spec.sample_rate as usize;
    if rate == SAMPLE_RATE {
        return Ok(mono);
    }
    let chunk = 1024;
    let mut rs = FftFixedIn::<f32>::new(rate, SAMPLE_RATE, chunk, 2, 1)
        .map_err(|e| anyhow!("resampler: {e}"))?;
    let mut out = Vec::with_capacity(mono.len() * SAMPLE_RATE / rate + chunk);
    for c in mono.chunks(chunk) {
        let o = if c.len() == chunk {
            rs.process(&[c], None)
        } else {
            rs.process_partial(Some(&[c]), None)
        }
        .map_err(|e| anyhow!("resample: {e}"))?;
        out.extend_from_slice(&o[0]);
    }
    let o = rs.process_partial::<&[f32]>(None, None).map_err(|e| anyhow!("resample: {e}"))?;
    out.extend_from_slice(&o[0]);
    out.drain(..rs.output_delay().min(out.len()));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard(text: &str) -> Transcript {
        Transcript {
            text: text.into(),
            avg_logprob: -0.2,
            no_speech_prob: 0.0,
            tokens: 0,
            mel_ms: 0.0,
            encode_ms: 0.0,
            decode_ms: 0.0,
        }
    }

    #[test]
    fn filters_hallucinations_and_noise() {
        for t in ["ご視聴ありがとうございました。", "…", "♪～", "（拍手）", "【音楽】", "", "  "] {
            assert!(!accept(&heard(t), 2.0), "{t:?}");
        }
        for t in ["ご視聴ありがとうございました、また明日", "そう", "は、はい!", "ふふっ…"] {
            assert!(accept(&heard(t), 2.0), "{t:?}");
        }
        assert!(!accept(&heard(&"あ".repeat(60)), 2.0));
        let unsure = Transcript { avg_logprob: -1.5, ..heard("そう") };
        assert!(!accept(&unsure, 2.0));
        let silence = Transcript { avg_logprob: -1.1, no_speech_prob: 0.9, ..heard("そう") };
        assert!(!accept(&silence, 2.0));
    }

    #[test]
    fn segments_energy_bursts() {
        let mut seg = Segmenter::new(Vad::new("").unwrap());
        let quiet = vec![0.0005f32; FRAME];
        let tone: Vec<f32> = (0..FRAME).map(|i| 0.3 * (i as f32 * 0.2).sin()).collect();
        let mut out = Vec::new();
        // 1 s quiet, 1 s "speech", 1.5 s quiet, 0.2 s blip, 1.5 s quiet.
        let script = [(31, &quiet), (31, &tone), (47, &quiet), (6, &tone), (47, &quiet)];
        for (n, f) in script {
            for _ in 0..n {
                if let Some(u) = seg.push(f).unwrap() {
                    out.push((seg.last_start(), u.len()));
                }
            }
        }
        // One utterance (the blip is under MIN_SPEECH), with pre-roll and
        // trailing pad around the ~1 s burst.
        assert_eq!(out.len(), 1);
        let (start, len) = out[0];
        assert!((0.6..1.0).contains(&start), "{start}");
        let secs = len as f32 / SAMPLE_RATE as f32;
        assert!((1.2..1.8).contains(&secs), "{secs}");
    }
}
