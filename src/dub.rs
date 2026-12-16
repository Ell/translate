//! Voice dubbing: ElevenLabs text-to-speech (cloud), played via PipeWire.
//!
//! The session gate: dubbing starts Off in every process and the mode is
//! never persisted. While Off nothing is sent anywhere: every function in
//! here that would touch the network goes through `gate()` first (no TTS,
//! previews, voice lists or history calls), and switching Off cancels the
//! line in flight and drops the HTTP client with its pooled connections.
//!
//! Threads: one "translate-dub" worker (a current-thread tokio runtime)
//! takes lines from a small queue, streams raw PCM from the TTS endpoint
//! and feeds a `pw-cat` child (dub/player.rs) as chunks arrive. `say()`,
//! `stop_speaking()` and `set_mode()` only queue/signal and never block.
//! Interrupting bumps an epoch the worker selects on (the HTTP stream is
//! dropped) and kills the player at once.
//!
//! Privacy: never logs or prints the API key, spoken text or voice
//! choices; errors carry status codes only (dub/api.rs). Synthesized audio
//! is cached in memory only (LRU, keyed by a hash). ElevenLabs keeps a
//! history of generated lines unless the account has zero retention, so
//! each generated line is deleted from that history right after it's made
//! (best effort, while dub is on).

mod api;
mod catalog;
mod emotion;
#[cfg(unix)]
mod player;
#[cfg(windows)]
#[path = "dub/player_win32.rs"]
mod player;

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::config;
use api::{ApiError, Kind};
use emotion::Emotion;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DubMode {
    /// Nothing is sent (the state every session starts in).
    Off,
    /// Only explicit reads (`read`, previews).
    Manual,
    /// Every new dialogue line is read.
    Auto,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VoiceInfo {
    pub id: String,
    pub name: String,
    /// "male" | "female" | "neutral" | ""
    pub gender: String,
    /// "young" | "middle_aged" | "old" | ""
    pub age: String,
    pub accent: String,
    pub description: String,
    /// From the built-in catalog (vs. the account's own voices).
    pub builtin: bool,
}

#[derive(Clone, Default)]
pub struct Line {
    pub text: String,
    pub voice_id: String,
    /// neutral | happy | sad | angry | surprised | whisper | shout (from
    /// the decision model); None or anything else = neutral.
    pub emotion: Option<String>,
}

/// Lines waiting behind the one playing; beyond this the oldest is dropped.
const QUEUE_CAP: usize = 3;
/// Synthesized audio kept in memory (24 kHz s16 mono ≈ 11 min).
const CACHE_CAP: usize = 32 << 20;
/// Longer lines are refused (credits; game lines are far shorter).
const MAX_CHARS: usize = 1000;
const PREVIEW_TEXT: &str = "Hi! This is how I sound.";
/// How long `preview()` waits for the first audio (IPC waits 20 s).
const PREVIEW_WAIT: Duration = Duration::from_secs(15);
/// After a key/plan/quota error, lines fail fast for this long.
const ACCOUNT_ERROR_HOLD: Duration = Duration::from_secs(30);
/// Account voice list: retry after a transient failure.
const VOICES_RETRY: Duration = Duration::from_secs(300);
/// History deletes: the item appears shortly after the stream ends.
const HISTORY_DELETE_WAITS: [Duration; 3] =
    [Duration::from_millis(1500), Duration::from_secs(4), Duration::from_secs(10)];

const OFF: u8 = 0;
const MANUAL: u8 = 1;
const AUTO: u8 = 2;
static MODE: AtomicU8 = AtomicU8::new(OFF);
/// Session total from `character-cost` response headers.
static CHARS: AtomicU64 = AtomicU64::new(0);
/// History deletes not yet done (test-dub waits for them).
static PENDING_DELETES: AtomicUsize = AtomicUsize::new(0);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn mode() -> DubMode {
    match MODE.load(Ordering::SeqCst) {
        MANUAL => DubMode::Manual,
        AUTO => DubMode::Auto,
        _ => DubMode::Off,
    }
}

/// Whether dubbing can play on this OS. Where it can't, the mode stays Off
/// (so nothing is ever sent).
pub fn supported() -> bool {
    cfg!(unix)
}

/// The answer to any request to switch dubbing on where it can't play.
pub const UNSUPPORTED: &str = "Dubbing isn't supported on Windows yet.";

/// The one gate: everything that sends data calls this first.
fn gate() -> Result<()> {
    if mode() == DubMode::Off {
        bail!("dub is off");
    }
    Ok(())
}

/// Never blocks. Off stops playback, drops queued lines and closes the
/// HTTP client; switching on fetches the account's voice list in the
/// background (once per key; that also opens the connection early).
pub fn set_mode(m: DubMode) {
    if m != DubMode::Off && !supported() {
        return;
    }
    let v = match m {
        DubMode::Off => OFF,
        DubMode::Manual => MANUAL,
        DubMode::Auto => AUTO,
    };
    let old = MODE.swap(v, Ordering::SeqCst);
    if m == DubMode::Off {
        stop_speaking();
        if let Some(eng) = ENGINE.get() {
            drop(lock(&eng.client).take());
        }
    } else if old == OFF {
        fetch_account_voices();
    }
}

struct Settings {
    model_id: String,
    volume: f32,
    speed: f32,
}

static SETTINGS: LazyLock<Mutex<Settings>> = LazyLock::new(|| {
    let d = config::Dub::default();
    Mutex::new(Settings { model_id: d.model_id, volume: d.volume, speed: d.speed })
});

/// Playback sink override (dev tool only); None = the default sink.
static TARGET: Mutex<Option<String>> = Mutex::new(None);

pub fn configure(cfg: &config::Dub) {
    let mut s = lock(&SETTINGS);
    let model = cfg.model_id.trim();
    s.model_id = if model.is_empty() { config::Dub::default().model_id } else { model.to_string() };
    s.volume = if cfg.volume.is_finite() { cfg.volume.clamp(0.0, 1.5) } else { 1.0 };
    s.speed = if cfg.speed.is_finite() { cfg.speed.clamp(0.7, 1.2) } else { 1.0 };
}

// ---- voices -------------------------------------------------------------

pub fn builtin_voices() -> Vec<VoiceInfo> {
    catalog::builtin()
}

#[derive(PartialEq)]
enum Fetch {
    Idle,
    Running,
    Done,
    /// The key can't list voices (no voices_read): built-in list only.
    Denied,
    RetryAt(Instant),
}

/// Per-key account state; reset when the key changes (only a hash of it
/// is kept here).
struct Account {
    key_hash: u64,
    voices: Vec<VoiceInfo>,
    fetch: Fetch,
    /// Voices this account can't use (missing / retired / plan).
    unusable: HashSet<String>,
    history_denied: bool,
    error: Option<(String, Instant)>,
}

static ACCOUNT: LazyLock<Mutex<Account>> = LazyLock::new(|| {
    Mutex::new(Account {
        key_hash: 0,
        voices: Vec::new(),
        fetch: Fetch::Idle,
        unusable: HashSet::new(),
        history_denied: false,
        error: None,
    })
});

fn account(key: &str) -> MutexGuard<'static, Account> {
    let h = xxhash_rust::xxh3::xxh3_64(key.as_bytes());
    let mut a = lock(&ACCOUNT);
    if a.key_hash != h {
        a.key_hash = h;
        a.voices.clear();
        a.fetch = Fetch::Idle;
        a.unusable.clear();
        a.history_denied = false;
        a.error = None;
    }
    a
}

/// Built-in voices plus the account's own (if a fetch succeeded earlier),
/// minus voices this account turned out not to have. Never blocks; while
/// dub is on it may start a background fetch for next time.
pub fn voices() -> Vec<VoiceInfo> {
    fetch_account_voices();
    let mut v = builtin_voices();
    let a = lock(&ACCOUNT);
    if v.iter().any(|x| !a.unusable.contains(&x.id)) {
        v.retain(|x| !a.unusable.contains(&x.id));
    }
    for extra in &a.voices {
        if !v.iter().any(|x| x.id == extra.id) {
            v.push(extra.clone());
        }
    }
    v
}

/// GET the account's voices in the background, once per key (gated).
fn fetch_account_voices() {
    if gate().is_err() {
        return;
    }
    let secrets = config::load_secrets();
    let key = secrets.elevenlabs_api_key.trim().to_string();
    if key.is_empty() {
        return;
    }
    let base = secrets.api_base().to_string();
    let hash = {
        let mut a = account(&key);
        match a.fetch {
            Fetch::Idle => {}
            Fetch::RetryAt(t) if Instant::now() >= t => {}
            _ => return,
        }
        a.fetch = Fetch::Running;
        a.key_hash
    };
    let Ok(eng) = engine() else {
        lock(&ACCOUNT).fetch = Fetch::Idle;
        return;
    };
    eng.rt.spawn(async move {
        let res = match eng.client() {
            Ok(c) => api::account_voices(&c, &base, &key).await,
            Err(_) => Err(api::other("dub is off")),
        };
        let mut a = lock(&ACCOUNT);
        if a.key_hash != hash {
            return;
        }
        match res {
            Ok(v) => {
                eprintln!("dub: {} account voices", v.len());
                a.voices = v;
                a.fetch = Fetch::Done;
            }
            Err(e) if e.kind == Kind::Account => {
                eprintln!("dub: account voices unavailable ({e}); using the built-in list");
                a.fetch = Fetch::Denied;
            }
            Err(e) => {
                eprintln!("dub: account voices: {e}");
                a.fetch = Fetch::RetryAt(Instant::now() + VOICES_RETRY);
            }
        }
    });
}

// ---- engine --------------------------------------------------------------

struct Job {
    text: String,
    voice_id: String,
    emotion: Emotion,
    epoch: u64,
    events: Option<mpsc::Sender<Event>>,
}

/// Progress of one line, for callers that wait (preview, test-dub).
enum Event {
    FirstAudio { after: Duration, cached: bool },
    Done { total: Duration, audio: Duration, credits: Option<u64> },
    Failed(String),
}

struct Engine {
    jobs: Mutex<VecDeque<Job>>,
    wake: tokio::sync::Notify,
    /// Bumped to cancel the line being fetched/played.
    epoch: tokio::sync::watch::Sender<u64>,
    player: Mutex<Option<player::Player>>,
    busy: AtomicBool,
    client: Mutex<Option<reqwest::Client>>,
    rt: tokio::runtime::Handle,
}

static ENGINE: OnceLock<Engine> = OnceLock::new();

impl Engine {
    /// The shared HTTP client (pooled connections), only while dub is on.
    fn client(&self) -> Result<reqwest::Client> {
        gate()?;
        let mut c = lock(&self.client);
        if c.is_none() {
            *c = Some(api::client()?);
        }
        Ok(c.clone().expect("client"))
    }

    fn cancel_current(&self) {
        self.epoch.send_modify(|e| *e += 1);
        if let Some(p) = lock(&self.player).as_mut() {
            p.kill();
        }
    }
}

/// Starts the worker thread on first use (no network by itself).
fn engine() -> Result<&'static Engine> {
    if let Some(e) = ENGINE.get() {
        return Ok(e);
    }
    static START: Mutex<()> = Mutex::new(());
    let _g = lock(&START);
    if let Some(e) = ENGINE.get() {
        return Ok(e);
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("dub runtime")?;
    let eng = Engine {
        jobs: Mutex::new(VecDeque::new()),
        wake: tokio::sync::Notify::new(),
        epoch: tokio::sync::watch::Sender::new(0),
        player: Mutex::new(None),
        busy: AtomicBool::new(false),
        client: Mutex::new(None),
        rt: rt.handle().clone(),
    };
    let _ = ENGINE.set(eng);
    let eng = ENGINE.get().expect("engine");
    // Lives for the whole process (players' PDEATHSIG is tied to it).
    std::thread::Builder::new()
        .name("translate-dub".into())
        .spawn(move || rt.block_on(worker(eng)))
        .context("dub thread")?;
    Ok(eng)
}

/// Queues a line for speaking; returns right away (synthesis and playback
/// happen on the dub thread). `interrupt` cuts off the current line and
/// drops queued ones; otherwise it waits its turn (at most `QUEUE_CAP`
/// waiting, oldest dropped). Fails at once when dub is off, there's no API
/// key, or the account just failed (bad key, no credits).
pub fn say(line: Line, interrupt: bool) -> Result<()> {
    enqueue(line, interrupt, None)
}

fn enqueue(line: Line, interrupt: bool, events: Option<mpsc::Sender<Event>>) -> Result<()> {
    gate()?;
    let text = line.text.trim();
    if text.is_empty() {
        bail!("nothing to say");
    }
    if text.chars().count() > MAX_CHARS {
        bail!("line too long to dub (> {MAX_CHARS} characters)");
    }
    let voice = line.voice_id.trim();
    let voice = if voice.is_empty() { catalog::DEFAULT_NARRATOR } else { voice };
    if voice.len() > 64 || !voice.bytes().all(|b| b.is_ascii_alphanumeric()) {
        bail!("invalid voice id");
    }
    let key = config::load_secrets().elevenlabs_api_key;
    if key.trim().is_empty() {
        bail!("no ElevenLabs API key (add it in Settings → Dub)");
    }
    if let Some((msg, at)) = account(key.trim()).error.clone() {
        if at.elapsed() < ACCOUNT_ERROR_HOLD {
            bail!("{msg}");
        }
    }
    let eng = engine()?;
    {
        let mut q = lock(&eng.jobs);
        if interrupt {
            q.clear();
            eng.cancel_current();
        }
        q.push_back(Job {
            text: text.to_string(),
            voice_id: voice.to_string(),
            emotion: Emotion::parse(line.emotion.as_deref()),
            epoch: *eng.epoch.borrow(),
            events,
        });
        while q.len() > QUEUE_CAP {
            q.pop_front();
        }
    }
    eng.wake.notify_one();
    Ok(())
}

/// Silences the current line and drops queued ones. Never blocks.
pub fn stop_speaking() {
    if let Some(eng) = ENGINE.get() {
        lock(&eng.jobs).clear();
        eng.cancel_current();
    }
}

/// A line is being fetched or played, or waiting in the queue.
pub fn is_speaking() -> bool {
    ENGINE.get().is_some_and(|e| e.busy.load(Ordering::SeqCst) || !lock(&e.jobs).is_empty())
}

pub fn chars_sent() -> u64 {
    CHARS.load(Ordering::Relaxed)
}

/// Speaks a short fixed sample in `voice_id` (cuts off anything playing).
/// Waits until the audio starts or the request fails.
pub fn preview(voice_id: &str) -> Result<()> {
    gate()?;
    let (tx, rx) = mpsc::channel();
    enqueue(Line { text: PREVIEW_TEXT.into(), voice_id: voice_id.into(), emotion: None }, true, Some(tx))?;
    let deadline = Instant::now() + PREVIEW_WAIT;
    loop {
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(Event::FirstAudio { .. }) | Ok(Event::Done { .. }) => return Ok(()),
            Ok(Event::Failed(e)) => bail!("{e}"),
            // Superseded by another line, or switched off.
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            Err(mpsc::RecvTimeoutError::Timeout) => bail!("ElevenLabs is slow to answer; try again"),
        }
    }
}

enum Stop {
    Cancelled,
    Failed(ApiError),
}

impl From<ApiError> for Stop {
    fn from(e: ApiError) -> Self {
        Stop::Failed(e)
    }
}

async fn worker(eng: &'static Engine) {
    let mut epoch = eng.epoch.subscribe();
    loop {
        let job = {
            let mut q = lock(&eng.jobs);
            let j = q.pop_front();
            eng.busy.store(j.is_some(), Ordering::SeqCst);
            j
        };
        let Some(job) = job else {
            eng.wake.notified().await;
            continue;
        };
        let current = *epoch.borrow_and_update();
        if job.epoch != current || gate().is_err() {
            continue;
        }
        let res = speak(eng, &job, &mut epoch).await;
        // Reap the player here (outside the lock), not on a caller's thread.
        let done = lock(&eng.player).take();
        drop(done);
        let send = |ev| {
            if let Some(tx) = &job.events {
                let _ = tx.send(ev);
            }
        };
        match res {
            Ok(done) => send(done),
            Err(Stop::Cancelled) => {}
            Err(Stop::Failed(e)) => {
                eprintln!("dub: {e}");
                send(Event::Failed(e.msg));
            }
        }
    }
}

/// Snapshot of what a line is synthesized with.
struct Voice {
    id: String,
    model_id: String,
    speed: f32,
    volume: f32,
    emotion: Emotion,
}

async fn speak(
    eng: &'static Engine,
    job: &Job,
    epoch: &mut tokio::sync::watch::Receiver<u64>,
) -> Result<Event, Stop> {
    let (model_id, speed, volume) = {
        let s = lock(&SETTINGS);
        (s.model_id.clone(), s.speed, s.volume)
    };
    let usable = |id: &str| !lock(&ACCOUNT).unusable.contains(id);
    let mut v = Voice { id: job.voice_id.clone(), model_id, speed, volume, emotion: job.emotion };
    if !usable(&v.id) {
        if let Some(c) = catalog::counterpart(&v.id).filter(|c| usable(c)) {
            v.id = c.to_string();
        }
    }
    let mut retried = false;
    loop {
        let key = cache_key(&v, &job.text);
        if let Some(pcm) = cache_get(key) {
            return play_cached(eng, job, epoch, &v, &pcm).await;
        }
        match synthesize(eng, job, epoch, &v, key).await {
            Err(Stop::Failed(e)) if e.kind == Kind::Voice && !retried => {
                lock(&ACCOUNT).unusable.insert(v.id.clone());
                match catalog::counterpart(&v.id).filter(|c| usable(c)) {
                    Some(c) => {
                        eprintln!("dub: voice unavailable to this account; using its replacement");
                        v.id = c.to_string();
                        retried = true;
                    }
                    None => return Err(Stop::Failed(e)),
                }
            }
            r => return r,
        }
    }
}

fn spawn_player(eng: &Engine, volume: f32) -> Result<(), Stop> {
    // TRANSLATE_DUB_SINK (testing): play into a named sink, e.g. a null sink.
    let target = lock(&TARGET)
        .clone()
        .or_else(|| std::env::var("TRANSLATE_DUB_SINK").ok().filter(|s| !s.trim().is_empty()));
    let p = player::Player::spawn(volume, target.as_deref()).map_err(|e| api::other(format!("{e:#}")))?;
    // Reap a previous one (a voice retry) outside the lock.
    let old = lock(&eng.player).replace(p);
    drop(old);
    Ok(())
}

/// Streams one line from the API into the player (and the cache).
async fn synthesize(
    eng: &'static Engine,
    job: &Job,
    epoch: &mut tokio::sync::watch::Receiver<u64>,
    v: &Voice,
    cache_key: u128,
) -> Result<Event, Stop> {
    gate().map_err(|e| api::other(e.to_string()))?;
    let secrets = config::load_secrets();
    let key = secrets.elevenlabs_api_key.trim().to_string();
    let base = secrets.api_base().to_string();
    let client = eng.client().map_err(|e| api::other(format!("{e:#}")))?;
    let t0 = Instant::now();
    let d = emotion::delivery(&v.model_id, v.emotion, v.speed, &job.text);
    // Started alongside the request so it's ready by the first chunk.
    spawn_player(eng, v.volume * d.gain)?;
    let req = api::tts_stream(&client, &base, &key, &v.id, &v.model_id, d.voice_settings, &d.text);
    let mut resp = tokio::select! {
        r = req => match r {
            Ok(r) => r,
            Err(e) => {
                if e.kind == Kind::Account {
                    account(&key).error = Some((e.msg.clone(), Instant::now()));
                }
                return Err(e.into());
            }
        },
        _ = epoch.changed() => return Err(Stop::Cancelled),
    };
    let credits = api::header_u64(resp.headers(), "character-cost");
    CHARS.fetch_add(credits.unwrap_or(job.text.chars().count() as u64), Ordering::Relaxed);
    if let Some(id) = api::history_item_id(resp.headers()) {
        delete_from_history(eng, base, key, id);
    }
    let mut pcm: Vec<u8> = Vec::new();
    loop {
        let chunk = tokio::select! {
            c = tokio::time::timeout(api::CHUNK_TIMEOUT, resp.chunk()) => c,
            _ = epoch.changed() => return Err(Stop::Cancelled),
        };
        let bytes = match chunk {
            Err(_) => return Err(api::other("ElevenLabs stream stalled").into()),
            Ok(Err(e)) => return Err(api::net_error(&e).into()),
            Ok(Ok(None)) => break,
            Ok(Ok(Some(b))) => b,
        };
        if pcm.is_empty() && !bytes.is_empty() {
            if let Some(tx) = &job.events {
                let _ = tx.send(Event::FirstAudio { after: t0.elapsed(), cached: false });
            }
        }
        pcm.extend_from_slice(&bytes);
        if let Some(p) = lock(&eng.player).as_mut() {
            p.write(&bytes);
        }
    }
    if pcm.is_empty() {
        return Err(api::other("ElevenLabs sent no audio").into());
    }
    let audio = audio_len(pcm.len());
    cache_put(cache_key, pcm);
    finish_playing(eng, epoch).await?;
    Ok(Event::Done { total: t0.elapsed(), audio, credits })
}

async fn play_cached(
    eng: &'static Engine,
    job: &Job,
    epoch: &mut tokio::sync::watch::Receiver<u64>,
    v: &Voice,
    pcm: &[u8],
) -> Result<Event, Stop> {
    let t0 = Instant::now();
    let gain = emotion::delivery(&v.model_id, v.emotion, v.speed, "").gain;
    spawn_player(eng, v.volume * gain)?;
    if let Some(p) = lock(&eng.player).as_mut() {
        p.write(pcm);
    }
    if let Some(tx) = &job.events {
        let _ = tx.send(Event::FirstAudio { after: t0.elapsed(), cached: true });
    }
    finish_playing(eng, epoch).await?;
    Ok(Event::Done { total: t0.elapsed(), audio: audio_len(pcm.len()), credits: Some(0) })
}

/// Closes the player's input and waits until it has played everything.
async fn finish_playing(eng: &Engine, epoch: &mut tokio::sync::watch::Receiver<u64>) -> Result<(), Stop> {
    if let Some(p) = lock(&eng.player).as_mut() {
        p.finish();
    }
    loop {
        if lock(&eng.player).as_mut().is_none_or(|p| p.done()) {
            return Ok(());
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(20)) => {}
            _ = epoch.changed() => return Err(Stop::Cancelled),
        }
    }
}

fn audio_len(bytes: usize) -> Duration {
    Duration::from_secs_f64(bytes as f64 / (2.0 * player::SAMPLE_RATE as f64))
}

/// Deletes a generated line from the account's speech history, a moment
/// after it exists. Gated like everything else; gives up for this key if
/// it lacks the permission.
fn delete_from_history(eng: &'static Engine, base: String, key: String, id: String) {
    if account(&key).history_denied {
        return;
    }
    PENDING_DELETES.fetch_add(1, Ordering::SeqCst);
    eng.rt.spawn(async move {
        for wait in HISTORY_DELETE_WAITS {
            tokio::time::sleep(wait).await;
            let Ok(client) = eng.client() else { break };
            match api::delete_history(&client, &base, &key, &id).await {
                api::Deleted::Done => break,
                api::Deleted::Denied => {
                    eprintln!("dub: can't remove generated lines from the ElevenLabs history (key lacks permission)");
                    account(&key).history_denied = true;
                    break;
                }
                api::Deleted::NotFound | api::Deleted::Failed => {}
            }
        }
        PENDING_DELETES.fetch_sub(1, Ordering::SeqCst);
    });
}

// ---- cache ---------------------------------------------------------------

/// LRU of finished lines: (hash of voice/model/speed/emotion/text, raw PCM).
struct Cache {
    entries: Vec<(u128, Arc<Vec<u8>>)>,
    bytes: usize,
}

static CACHE: Mutex<Cache> = Mutex::new(Cache { entries: Vec::new(), bytes: 0 });

fn cache_key(v: &Voice, text: &str) -> u128 {
    let mut buf = Vec::with_capacity(v.id.len() + v.model_id.len() + text.len() + 8);
    let speed = v.speed.to_bits().to_le_bytes();
    for part in [v.id.as_bytes(), v.model_id.as_bytes(), &speed, v.emotion.name().as_bytes(), text.as_bytes()] {
        buf.extend_from_slice(part);
        buf.push(0);
    }
    xxhash_rust::xxh3::xxh3_128(&buf)
}

fn cache_get(key: u128) -> Option<Arc<Vec<u8>>> {
    let mut c = lock(&CACHE);
    let i = c.entries.iter().position(|(k, _)| *k == key)?;
    let e = c.entries.remove(i);
    let pcm = e.1.clone();
    c.entries.push(e);
    Some(pcm)
}

fn cache_put(key: u128, pcm: Vec<u8>) {
    if pcm.len() > CACHE_CAP / 4 {
        return;
    }
    let mut c = lock(&CACHE);
    if let Some(i) = c.entries.iter().position(|(k, _)| *k == key) {
        let (_, old) = c.entries.remove(i);
        c.bytes -= old.len();
    }
    c.bytes += pcm.len();
    c.entries.push((key, Arc::new(pcm)));
    while c.bytes > CACHE_CAP && !c.entries.is_empty() {
        let (_, old) = c.entries.remove(0);
        c.bytes -= old.len();
    }
}

pub fn clear_cache() {
    let mut c = lock(&CACHE);
    c.entries.clear();
    c.bytes = 0;
}

// ---- dev tool --------------------------------------------------------------

/// `translate test-dub --send [--voice ID] [--model ID] [--emotion E]
/// [--sink NAME] [--repeat] TEXT…`: speaks TEXT once (plus once more from the cache with
/// --repeat) and prints timings. Sends TEXT to ElevenLabs, so it refuses
/// without --send. The text itself isn't printed.
pub fn debug_cli(args: &[String]) -> Result<()> {
    const USAGE: &str =
        "usage: translate test-dub --send [--voice ID] [--model ID] [--emotion E] [--sink NAME] [--repeat] TEXT…";
    let mut send = false;
    let mut repeat = false;
    let mut voice = String::new();
    let mut model = None;
    let mut emotion_arg = None;
    let mut sink = None;
    let mut words = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--send" => send = true,
            "--repeat" => repeat = true,
            "--voice" => voice = it.next().context(USAGE)?.clone(),
            "--model" => model = Some(it.next().context(USAGE)?.clone()),
            "--emotion" => emotion_arg = Some(it.next().context(USAGE)?.clone()),
            "--sink" => sink = Some(it.next().context(USAGE)?.clone()),
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => words.push(a.clone()),
        }
    }
    if !supported() {
        bail!(UNSUPPORTED);
    }
    if !send {
        bail!("test-dub sends the text to ElevenLabs (cloud TTS, uses credits); add --send to confirm\n{USAGE}");
    }
    let text = words.join(" ");
    if text.trim().is_empty() {
        bail!("{USAGE}");
    }
    let mut cfg = config::load().dub;
    if let Some(m) = model {
        cfg.model_id = m;
    }
    configure(&cfg);
    *lock(&TARGET) = sink;
    // Explicit consent for this process only.
    set_mode(DubMode::Manual);
    let model_id = lock(&SETTINGS).model_id.clone();
    let emo = Emotion::parse(emotion_arg.as_deref());
    let how = if emo == Emotion::Neutral {
        "as is"
    } else if emotion::takes_tags(&model_id) {
        "audio tag"
    } else {
        "voice settings"
    };
    println!("model {model_id}, {} characters, {} ({how})", text.chars().count(), emo.name());
    for round in 0..if repeat { 2 } else { 1 } {
        let (tx, rx) = mpsc::channel();
        let t0 = Instant::now();
        enqueue(Line { text: text.clone(), voice_id: voice.clone(), emotion: emotion_arg.clone() }, true, Some(tx))?;
        loop {
            match rx.recv_timeout(Duration::from_secs(60)) {
                Ok(Event::FirstAudio { after, cached }) => println!(
                    "{}first audio after {} ms (request → first PCM chunk; {} ms since say)",
                    if cached { "[cache] " } else { "" },
                    after.as_millis(),
                    t0.elapsed().as_millis()
                ),
                Ok(Event::Done { total, audio, credits }) => {
                    println!(
                        "done: {} ms total incl. playback, {:.2} s of audio, cost {} (session {})",
                        total.as_millis(),
                        audio.as_secs_f64(),
                        credits.map_or("unknown".into(), |c| c.to_string()),
                        chars_sent()
                    );
                    break;
                }
                Ok(Event::Failed(e)) => bail!("{e}"),
                Err(_) => bail!("no result (cancelled or timed out)"),
            }
        }
        if round == 0 && repeat {
            std::thread::sleep(Duration::from_millis(300));
        }
    }
    // Let pending history deletes finish before the process exits.
    let t = Instant::now();
    while PENDING_DELETES.load(Ordering::SeqCst) > 0 && t.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(100));
    }
    set_mode(DubMode::Off);
    Ok(())
}
