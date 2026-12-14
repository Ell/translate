// Unix-socket IPC. Daemon listens, CLI sends one newline-terminated line.
// Query verbs (status, copy-*, dub, read, dub-*) get one line back on the same connection:
// `ok[ PAYLOAD]` or `err MESSAGE`; every other verb is fire-and-forget.
// Single instance: the daemon holds an exclusive flock on
// $XDG_RUNTIME_DIR/translate.lock for its whole life and only touches the
// socket file while holding it.

use futures::{SinkExt, StreamExt};
use futures::channel::mpsc::{UnboundedReceiver, UnboundedSender};
use nix::errno::Errno;
use nix::fcntl::{Flock, FlockArg};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use crate::dub::DubMode;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpcCommand {
    Toggle,
    Show,
    Hide,
    Frame,
    Clear,
    Capture,
    Reload,
    Profile(String),
    SaveRegion,
    EnsureTray,
    /// Clear the translator's session memory (names, context, cache).
    Forget,
    /// Global compositor rect. Switches to Active and triggers a capture.
    SetRegion(i32, i32, u32, u32),
    /// Detect the focused window's dialogue box and set-region to it.
    Auto,
    /// Hide the translations (source text visible) while the pipeline
    /// keeps running. None = toggle.
    Peek(Option<bool>),
    /// Let the pointer select (and copy) the shown text; the boxes take
    /// clicks while it is on. None = toggle.
    SelectText(Option<bool>),
    /// Translate what is read, or (false) only show it as read. None =
    /// toggle. Until the config is next loaded.
    Translation(Option<bool>),
    /// Query: copy the shown source / translated text to the clipboard.
    CopySource,
    CopyTranslation,
    /// Query: one JSON line (no OCR text or translations).
    Status,
    /// Set the session's dub mode; None = query: print it.
    Dub(Option<DubMode>),
    /// Query: read the shown dialogue aloud once (dub must be on).
    Read,
    /// Query: the voice list as one JSON array (no network while off).
    DubVoices,
    /// Query: speak a fixed sample in this voice (dub must be on).
    DubPreview(String),
    Quit,
}

impl IpcCommand {
    pub fn parse(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let verb = parts.next()?;
        let arg = parts.next().map(str::trim);
        Some(match (verb, arg) {
            ("toggle", None) => Self::Toggle,
            ("show", None) => Self::Show,
            ("hide", None) => Self::Hide,
            ("frame", None) => Self::Frame,
            ("clear", None) => Self::Clear,
            ("capture", None) => Self::Capture,
            ("reload", None) => Self::Reload,
            ("save-region", None) => Self::SaveRegion,
            ("ensure-tray", None) => Self::EnsureTray,
            ("forget", None) => Self::Forget,
            ("quit", None) => Self::Quit,
            ("auto", None) => Self::Auto,
            ("peek", None | Some("toggle")) => Self::Peek(None),
            ("peek", Some("on")) => Self::Peek(Some(true)),
            ("peek", Some("off")) => Self::Peek(Some(false)),
            ("select-text", None | Some("toggle")) => Self::SelectText(None),
            ("select-text", Some("on")) => Self::SelectText(Some(true)),
            ("select-text", Some("off")) => Self::SelectText(Some(false)),
            ("translation", None | Some("toggle")) => Self::Translation(None),
            ("translation", Some("on")) => Self::Translation(Some(true)),
            ("translation", Some("off")) => Self::Translation(Some(false)),
            ("copy-jp", None) => Self::CopySource,
            ("copy-en", None) => Self::CopyTranslation,
            ("status", None | Some("--json")) => Self::Status,
            ("dub", None) => Self::Dub(None),
            ("dub", Some("off")) => Self::Dub(Some(DubMode::Off)),
            ("dub", Some("manual")) => Self::Dub(Some(DubMode::Manual)),
            ("dub", Some("auto")) => Self::Dub(Some(DubMode::Auto)),
            ("read", None) => Self::Read,
            ("dub-voices", None) => Self::DubVoices,
            ("dub-preview", Some(id)) if is_voice_id(id) => Self::DubPreview(id.to_string()),
            ("profile", Some(name)) if !name.is_empty() => Self::Profile(name.to_string()),
            ("set-region", Some(rest)) => parse_set_region(rest)?,
            _ => return None,
        })
    }

    pub fn as_cli(&self) -> String {
        match self {
            Self::Toggle => "toggle".into(),
            Self::Show => "show".into(),
            Self::Hide => "hide".into(),
            Self::Frame => "frame".into(),
            Self::Clear => "clear".into(),
            Self::Capture => "capture".into(),
            Self::Reload => "reload".into(),
            Self::SaveRegion => "save-region".into(),
            Self::EnsureTray => "ensure-tray".into(),
            Self::Forget => "forget".into(),
            Self::Quit => "quit".into(),
            Self::Auto => "auto".into(),
            Self::Peek(None) => "peek".into(),
            Self::Peek(Some(true)) => "peek on".into(),
            Self::Peek(Some(false)) => "peek off".into(),
            Self::SelectText(None) => "select-text".into(),
            Self::SelectText(Some(true)) => "select-text on".into(),
            Self::SelectText(Some(false)) => "select-text off".into(),
            Self::Translation(None) => "translation".into(),
            Self::Translation(Some(true)) => "translation on".into(),
            Self::Translation(Some(false)) => "translation off".into(),
            Self::CopySource => "copy-jp".into(),
            Self::CopyTranslation => "copy-en".into(),
            Self::Status => "status".into(),
            Self::Dub(None) => "dub".into(),
            Self::Dub(Some(m)) => format!("dub {}", dub_mode_name(*m)),
            Self::Read => "read".into(),
            Self::DubVoices => "dub-voices".into(),
            Self::DubPreview(id) => format!("dub-preview {id}"),
            Self::Profile(name) => format!("profile {name}"),
            Self::SetRegion(x, y, w, h) => format!("set-region {x},{y} {w}x{h}"),
        }
    }

    /// Verbs answered with one line on the same connection.
    pub fn is_query(&self) -> bool {
        matches!(
            self,
            Self::Status
                | Self::CopySource
                | Self::CopyTranslation
                | Self::Dub(None)
                | Self::Read
                | Self::DubVoices
                | Self::DubPreview(_)
        )
    }

    /// How long the CLI waits for a query's answer.
    fn answer_timeout(&self) -> Duration {
        match self {
            // wl-copy reads the text before it forks.
            Self::CopySource | Self::CopyTranslation => Duration::from_secs(5),
            // Answered once the speech request went through (voice casting
            // may first ask the LLM, then the TTS request is sent).
            Self::Read | Self::DubPreview(_) => Duration::from_secs(20),
            _ => Duration::from_secs(2),
        }
    }

    /// Verbs that only make sense with an overlay up; the CLI starts the
    /// daemon for these. Everything else reports "not running" instead.
    fn autostarts(&self) -> bool {
        matches!(
            self,
            Self::Show
                | Self::Toggle
                | Self::Frame
                | Self::Capture
                | Self::SetRegion(..)
                | Self::Auto
                | Self::Profile(_)
                | Self::EnsureTray
                | Self::Dub(Some(DubMode::Manual | DubMode::Auto))
        )
    }
}

/// "off" / "manual" / "auto": the CLI word, status JSON value and log word.
pub fn dub_mode_name(m: DubMode) -> &'static str {
    match m {
        DubMode::Off => "off",
        DubMode::Manual => "manual",
        DubMode::Auto => "auto",
    }
}

/// ElevenLabs voice ids are short alphanumeric tokens.
fn is_voice_id(s: &str) -> bool {
    (1..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// One command from a client; `reply` is set for query verbs.
#[derive(Debug, Clone)]
pub struct Request {
    pub cmd: IpcCommand,
    pub reply: Option<Reply>,
}

/// The client connection of a query, answered once (later answers are
/// dropped). Dropped unanswered, the client sees EOF and reports an error.
#[derive(Clone)]
pub struct Reply(Arc<Mutex<Option<UnixStream>>>);

impl std::fmt::Debug for Reply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Reply")
    }
}

impl Reply {
    fn new(conn: UnixStream) -> Self {
        // A client that stopped reading can't stall the caller for long.
        let _ = conn.set_write_timeout(Some(Duration::from_secs(1)));
        Self(Arc::new(Mutex::new(Some(conn))))
    }

    /// `payload` must be a single line (it is flattened otherwise).
    pub fn ok(&self, payload: &str) {
        self.send(if payload.is_empty() { "ok".into() } else { format!("ok {payload}") });
    }

    pub fn err(&self, msg: &str) {
        self.send(format!("err {msg}"));
    }

    fn send(&self, line: String) {
        let conn = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(mut conn) = conn {
            let _ = writeln!(conn, "{}", line.replace(['\n', '\r'], " "));
        }
    }
}

/// Accepts slurp's wire format: `X,Y WxH`.
fn parse_set_region(s: &str) -> Option<IpcCommand> {
    let mut parts = s.split_whitespace();
    let xy = parts.next()?;
    let wh = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let (xs, ys) = xy.split_once(',')?;
    let (ws, hs) = wh.split_once('x')?;
    let x: i32 = xs.trim().parse().ok()?;
    let y: i32 = ys.trim().parse().ok()?;
    let w: u32 = ws.trim().parse().ok()?;
    let h: u32 = hs.trim().parse().ok()?;
    if w == 0 || h == 0 {
        return None;
    }
    Some(IpcCommand::SetRegion(x, y, w, h))
}

pub fn runtime_dir() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

pub fn socket_path() -> PathBuf {
    runtime_dir().join("translate.sock")
}

fn lock_path() -> PathBuf {
    runtime_dir().join("translate.lock")
}

fn open_lock_file() -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(lock_path())
}

/// True while a daemon holds the instance lock (running or still starting).
fn daemon_lock_held() -> bool {
    let Ok(f) = open_lock_file() else {
        return false;
    };
    // Probe with a SHARED lock, released again on drop: concurrent probes
    // (e.g. one waybar module per monitor polling `status --json` at the
    // same moment) never see each other as a daemon; only the daemon's
    // exclusive lock makes this fail.
    matches!(
        Flock::lock(f, FlockArg::LockSharedNonblock),
        Err((_, Errno::EWOULDBLOCK))
    )
}

/// After `quit`: wait until the daemon has released the instance lock.
pub fn wait_daemon_exit(timeout: Duration) -> bool {
    let start = Instant::now();
    while daemon_lock_held() {
        if start.elapsed() > timeout {
            return false;
        }
        thread::sleep(Duration::from_millis(50));
    }
    true
}

/// Outcome of a CLI send.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sent {
    Delivered,
    /// No daemon, and the verb doesn't start one.
    NotRunning,
}

/// Send a query verb (`IpcCommand::is_query`) and wait for its answer:
/// Ok(payload, possibly empty) or Err(message). None = no daemon (queries
/// never start one: there is nothing to report or copy yet).
pub fn send_query(cmd: &str) -> Result<Option<Result<String, String>>, Box<dyn std::error::Error>> {
    let parsed = IpcCommand::parse(cmd)
        .filter(IpcCommand::is_query)
        .ok_or_else(|| format!("not a query: {cmd}"))?;
    Ok(query(&socket_path(), cmd, parsed.answer_timeout()))
}

pub fn send_cli(cmd: &str) -> Result<Sent, Box<dyn std::error::Error>> {
    let Some(parsed) = IpcCommand::parse(cmd) else {
        return Err(format!("unknown command: {cmd} (run `translate help` for usage)").into());
    };
    let path = socket_path();
    if parsed.is_query() {
        // The answer is dropped here; `send_query` returns it.
        return Ok(match query(&path, cmd, parsed.answer_timeout()) {
            Some(_) => Sent::Delivered,
            None => Sent::NotRunning,
        });
    }
    if try_send(&path, cmd).is_ok() {
        return Ok(Sent::Delivered);
    }
    // Lock held but socket not accepting yet = a daemon is starting up.
    if !daemon_lock_held() {
        if !parsed.autostarts() {
            return Ok(Sent::NotRunning);
        }
        // Lets the daemon open its overlay on the region's monitor right
        // away instead of moving it there after start.
        let hint = match parsed {
            IpcCommand::SetRegion(x, y, w, h) => Some((x, y, w, h)),
            _ => None,
        };
        spawn_daemon(hint)?;
    }
    // Wait for the socket to accept before sending.
    let start = Instant::now();
    loop {
        if try_send(&path, cmd).is_ok() {
            return Ok(Sent::Delivered);
        }
        if start.elapsed() > Duration::from_secs(5) {
            return Err(format!(
                "daemon did not come up within 5s (see {})",
                log_path().display()
            )
            .into());
        }
        thread::sleep(Duration::from_millis(50));
    }
}

fn try_send(path: &Path, cmd: &str) -> std::io::Result<()> {
    let mut s = UnixStream::connect(path)?;
    writeln!(s, "{cmd}")?;
    Ok(())
}

/// Send a query verb and read its one-line answer. None = no daemon is
/// accepting connections.
fn query(path: &Path, cmd: &str, timeout: Duration) -> Option<Result<String, String>> {
    let mut s = UnixStream::connect(path).ok()?;
    let _ = s.set_read_timeout(Some(timeout));
    let _ = s.set_write_timeout(Some(timeout));
    if writeln!(s, "{cmd}").is_err() {
        return Some(Err("daemon closed the connection".into()));
    }
    let mut line = String::new();
    let read = BufReader::new((&s).take(1 << 20)).read_line(&mut line);
    let line = line.trim_end_matches(['\n', '\r']);
    Some(match read {
        Ok(_) if line == "ok" => Ok(String::new()),
        Ok(_) if line.starts_with("ok ") => Ok(line[3..].to_string()),
        Ok(_) if line.starts_with("err ") => Err(line[4..].to_string()),
        Ok(_) => Err("daemon gave no answer (older version? `translate quit && translate`)".into()),
        Err(e)
            if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) =>
        {
            Err(format!("daemon did not answer within {}s", timeout.as_secs()))
        }
        Err(e) => Err(format!("reading the daemon's answer: {e}")),
    })
}

/// The daemon's status JSON. None = not running (or still starting:
/// see `daemon_starting`).
pub fn query_status() -> Option<Result<String, String>> {
    let cmd = IpcCommand::Status;
    query(&socket_path(), &cmd.as_cli(), cmd.answer_timeout())
}

/// A daemon holds the instance lock but isn't accepting yet.
pub fn daemon_starting() -> bool {
    daemon_lock_held()
}

/// Env var carrying a set-region rect (`X,Y WxH`) to an autostarted daemon.
const START_REGION_ENV: &str = "TRANSLATE_START_REGION";

/// Daemon side of the autostart hint: the region the CLI is about to set.
pub fn start_region_hint() -> Option<(i32, i32, u32, u32)> {
    let v = std::env::var(START_REGION_ENV).ok()?;
    match parse_set_region(&v)? {
        IpcCommand::SetRegion(x, y, w, h) => Some((x, y, w, h)),
        _ => None,
    }
}

fn spawn_daemon(start_region: Option<(i32, i32, u32, u32)>) -> std::io::Result<()> {
    let exe = std::env::current_exe()?;
    let log_dir = log_dir();
    let _ = std::fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("translate.log");
    // Truncate per daemon start so the log never accumulates across sessions.
    let log = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&log_path);

    let mut cmd = Command::new(exe);
    if let Some((x, y, w, h)) = start_region {
        cmd.env(START_REGION_ENV, format!("{x},{y} {w}x{h}"));
    }
    // Own process group: a Ctrl-C / SIGHUP aimed at the invoking shell
    // or keybind runner must not take the daemon down with it.
    cmd.stdin(Stdio::null()).process_group(0);
    match log {
        Ok(f) => {
            let f2 = f.try_clone()?;
            cmd.stdout(f).stderr(f2);
        }
        Err(_) => {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }
    cmd.spawn()?;
    Ok(())
}

pub fn log_dir() -> PathBuf {
    if let Some(d) = directories::ProjectDirs::from("", "", "translate") {
        d.state_dir()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| d.data_dir().to_path_buf())
    } else {
        PathBuf::from("/tmp")
    }
}

pub fn log_path() -> PathBuf {
    log_dir().join("translate.log")
}

pub fn is_daemon_running() -> bool {
    UnixStream::connect(socket_path()).is_ok()
}

static INSTANCE_LOCK: OnceLock<Flock<File>> = OnceLock::new();
static INCOMING: OnceLock<futures::lock::Mutex<UnboundedReceiver<Request>>> = OnceLock::new();

/// Daemon startup, before any window exists: take the instance lock, then
/// (re)bind the socket and start accepting. Commands queue until the
/// overlay subscribes via `listener_stream`. Ok(false) = another daemon
/// holds the lock. Err = the caller must exit rather than run an overlay
/// nothing can control.
pub fn start_daemon_listener() -> std::io::Result<bool> {
    let mut f = open_lock_file()?;
    // Retry briefly: a CLI's daemon_lock_held() probe holds it for an instant.
    let mut tries = 0;
    let lock = loop {
        match Flock::lock(f, FlockArg::LockExclusiveNonblock) {
            Ok(lock) => break lock,
            Err((back, Errno::EWOULDBLOCK)) if tries < 10 => {
                f = back;
                tries += 1;
                thread::sleep(Duration::from_millis(20));
            }
            Err((_, Errno::EWOULDBLOCK)) => return Ok(false),
            Err((_, e)) => return Err(e.into()),
        }
    };
    let _ = INSTANCE_LOCK.set(lock);

    let path = socket_path();
    // We hold the lock, so any socket file left here is stale.
    match std::fs::remove_file(&path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let listener = UnixListener::bind(&path).map_err(|e| {
        std::io::Error::new(e.kind(), format!("ipc bind {}: {e}", path.display()))
    })?;
    let (tx, rx) = futures::channel::mpsc::unbounded();
    let _ = INCOMING.set(futures::lock::Mutex::new(rx));
    thread::Builder::new()
        .name("ipc-accept".into())
        .spawn(move || accept_loop(listener, tx))?;
    Ok(true)
}

fn accept_loop(listener: UnixListener, tx: UnboundedSender<Request>) {
    loop {
        let conn = match listener.accept() {
            Ok((c, _)) => c,
            Err(_) => {
                // EMFILE and friends: back off instead of spinning.
                thread::sleep(Duration::from_millis(50));
                continue;
            }
        };
        // One line per connection. A client that never sends or never
        // closes stalls the queue for at most the timeout.
        let _ = conn.set_read_timeout(Some(Duration::from_secs(1)));
        let mut line = String::new();
        if BufReader::new((&conn).take(4096)).read_line(&mut line).is_err() {
            continue;
        }
        let Some(cmd) = IpcCommand::parse(&line) else {
            continue;
        };
        // Queries keep the connection for the answer; the rest close now.
        let reply = cmd.is_query().then(|| Reply::new(conn));
        if tx.unbounded_send(Request { cmd, reply }).is_err() {
            return;
        }
    }
}

pub fn listener_stream() -> impl futures::Stream<Item = Request> {
    iced::stream::channel(16, async move |mut sender| {
        let Some(incoming) = INCOMING.get() else {
            eprintln!("translate: ipc listener not started");
            return futures::future::pending().await;
        };
        // Held for this stream's lifetime; a restarted subscription
        // re-acquires it once the old stream is dropped.
        let mut rx = incoming.lock().await;
        while let Some(cmd) = rx.next().await {
            if sender.send(cmd).await.is_err() {
                return;
            }
        }
    })
}
