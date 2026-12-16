// Talking to the daemon from the settings window. Every call runs on its
// own thread (a starting daemon can take seconds to answer) and is
// awaited from a Task, so the UI never blocks on IPC. Anything to do with
// ElevenLabs (voice lists, previews, the session's dub mode) goes through
// the daemon so its session dub gate applies; this process never contacts
// ElevenLabs itself.

use crate::dub::VoiceInfo;
use crate::ipc;

pub const NOT_RUNNING: &str = "translate isn't running";

#[derive(Debug, Clone, Default, PartialEq)]
pub enum DaemonState {
    /// Before the first status answer.
    #[default]
    Unknown,
    Stopped,
    /// Holds the instance lock but isn't accepting connections yet.
    Starting,
    Running,
    /// Running but the status query failed.
    Error(String),
}

/// The daemon's `status --json`, as far as the window needs it. Contains
/// no OCR text, translations or window identities (the daemon never puts
/// them there).
#[derive(Debug, Clone, Default)]
pub struct DaemonStatus {
    pub state: DaemonState,
    pub mode: Option<String>,
    pub paused: bool,
    pub output: Option<String>,
    pub profile: Option<String>,
    pub model: Option<String>,
    pub ocr: Option<String>,
    pub vertical: bool,
    pub latency_ms: Option<u64>,
    pub vram_mib: Option<u64>,
    pub audio: bool,
    /// "off" | "manual" | "auto"; None from a daemon without dubbing.
    pub dub: Option<String>,
    pub speaking: bool,
    pub dub_chars: Option<u64>,
    /// Local decision model: "off" | "loading" | "loaded"; None from a
    /// daemon without it.
    pub decide: Option<String>,
    /// Hotkeys Windows refused to register in the daemon (taken by another
    /// program), as written in `[hotkeys]`.
    #[cfg(windows)]
    pub hotkeys_failed: Vec<String>,
}

impl DaemonStatus {
    pub fn running(&self) -> bool {
        self.state == DaemonState::Running
    }

    /// The session's dub mode; Off unless the daemon says otherwise.
    pub fn dub_mode(&self) -> &str {
        match self.dub.as_deref() {
            Some(m @ ("manual" | "auto")) if self.running() => m,
            _ => "off",
        }
    }

    pub fn dub_on(&self) -> bool {
        self.dub_mode() != "off"
    }
}

/// Run blocking `f` on its own thread and await the result.
pub async fn off_thread<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = futures::channel::oneshot::channel();
    let spawned = std::thread::Builder::new()
        .name("settings-ipc".into())
        .spawn(move || {
            let _ = tx.send(f());
        });
    if spawned.is_err() {
        return None;
    }
    rx.await.ok()
}

pub async fn fetch_status() -> DaemonStatus {
    off_thread(status_blocking).await.unwrap_or_default()
}

fn status_blocking() -> DaemonStatus {
    match ipc::query_status() {
        Some(Ok(json)) => parse_status(&json),
        Some(Err(e)) => DaemonStatus { state: DaemonState::Error(e), ..Default::default() },
        None if ipc::daemon_starting() => {
            DaemonStatus { state: DaemonState::Starting, ..Default::default() }
        }
        None => DaemonStatus { state: DaemonState::Stopped, ..Default::default() },
    }
}

fn parse_status(json: &str) -> DaemonStatus {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else {
        return DaemonStatus {
            state: DaemonState::Error("unreadable status answer".into()),
            ..Default::default()
        };
    };
    let s = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
    let n = |k: &str| v.get(k).and_then(|x| x.as_u64());
    let b = |k: &str| v.get(k).and_then(|x| x.as_bool()).unwrap_or(false);
    DaemonStatus {
        state: DaemonState::Running,
        mode: s("mode"),
        paused: b("paused"),
        output: s("output"),
        profile: s("profile"),
        model: s("model"),
        ocr: s("ocr"),
        vertical: b("vertical"),
        latency_ms: n("last_latency_ms"),
        vram_mib: n("vram_mib"),
        audio: b("audio"),
        dub: s("dub"),
        speaking: b("speaking"),
        dub_chars: n("dub_chars"),
        decide: s("decide"),
        #[cfg(windows)]
        hotkeys_failed: v
            .get("hotkeys_failed")
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|k| k.as_str().map(str::to_string)).collect())
            .unwrap_or_default(),
    }
}

/// Send one verb: queries return the daemon's answer, other verbs are
/// fire-and-forget. Errors are user-facing one-liners.
fn send(cmd: &str) -> Result<String, String> {
    match ipc::IpcCommand::parse(cmd).map(|c| c.is_query()) {
        None => Err("not supported by this version of translate".into()),
        Some(true) => match ipc::send_query(cmd) {
            Ok(Some(answer)) => answer,
            Ok(None) => Err(NOT_RUNNING.into()),
            Err(e) => Err(e.to_string()),
        },
        Some(false) => match ipc::send_cli(cmd) {
            Ok(ipc::Sent::Delivered) => Ok(String::new()),
            Ok(ipc::Sent::NotRunning) => Err(NOT_RUNNING.into()),
            Err(e) => Err(e.to_string()),
        },
    }
}

/// `dub off|manual|auto` for the running session.
pub async fn set_dub_mode(mode: &'static str) -> Result<String, String> {
    off_thread(move || send(&format!("dub {mode}")).map(|_| mode.to_string()))
        .await
        .unwrap_or_else(|| Err("internal error (worker thread)".into()))
}

/// `profile NAME` (the caller checks the daemon is running: this verb
/// would otherwise start one).
pub async fn switch_profile(name: String) -> Result<String, String> {
    off_thread(move || send(&format!("profile {name}")).map(|_| name))
        .await
        .unwrap_or_else(|| Err("internal error (worker thread)".into()))
}

/// Blocking `reload`; Ok(true) = applied, Ok(false) = no daemon (never
/// starts one).
pub fn reload_blocking() -> Result<bool, String> {
    match ipc::send_cli("reload") {
        Ok(ipc::Sent::Delivered) => Ok(true),
        Ok(ipc::Sent::NotRunning) => Ok(false),
        Err(e) => Err(e.to_string()),
    }
}

#[derive(Debug, Clone, Default)]
pub struct Voices {
    pub list: Vec<VoiceInfo>,
    /// The list came from the daemon (built-in + account voices it knows).
    pub from_daemon: bool,
    /// Why only the built-in catalog is shown, if so.
    pub note: Option<String>,
}

/// Voice list from the daemon (`dub-voices`), else the built-in catalog
/// (local data, no network).
pub async fn fetch_voices(daemon_running: bool) -> Voices {
    off_thread(move || voices_blocking(daemon_running))
        .await
        .unwrap_or_else(|| builtin("internal error (worker thread)"))
}

fn voices_blocking(daemon_running: bool) -> Voices {
    if !daemon_running {
        return builtin("translate isn't running: showing the built-in voices");
    }
    match ipc::send_query("dub-voices") {
        Ok(Some(Ok(json))) => match serde_json::from_str::<Vec<VoiceInfo>>(&json) {
            Ok(list) if !list.is_empty() => Voices { list, from_daemon: true, note: None },
            _ => builtin("the daemon sent no usable voice list: showing the built-in voices"),
        },
        Ok(Some(Err(e))) => builtin(&format!("voice list unavailable ({e}): showing the built-in voices")),
        Ok(None) => builtin("translate isn't running: showing the built-in voices"),
        Err(_) => builtin("this version of translate can't list voices: showing the built-in voices"),
    }
}

fn builtin(note: &str) -> Voices {
    Voices { list: crate::dub::builtin_voices(), from_daemon: false, note: Some(note.to_string()) }
}

/// `dub-preview VOICE_ID`: the daemon speaks a short fixed sample line,
/// only if the session's dub mode allows it.
pub async fn preview(voice_id: String) -> Result<(), String> {
    if voice_id.is_empty() || !voice_id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        return Err("Not a valid voice id".into());
    }
    off_thread(move || match ipc::send_query(&format!("dub-preview {voice_id}")) {
        Ok(Some(Ok(_))) => Ok(()),
        Ok(Some(Err(e))) => Err(e),
        Ok(None) => Err(NOT_RUNNING.into()),
        Err(_) => Err("this version of translate can't play previews".into()),
    })
    .await
    .unwrap_or_else(|| Err("internal error (worker thread)".into()))
}
