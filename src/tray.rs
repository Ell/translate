// Tray icon and menu. The menu is built here from `TrayState` as plain
// data (`menu`); a backend shows it: a StatusNotifierItem (tray/sni.rs,
// ksni blocking on its own thread) or the Windows notification area
// (tray/win32.rs). Menu actions route back through the IPC endpoint.

use crate::config;
use crate::dub::{self, DubMode};
use crate::ipc::{self, IpcCommand};
use crate::overlay::OverlayMode;
use crate::shortcuts::{self, Entry};
use std::sync::{Mutex, OnceLock};

#[cfg(unix)]
mod sni;
#[cfg(unix)]
use sni as backend;
#[cfg(windows)]
mod win32;
#[cfg(windows)]
use win32 as backend;

use backend::Handle;

#[derive(Debug)]
struct TrayState {
    mode: OverlayMode,
    current_profile: Option<String>,
    peek: bool,
    select: bool,
    /// The session's dub mode (never persisted; starts Off).
    dub: DubMode,
}

/// Radio order of the Dub submenu.
const DUB_MODES: [DubMode; 3] = [DubMode::Off, DubMode::Manual, DubMode::Auto];

/// What a menu entry does when picked.
#[derive(Clone)]
enum Action {
    Send(IpcCommand),
    /// A Dub radio option: shown as picked at once, then sent.
    Dub(DubMode),
    /// Start `translate <subcommand>` (the settings window).
    Launch(&'static str),
}

/// One tray menu entry, for any backend to show.
enum Item {
    Check { label: String, checked: bool, enabled: bool, action: Action },
    /// `icon` is a freedesktop icon name ("" = none); backends may ignore it.
    Button {
        label: String,
        #[cfg_attr(windows, allow(dead_code))]
        icon: &'static str,
        enabled: bool,
        action: Action,
    },
    Separator,
    Submenu { label: String, items: Vec<Item> },
    /// One-of-n choice; `selected` indexes `options` (label, enabled, action).
    Radio { selected: usize, options: Vec<(String, bool, Action)> },
}

/// Run a picked entry's action. `tray` is the backend's copy of the state.
fn activate(tray: &mut TrayState, action: &Action) {
    match action {
        Action::Send(cmd) => send(cmd.clone()),
        Action::Dub(mode) => {
            tray.dub = *mode;
            send(IpcCommand::Dub(Some(*mode)));
        }
        Action::Launch(sub) => launch_subcommand(sub),
    }
}

/// The status line: mode, profile, dub.
fn status_text(tray: &TrayState) -> String {
    let mut status = match tray.mode {
        OverlayMode::Active if tray.peek => "peek (translations hidden)".to_string(),
        OverlayMode::Active => "active".to_string(),
        OverlayMode::FrameOnly => "frame only".to_string(),
        OverlayMode::Hidden => "hidden".to_string(),
    };
    if let Some(p) = &tray.current_profile {
        status.push_str(&format!(" · profile {p}"));
    }
    if tray.dub != DubMode::Off {
        status.push_str(&format!(" · dub {}", ipc::dub_mode_name(tray.dub)));
    }
    status
}

/// The menu for `tray`, built fresh each time it is shown.
fn menu(tray: &TrayState) -> Vec<Item> {
    // Key hints from the user's Hyprland binds: "Read now (Super+Shift+R)".
    let keys = shortcuts::entries();
    let keyed = |label: &str, commands: &[&str]| with_key(label, &keys, commands);
    let mut items: Vec<Item> = vec![
        Item::Check {
            label: keyed("Active", &["show"]),
            checked: matches!(tray.mode, OverlayMode::Active),
            enabled: true,
            action: Action::Send(IpcCommand::Show),
        },
        Item::Check {
            label: keyed("Frame only", &["frame"]),
            checked: matches!(tray.mode, OverlayMode::FrameOnly),
            enabled: true,
            action: Action::Send(IpcCommand::Frame),
        },
        Item::Check {
            label: match (shortcuts::hint_for(&keys, &["hide"]), shortcuts::hint_for(&keys, &["toggle"])) {
                (Some(h), _) => format!("Hidden ({h})"),
                (None, Some(t)) => format!("Hidden ({t} toggles)"),
                (None, None) => "Hidden".into(),
            },
            checked: matches!(tray.mode, OverlayMode::Hidden),
            enabled: true,
            action: Action::Send(IpcCommand::Hide),
        },
        Item::Check {
            label: match shortcuts::hint_for(&keys, &["peek"]) {
                Some(h) => format!("Peek ({h})"),
                None => "Peek (hide translations)".into(),
            },
            checked: tray.peek,
            enabled: matches!(tray.mode, OverlayMode::Active),
            action: Action::Send(IpcCommand::Peek(None)),
        },
        Item::Check {
            label: match shortcuts::hint_for(&keys, &["select-text"]) {
                Some(h) => format!("Select text ({h})"),
                None => "Select text (drag to copy)".into(),
            },
            checked: tray.select,
            enabled: matches!(tray.mode, OverlayMode::Active),
            action: Action::Send(IpcCommand::SelectText(None)),
        },
        Item::Separator,
        Item::Button {
            label: keyed("Capture now", &["capture"]),
            icon: "camera-photo",
            enabled: true,
            action: Action::Send(IpcCommand::Capture),
        },
        Item::Button {
            label: keyed("Auto-detect region", &["auto"]),
            icon: "zoom-fit-best",
            enabled: true,
            action: Action::Send(IpcCommand::Auto),
        },
        Item::Button {
            label: keyed("Clear translations", &["clear"]),
            icon: "",
            enabled: true,
            action: Action::Send(IpcCommand::Clear),
        },
        Item::Button {
            label: keyed("Forget session (names, context)", &["forget"]),
            icon: "",
            enabled: true,
            action: Action::Send(IpcCommand::Forget),
        },
        Item::Button {
            label: keyed("Save current position", &["save-region"]),
            icon: "document-save",
            enabled: true,
            action: Action::Send(IpcCommand::SaveRegion),
        },
    ];

    // Dub: cloud TTS, so Off unless switched on this session.
    let dub_on = tray.dub != DubMode::Off;
    items.push(Item::Separator);
    items.push(Item::Submenu {
        label: {
            let state = if dub_on { ipc::dub_mode_name(tray.dub) } else { "off" };
            match shortcuts::hint_for(&keys, &["dub toggle"]) {
                Some(h) => format!("Dub ({state}; {h} toggles)"),
                None => format!("Dub ({state})"),
            }
        },
        items: vec![Item::Radio {
            selected: DUB_MODES.iter().position(|m| *m == tray.dub).unwrap_or(0),
            // Where dubbing is not supported, only Off can be picked.
            options: vec![
                (keyed("Off", &["dub off"]), true, Action::Dub(DUB_MODES[0])),
                (keyed("Manual (Read now)", &["dub manual"]), dub::supported(), Action::Dub(DUB_MODES[1])),
                (keyed("Auto (every new line)", &["dub auto"]), dub::supported(), Action::Dub(DUB_MODES[2])),
            ],
        }],
    });
    items.push(Item::Button {
        label: keyed("Read now", &["read"]),
        icon: "audio-volume-high",
        enabled: dub_on,
        action: Action::Send(IpcCommand::Read),
    });

    // Profile submenu — populated lazily on each menu render so newly
    // added TOML files in profiles/ show up without a daemon restart.
    let names = config::list_profiles();
    if !names.is_empty() {
        let current = tray.current_profile.clone();
        let entries: Vec<Item> = names
            .into_iter()
            .map(|name| {
                let is_current = current.as_deref() == Some(name.as_str());
                Item::Check {
                    label: keyed(&name, &[format!("profile {name}").as_str()]),
                    checked: is_current,
                    enabled: true,
                    action: Action::Send(IpcCommand::Profile(name.clone())),
                }
            })
            .collect();
        items.push(Item::Separator);
        items.push(Item::Submenu { label: "Profile".into(), items: entries });
    }

    items.push(Item::Separator);
    items.push(Item::Button {
        label: keyed("Settings…", &["settings"]),
        icon: "preferences-system",
        enabled: true,
        action: Action::Launch("settings"),
    });
    items.push(Item::Button {
        label: keyed("Reload config", &["reload"]),
        icon: "view-refresh",
        enabled: true,
        action: Action::Send(IpcCommand::Reload),
    });
    items.push(Item::Button {
        label: keyed("Re-register tray", &["ensure-tray"]),
        icon: "view-refresh",
        enabled: true,
        action: Action::Send(IpcCommand::EnsureTray),
    });
    items.push(Item::Button {
        label: keyed("Quit", &["quit"]),
        icon: "application-exit",
        enabled: true,
        action: Action::Send(IpcCommand::Quit),
    });
    items
}

/// `label (keys)` when one of `commands` has a Hyprland bind.
fn with_key(label: &str, entries: &[Entry], commands: &[&str]) -> String {
    match shortcuts::hint_for(entries, commands) {
        Some(h) => format!("{label} ({h})"),
        None => label.to_string(),
    }
}

fn launch_subcommand(sub: &str) {
    if let Ok(exe) = std::env::current_exe() {
        let mut cmd = crate::sys::quiet_command(exe);
        // The overlay's renderer is the daemon's own default, not the user's.
        if cfg!(windows) && std::env::var_os(crate::overlay::RENDERER_DEFAULTED).is_some() {
            cmd.env_remove("ICED_BACKEND").env_remove(crate::overlay::RENDERER_DEFAULTED);
        }
        let _ = cmd
            .arg(sub)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
    }
}

fn send(cmd: IpcCommand) {
    // Loopback through the socket so commands serialize via iced.
    let cli = cmd.as_cli();
    if !cmd.is_query() {
        if let Err(e) = ipc::send_cli(&cli) {
            eprintln!("translate: tray->ipc send failed: {e}");
        }
        return;
    }
    // A query waits for its answer (`read` until the speech request went
    // through): never on the menu's thread.
    let spawned = std::thread::Builder::new().name("translate-tray-query".into()).spawn(move || {
        match ipc::send_query(&cli) {
            Ok(Some(Err(msg))) => eprintln!("translate: tray: {} failed: {msg}", cmd_verb(&cli)),
            Err(e) => eprintln!("translate: tray->ipc send failed: {e}"),
            _ => {}
        }
    });
    if let Err(e) = spawned {
        eprintln!("translate: spawn tray query failed: {e}");
    }
}

fn cmd_verb(cli: &str) -> &str {
    cli.split_whitespace().next().unwrap_or("")
}

static TRAY_HANDLE: OnceLock<Mutex<Option<Handle>>> = OnceLock::new();

/// Idempotent; respawns if the previous tray service has died.
pub fn start(initial_mode: OverlayMode) {
    let slot = TRAY_HANDLE.get_or_init(|| Mutex::new(None));
    let mut guard = slot.lock().unwrap();
    if guard.as_ref().is_some_and(|h| !h.is_closed()) {
        return;
    }
    *guard = spawn_tray(initial_mode, None, false);
}

/// Force-restart with fresh D-Bus registration.
pub fn restart(mode: OverlayMode, profile: Option<String>, peek: bool) {
    let slot = TRAY_HANDLE.get_or_init(|| Mutex::new(None));
    let mut guard = slot.lock().unwrap();
    if let Some(old) = guard.take() {
        // The old icon must not stay next to the new one.
        old.shutdown();
    }
    eprintln!("translate: restarting tray (mode={mode:?})");
    *guard = spawn_tray(mode, profile, peek);
}

fn spawn_tray(mode: OverlayMode, profile: Option<String>, peek: bool) -> Option<Handle> {
    backend::spawn(TrayState {
        mode,
        current_profile: profile,
        peek,
        select: false,
        dub: dub::mode(),
    })
}

/// Before `process::exit` (which skips destructors). The Windows icon
/// stays in the notification area until it is deleted. On Unix the bus
/// drops the item with the process, so nothing to do.
pub fn shutdown() {
    if cfg!(unix) {
        return;
    }
    if let Some(handle) = TRAY_HANDLE.get().and_then(|slot| slot.lock().unwrap().take()) {
        handle.shutdown();
    }
}

pub fn set_mode(mode: OverlayMode) {
    update_tray(move |t| t.mode = mode);
}

pub fn set_profile(name: Option<String>) {
    update_tray(move |t| t.current_profile = name);
}

pub fn set_peek(on: bool) {
    update_tray(move |t| t.peek = on);
}

pub fn set_select(on: bool) {
    update_tray(move |t| t.select = on);
}

pub fn set_dub(mode: DubMode) {
    update_tray(move |t| t.dub = mode);
}

fn update_tray(f: impl FnOnce(&mut TrayState) + Send + 'static) {
    let Some(slot) = TRAY_HANDLE.get() else {
        return;
    };
    let guard = slot.lock().unwrap();
    if let Some(handle) = guard.as_ref() {
        handle.update(f);
    }
}
