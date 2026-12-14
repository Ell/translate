// StatusNotifierItem tray. ksni blocking on its own thread; menu actions
// route back through the IPC socket.

use crate::config;
use crate::dub::{self, DubMode};
use crate::ipc::{self, IpcCommand};
use crate::overlay::OverlayMode;
use crate::shortcuts::{self, Entry};
use ksni::blocking::{Handle, TrayMethods};
use ksni::menu::{CheckmarkItem, RadioGroup, RadioItem, StandardItem, SubMenu};
use ksni::MenuItem;
use std::sync::{Mutex, OnceLock};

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

impl ksni::Tray for TrayState {
    fn id(&self) -> String {
        "translate-overlay".into()
    }
    fn title(&self) -> String {
        "Translate".into()
    }
    fn icon_name(&self) -> String {
        // Falls back to "applications-other" if the user's icon theme
        // doesn't ship "translate" or "preferences-desktop-locale".
        "preferences-desktop-locale".into()
    }
    /// Status line, then the user's Hyprland shortcuts (plain text).
    fn tool_tip(&self) -> ksni::ToolTip {
        let mut status = match self.mode {
            OverlayMode::Active if self.peek => "peek (translations hidden)".to_string(),
            OverlayMode::Active => "active".to_string(),
            OverlayMode::FrameOnly => "frame only".to_string(),
            OverlayMode::Hidden => "hidden".to_string(),
        };
        if let Some(p) = &self.current_profile {
            status.push_str(&format!(" · profile {p}"));
        }
        if self.dub != DubMode::Off {
            status.push_str(&format!(" · dub {}", ipc::dub_mode_name(self.dub)));
        }
        ksni::ToolTip {
            title: "translate".into(),
            // Plain text: tray hosts differ in markup support.
            description: format!("{status}\n\n{}", shortcuts::tooltip_text(&shortcuts::entries(), &[])),
            ..Default::default()
        }
    }
    fn menu(&self) -> Vec<MenuItem<Self>> {
        // Key hints from the user's Hyprland binds: "Read now (Super+Shift+R)".
        let keys = shortcuts::entries();
        let keyed = |label: &str, commands: &[&str]| with_key(label, &keys, commands);
        let mut items: Vec<MenuItem<Self>> = vec![
            CheckmarkItem {
                label: keyed("Active", &["show"]),
                checked: matches!(self.mode, OverlayMode::Active),
                activate: Box::new(|_| send(IpcCommand::Show)),
                ..Default::default()
            }
            .into(),
            CheckmarkItem {
                label: keyed("Frame only", &["frame"]),
                checked: matches!(self.mode, OverlayMode::FrameOnly),
                activate: Box::new(|_| send(IpcCommand::Frame)),
                ..Default::default()
            }
            .into(),
            CheckmarkItem {
                label: match (shortcuts::hint_for(&keys, &["hide"]), shortcuts::hint_for(&keys, &["toggle"])) {
                    (Some(h), _) => format!("Hidden ({h})"),
                    (None, Some(t)) => format!("Hidden ({t} toggles)"),
                    (None, None) => "Hidden".into(),
                },
                checked: matches!(self.mode, OverlayMode::Hidden),
                activate: Box::new(|_| send(IpcCommand::Hide)),
                ..Default::default()
            }
            .into(),
            CheckmarkItem {
                label: match shortcuts::hint_for(&keys, &["peek"]) {
                    Some(h) => format!("Peek ({h})"),
                    None => "Peek (hide translations)".into(),
                },
                checked: self.peek,
                enabled: matches!(self.mode, OverlayMode::Active),
                activate: Box::new(|_| send(IpcCommand::Peek(None))),
                ..Default::default()
            }
            .into(),
            CheckmarkItem {
                label: match shortcuts::hint_for(&keys, &["select-text"]) {
                    Some(h) => format!("Select text ({h})"),
                    None => "Select text (drag to copy)".into(),
                },
                checked: self.select,
                enabled: matches!(self.mode, OverlayMode::Active),
                activate: Box::new(|_| send(IpcCommand::SelectText(None))),
                ..Default::default()
            }
            .into(),
            MenuItem::Separator,
            StandardItem {
                label: keyed("Capture now", &["capture"]),
                icon_name: "camera-photo".into(),
                activate: Box::new(|_| send(IpcCommand::Capture)),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: keyed("Auto-detect region", &["auto"]),
                icon_name: "zoom-fit-best".into(),
                activate: Box::new(|_| send(IpcCommand::Auto)),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: keyed("Clear translations", &["clear"]),
                activate: Box::new(|_| send(IpcCommand::Clear)),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: keyed("Forget session (names, context)", &["forget"]),
                activate: Box::new(|_| send(IpcCommand::Forget)),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: keyed("Save current position", &["save-region"]),
                icon_name: "document-save".into(),
                activate: Box::new(|_| send(IpcCommand::SaveRegion)),
                ..Default::default()
            }
            .into(),
        ];

        // Dub: cloud TTS, so Off unless switched on this session.
        let dub_on = self.dub != DubMode::Off;
        items.push(MenuItem::Separator);
        items.push(
            SubMenu {
                label: {
                    let state = if dub_on { ipc::dub_mode_name(self.dub) } else { "off" };
                    match shortcuts::hint_for(&keys, &["dub toggle"]) {
                        Some(h) => format!("Dub ({state}; {h} toggles)"),
                        None => format!("Dub ({state})"),
                    }
                },
                submenu: vec![
                    RadioGroup {
                        selected: DUB_MODES.iter().position(|m| *m == self.dub).unwrap_or(0),
                        select: Box::new(|tray: &mut Self, i: usize| {
                            let mode = DUB_MODES.get(i).copied().unwrap_or(DubMode::Off);
                            tray.dub = mode;
                            send(IpcCommand::Dub(Some(mode)));
                        }),
                        options: vec![
                            RadioItem { label: keyed("Off", &["dub off"]), ..Default::default() },
                            RadioItem { label: keyed("Manual (Read now)", &["dub manual"]), ..Default::default() },
                            RadioItem { label: keyed("Auto (every new line)", &["dub auto"]), ..Default::default() },
                        ],
                    }
                    .into(),
                ],
                ..Default::default()
            }
            .into(),
        );
        items.push(
            StandardItem {
                label: keyed("Read now", &["read"]),
                icon_name: "audio-volume-high".into(),
                enabled: dub_on,
                activate: Box::new(|_| send(IpcCommand::Read)),
                ..Default::default()
            }
            .into(),
        );

        // Profile submenu — populated lazily on each menu render so newly
        // added TOML files in profiles/ show up without a daemon restart.
        let names = config::list_profiles();
        if !names.is_empty() {
            let current = self.current_profile.clone();
            let entries: Vec<MenuItem<Self>> = names
                .into_iter()
                .map(|name| {
                    let is_current = current.as_deref() == Some(name.as_str());
                    CheckmarkItem {
                        label: keyed(&name, &[format!("profile {name}").as_str()]),
                        checked: is_current,
                        activate: Box::new(move |_| send(IpcCommand::Profile(name.clone()))),
                        ..Default::default()
                    }
                    .into()
                })
                .collect();
            items.push(MenuItem::Separator);
            items.push(
                SubMenu {
                    label: "Profile".into(),
                    submenu: entries,
                    ..Default::default()
                }
                .into(),
            );
        }

        items.push(MenuItem::Separator);
        items.push(
            StandardItem {
                label: keyed("Settings…", &["settings"]),
                icon_name: "preferences-system".into(),
                activate: Box::new(|_| launch_subcommand("settings")),
                ..Default::default()
            }
            .into(),
        );
        items.push(
            StandardItem {
                label: keyed("Reload config", &["reload"]),
                icon_name: "view-refresh".into(),
                activate: Box::new(|_| send(IpcCommand::Reload)),
                ..Default::default()
            }
            .into(),
        );
        items.push(
            StandardItem {
                label: keyed("Re-register tray", &["ensure-tray"]),
                icon_name: "view-refresh".into(),
                activate: Box::new(|_| send(IpcCommand::EnsureTray)),
                ..Default::default()
            }
            .into(),
        );
        items.push(
            StandardItem {
                label: keyed("Quit", &["quit"]),
                icon_name: "application-exit".into(),
                activate: Box::new(|_| send(IpcCommand::Quit)),
                ..Default::default()
            }
            .into(),
        );
        items
    }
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
        let _ = std::process::Command::new(exe)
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

static TRAY_HANDLE: OnceLock<Mutex<Option<Handle<TrayState>>>> = OnceLock::new();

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
        // Dropping a ksni Handle doesn't stop its service loop — the old
        // icon would stay registered next to the new one. Shut it down,
        // waiting briefly so the two don't overlap.
        let awaiter = old.shutdown();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            awaiter.wait();
            let _ = tx.send(());
        });
        let _ = rx.recv_timeout(std::time::Duration::from_millis(500));
    }
    eprintln!("translate: restarting tray (mode={mode:?})");
    *guard = spawn_tray(mode, profile, peek);
}

fn spawn_tray(mode: OverlayMode, profile: Option<String>, peek: bool) -> Option<Handle<TrayState>> {
    match (TrayState {
        mode,
        current_profile: profile,
        peek,
        select: false,
        dub: dub::mode(),
    })
    .spawn()
    {
        Ok(handle) => {
            eprintln!("translate: tray published on session D-Bus");
            Some(handle)
        }
        Err(e) => {
            let dbus = std::env::var("DBUS_SESSION_BUS_ADDRESS")
                .unwrap_or_else(|_| "(unset!)".into());
            eprintln!(
                "translate: tray spawn failed: {e:#}\n  DBUS_SESSION_BUS_ADDRESS = {dbus}"
            );
            None
        }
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
        let _ = handle.update(f);
    }
}
