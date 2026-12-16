// The user's Hyprland binds for `translate …`, for the waybar tooltip, the
// tray, `translate keys` and the settings window. On Windows the binds are
// the `[hotkeys]` section of config.toml instead (registered by
// hotkeys.rs), and the Hyprland reader below goes unused.
//
// Read from the config file itself: `hyprctl binds -j` shows a Lua bind's
// dispatcher only as "__lua" plus a ref number. hyprland.lua wins when it
// exists (Hyprland 0.56 loads it and ignores hyprland.conf). This isn't a
// Lua interpreter: string locals, `..` and option tables resolve; anything
// else (loop variables, function calls) is "unknown", which only matters
// for suggesting free keys. Results are cached until a file's mtime moves.

// The Hyprland reader is compiled (and tested) on Windows but not called.
#![cfg_attr(windows, allow(dead_code))]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

/// A bound `translate …` command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shortcut {
    /// For people: "Super+Shift+T", "Super+`".
    pub keys: String,
    /// The CLI arguments: "capture", "peek on".
    pub command: String,
    /// Fires on key release (`{ release = true }` / `bindr`).
    pub release: bool,
}

/// One line of the shortcut list: a bind, or a press `peek on` + release
/// `peek off` pair on the same keys folded into one hold key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub keys: String,
    /// "peek" for a hold pair.
    pub command: String,
    pub hold: bool,
    /// What it does, for people.
    pub what: String,
}

impl Entry {
    /// "Super+A", "hold Super+Z".
    pub fn hint(&self) -> String {
        if self.hold { format!("hold {}", self.keys) } else { self.keys.clone() }
    }
}

/// The bound shortcuts, in config order.
#[cfg(unix)]
pub fn shortcuts() -> Vec<Shortcut> {
    shortcuts_of(&hypr().binds)
}

/// The bound shortcuts, in config order. In the daemon, keys that were
/// refused at registration do nothing, so they are left out.
#[cfg(windows)]
pub fn shortcuts() -> Vec<Shortcut> {
    let refused = crate::hotkeys::failed();
    let mut list = hotkey_shortcuts(&hotkeys_config());
    list.retain(|s| !refused.contains(&s.keys));
    list
}

/// The shortcut list for people (hold pairs folded).
pub fn entries() -> Vec<Entry> {
    fold(&shortcuts())
}

/// The Hyprland config file the binds come from.
#[cfg(unix)]
pub fn config_file() -> Option<PathBuf> {
    hypr().file.clone()
}

/// The file the binds come from: config.toml.
#[cfg(windows)]
pub fn config_file() -> Option<PathBuf> {
    Some(crate::config::config_path())
}

/// The first entry running one of `commands`, as a key hint.
pub fn hint_for(entries: &[Entry], commands: &[&str]) -> Option<String> {
    entries.iter().find(|e| commands.contains(&e.command.as_str())).map(Entry::hint)
}

/// What a `translate` command does, for people.
pub fn describe(command: &str) -> String {
    let words: Vec<&str> = command.split_whitespace().collect();
    let s = match words.as_slice() {
        [] => "start translate",
        ["select"] => "select a region",
        ["auto"] => "auto-detect the dialogue box",
        ["toggle"] => "show / hide",
        ["show"] => "show (translating)",
        ["hide"] => "hide",
        ["frame"] => "frame only",
        ["capture"] => "capture now",
        ["clear"] => "clear translations",
        ["peek"] | ["peek", "toggle"] => "peek at the original (toggle)",
        ["peek", "on"] => "peek at the original",
        ["peek", "off"] => "stop peeking",
        ["select-text"] | ["select-text", "toggle"] => "select text with the mouse (toggle)",
        ["select-text", "on"] => "select text with the mouse",
        ["select-text", "off"] => "stop selecting text",
        ["copy-jp"] => "copy the Japanese",
        ["copy-en"] => "copy the English",
        ["read"] => "read the line aloud (dub on)",
        ["dub"] => "print the dub mode",
        ["dub", "toggle"] => "dubbing on / off",
        ["dub", "off"] => "dubbing off",
        ["dub", "manual"] => "dubbing: manual (on read)",
        ["dub", "auto"] => "dubbing: auto (every line)",
        ["forget"] => "forget names & context",
        ["reload"] => "reload config",
        ["save-region"] => "save the overlay position",
        ["settings"] => "open settings",
        ["ensure-tray"] => "re-register the tray icon",
        ["quit"] => "quit translate",
        ["status", ..] => "status",
        ["keys"] | ["shortcuts"] => "list shortcuts",
        ["set-region", ..] => "move to a fixed region",
        ["profile", name @ ..] => return format!("switch to profile {}", name.join(" ")),
        _ => return command.to_string(),
    };
    s.to_string()
}

/// A shorter description for the waybar click line.
fn short(command: &str) -> String {
    match command {
        "toggle" => "show/hide".into(),
        "auto" => "auto-detect".into(),
        "select" => "select a region".into(),
        "capture" => "capture".into(),
        _ => describe(command),
    }
}

/// Fold a press `peek on` + release `peek off` on the same keys into one
/// hold entry; drop exact duplicates.
pub fn fold(list: &[Shortcut]) -> Vec<Entry> {
    let paired = |keys: &str, command: &str, release: bool| {
        list.iter().any(|o| o.keys == keys && o.command == command && o.release == release)
    };
    let mut out: Vec<Entry> = Vec::new();
    for s in list {
        let entry = if !s.release && s.command == "peek on" && paired(&s.keys, "peek off", true) {
            Entry { keys: s.keys.clone(), command: "peek".into(), hold: true, what: "peek at the original".into() }
        } else if s.release && s.command == "peek off" && paired(&s.keys, "peek on", false) {
            continue;
        } else {
            let mut what = describe(&s.command);
            if s.release {
                what.push_str(" (on release)");
            }
            let command = if s.command == "peek toggle" { "peek".into() } else { s.command.clone() };
            Entry { keys: s.keys.clone(), command, hold: false, what }
        };
        if !out.contains(&entry) {
            out.push(entry);
        }
    }
    out
}

/// Escape for Pango markup (waybar tooltips, SNI tooltip descriptions).
pub fn markup_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

/// "Shortcuts" tooltip section, plain text: one "keys — what" line per
/// entry, then the click actions (`(how, command)`) on one line.
pub fn tooltip_text(entries: &[Entry], clicks: &[(String, String)]) -> String {
    let mut out = String::from("Shortcuts");
    if entries.is_empty() {
        if cfg!(windows) {
            out.push_str("\nnone set (`translate keys` lists them)");
        } else {
            out.push_str("\nnone bound in Hyprland (`translate keys` suggests some)");
        }
    }
    for e in entries {
        let _ = write!(out, "\n{} — {}", e.hint(), e.what);
    }
    if !clicks.is_empty() {
        let line: Vec<String> = clicks.iter().map(|(how, cmd)| format!("{how}: {}", short(cmd))).collect();
        out.push('\n');
        out.push_str(&line.join(" · "));
    }
    out
}

/// The waybar module's tooltip section: shortcuts plus its click actions.
pub fn waybar_section() -> String {
    tooltip_text(&entries(), &waybar_clicks())
}

/// `translate keys`: the bound shortcuts, the waybar clicks, then the
/// useful commands without a key, each with a ready-to-paste bind.
#[cfg(unix)]
pub fn report() -> String {
    if !on_hyprland() {
        return "Shortcuts are only read from a Hyprland config. In this session, bind the commands\n\
                (`translate select`, `translate toggle`, `translate auto`, `translate peek on` / `peek off`, ...)\n\
                in your window manager or hotkey daemon; the README has an example for each.\n"
            .to_string();
    }
    let h = hypr();
    let entries = fold(&shortcuts_of(&h.binds));
    let mut out = String::new();
    match &h.file {
        Some(f) => {
            let _ = writeln!(out, "Hyprland shortcuts (from {}):", tilde(f));
            if entries.is_empty() {
                out.push_str("  (no bind runs `translate`)\n");
            }
        }
        None => out.push_str("No Hyprland config found (~/.config/hypr/hyprland.lua or hyprland.conf).\n"),
    }
    let rows: Vec<(String, String)> = entries.iter().map(|e| (e.hint(), e.what.clone())).collect();
    out.push_str(&aligned(&rows));

    let clicks = waybar_clicks();
    if !clicks.is_empty() {
        out.push_str("\nWaybar (the TL module):\n");
        let rows: Vec<(String, String)> = clicks.into_iter().map(|(how, cmd)| (how, describe(&cmd))).collect();
        out.push_str(&aligned(&rows));
    }

    let lua = h.lua || h.file.is_none();
    let suggestions = suggest(&h.binds, lua);
    if suggestions.is_empty() {
        out.push_str("\nEvery common command has a key.\n");
        return out;
    }
    let file = h.file.as_deref().map_or_else(|| "hyprland.lua".to_string(), tilde);
    let _ = writeln!(out, "\nNo key yet (paste into {file}):");
    for s in &suggestions {
        let _ = writeln!(out, "  {}", s.what);
        for line in &s.lines {
            let _ = writeln!(out, "    {line}");
        }
    }
    if suggestions.iter().any(|s| s.lines.iter().any(|l| l.contains('<'))) {
        out.push_str("  (<keys>: pick a combination that's still free)\n");
    }
    out
}

/// `translate keys` on Windows: the `[hotkeys]` binds, entries that do
/// not parse, and the actions without a key.
#[cfg(windows)]
pub fn report() -> String {
    let mut out = hotkeys_report(&hotkeys_config(), &crate::config::config_path());
    // Only the running translate knows which keys it could not register.
    let refused: Vec<String> = crate::ipc::query_status()
        .and_then(Result::ok)
        .and_then(|json| serde_json::from_str::<serde_json::Value>(&json).ok())
        .and_then(|v| v["hotkeys_failed"].as_array().cloned())
        .map(|a| a.iter().filter_map(|k| k.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    if !refused.is_empty() {
        let _ = writeln!(
            out,
            "\nThese keys don't work: {}. Another program has them, or they type a character on your \
             keyboard layout.",
            refused.join(", ")
        );
    }
    out
}

/// `[hotkeys]` from config.toml, without the side effects of
/// `config::load` (no default file written). Missing or unreadable: the
/// defaults, which is what the daemon would use too.
#[cfg(windows)]
fn hotkeys_config() -> crate::config::Hotkeys {
    #[derive(serde::Deserialize, Default)]
    struct Only {
        #[serde(default)]
        hotkeys: crate::config::Hotkeys,
    }
    let path = crate::config::config_path();
    let parsed = cached(&HOTKEYS, Some(path), |path| {
        let only = path
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|body| toml::from_str::<Only>(&body).ok())
            .unwrap_or_default();
        (only.hotkeys, Vec::new())
    });
    parsed.as_ref().clone()
}

#[cfg(windows)]
static HOTKEYS: Mutex<Option<Cached<crate::config::Hotkeys>>> = Mutex::new(None);

/// The `[hotkeys]` binds as shortcuts. A hold key is a press `peek on`
/// plus a release `peek off` on the same keys, as a Hyprland config
/// writes it, so `fold` shows it as one hold entry.
#[cfg_attr(unix, allow(dead_code))]
fn hotkey_shortcuts(cfg: &crate::config::Hotkeys) -> Vec<Shortcut> {
    let mut out = Vec::new();
    for b in crate::hotkeys::binds(cfg).0 {
        let keys = b.combo.to_string();
        if b.hold {
            out.push(Shortcut { keys: keys.clone(), command: format!("{} on", b.command), release: false });
            out.push(Shortcut { keys, command: format!("{} off", b.command), release: true });
        } else {
            out.push(Shortcut { keys, command: b.command, release: false });
        }
    }
    out
}

#[cfg_attr(unix, allow(dead_code))]
fn hotkeys_report(cfg: &crate::config::Hotkeys, file: &Path) -> String {
    let mut out = String::new();
    if !cfg.enabled {
        let _ = writeln!(out, "Hotkeys are off. Set enabled = true under [hotkeys] in {} to use them.", file.display());
        return out;
    }
    let _ = writeln!(out, "Hotkeys (from {}):", file.display());
    let entries = fold(&hotkey_shortcuts(cfg));
    if entries.is_empty() {
        out.push_str("  (none set)\n");
    }
    let rows: Vec<(String, String)> = entries.iter().map(|e| (e.hint(), e.what.clone())).collect();
    out.push_str(&aligned(&rows));

    let problems = crate::hotkeys::binds(cfg).1;
    if !problems.is_empty() {
        out.push_str("\nNot understood:\n");
        for p in &problems {
            let _ = writeln!(out, "  {p}");
        }
    }

    let unset: Vec<(String, String)> = crate::hotkeys::ACTIONS
        .iter()
        .filter(|(key, _, _)| crate::hotkeys::entry(cfg, key).trim().is_empty())
        .map(|(key, command, hold)| {
            let what = if *hold { "hold: peek at the original".to_string() } else { describe(command) };
            (key.to_string(), what)
        })
        .collect();
    if unset.is_empty() {
        out.push_str("\nEvery action has a key.\n");
    } else {
        out.push_str("\nNo key yet. Set one in the settings window or under [hotkeys] in that file:\n");
        out.push_str(&aligned(&unset));
    }
    out
}

fn aligned(rows: &[(String, String)]) -> String {
    let width = rows.iter().map(|(k, _)| k.chars().count()).max().unwrap_or(0);
    let mut out = String::new();
    for (k, v) in rows {
        let pad = " ".repeat(width - k.chars().count() + 3);
        let _ = writeln!(out, "  {k}{pad}{v}");
    }
    out
}

fn tilde(p: &Path) -> String {
    match std::env::var_os("HOME").map(PathBuf::from) {
        Some(home) if !home.as_os_str().is_empty() => match p.strip_prefix(&home) {
            Ok(rest) => format!("~/{}", rest.display()),
            Err(_) => p.display().to_string(),
        },
        _ => p.display().to_string(),
    }
}

// ---------------------------------------------------------------------------
// Binds
// ---------------------------------------------------------------------------

const SUPER: u8 = 1;
const CTRL: u8 = 2;
const ALT: u8 = 4;
const SHIFT: u8 = 8;
const MOD2: u8 = 16;
const MOD3: u8 = 32;
const MOD5: u8 = 64;
const CAPS: u8 = 128;

/// Stands in for a part of a string that couldn't be resolved.
const UNKNOWN: char = '\u{1}';

/// Any bind in the config (not only translate's): suggestions need to know
/// which keys are taken.
#[derive(Debug, Clone, PartialEq)]
struct Bind {
    /// None: not resolvable (a loop variable, a function call).
    mods: Option<u8>,
    key: Option<String>,
    /// The command line, when the dispatcher runs one.
    exec: Option<String>,
    release: bool,
    /// Inside a submap: only live after entering it.
    submap: bool,
}

fn shortcuts_of(binds: &[Bind]) -> Vec<Shortcut> {
    binds
        .iter()
        .filter(|b| !b.submap)
        .filter_map(|b| {
            let command = translate_command(b.exec.as_deref()?)?;
            Some(Shortcut { keys: pretty(b.mods?, b.key.as_deref()?), command, release: b.release })
        })
        .collect()
}

/// The arguments of a `translate …` command line ("" for a bare
/// `translate`); None for any other program.
fn translate_command(exec: &str) -> Option<String> {
    let cut = exec.find([';', '&', '|', '>', '<', '\n']).unwrap_or(exec.len());
    let mut words = exec[..cut].split_whitespace().map(|w| w.trim_matches(['"', '\'']));
    loop {
        let w = words.next()?;
        if w.rsplit('/').next() == Some("translate") {
            return Some(words.collect::<Vec<_>>().join(" "));
        }
        // Env assignments and launcher wrappers before the program.
        let launcher = matches!(w, "env" | "exec" | "setsid" | "nohup" | "uwsm" | "app" | "--");
        if !launcher && !w.contains('=') {
            return None;
        }
    }
}

/// Hyprland matches modifier names as substrings ("SUPER_SHIFT" works).
fn mods_of(s: &str) -> Option<u8> {
    if s.contains(UNKNOWN) || s.contains('$') {
        return None;
    }
    let s = s.to_ascii_uppercase();
    let has = |names: &[&str]| names.iter().any(|n| s.contains(n));
    let mut m = 0;
    for (names, bit) in [
        (&["SUPER", "WIN", "LOGO", "MOD4", "META"][..], SUPER),
        (&["CTRL", "CONTROL"][..], CTRL),
        (&["ALT", "MOD1"][..], ALT),
        (&["SHIFT"][..], SHIFT),
        (&["MOD2"][..], MOD2),
        (&["MOD3"][..], MOD3),
        (&["MOD5"][..], MOD5),
        (&["CAPS"][..], CAPS),
    ] {
        if has(names) {
            m |= bit;
        }
    }
    Some(m)
}

fn key_of(s: &str) -> Option<String> {
    let s = s.trim();
    (!s.is_empty() && !s.contains(UNKNOWN) && !s.contains('$')).then(|| s.to_string())
}

/// "SUPER + SHIFT + T" → modifiers and key.
fn split_lua_keys(s: &str) -> (Option<u8>, Option<String>) {
    let mut parts: Vec<&str> = s.split('+').map(str::trim).collect();
    let key = parts.pop().unwrap_or("");
    (mods_of(&parts.join(" ")), key_of(key))
}

/// "Super+Shift+T".
fn pretty(mods: u8, key: &str) -> String {
    let mut out = String::new();
    for (bit, name) in [(SUPER, "Super"), (CTRL, "Ctrl"), (ALT, "Alt"), (SHIFT, "Shift"), (CAPS, "Caps")] {
        if mods & bit != 0 {
            out.push_str(name);
            out.push('+');
        }
    }
    out.push_str(&pretty_key(key));
    out
}

fn pretty_key(k: &str) -> String {
    let named = match k.to_ascii_lowercase().as_str() {
        "grave" => "`",
        "comma" => ",",
        "period" => ".",
        "slash" => "/",
        "backslash" => "\\",
        "minus" => "-",
        "equal" => "=",
        "semicolon" => ";",
        "apostrophe" => "'",
        "bracketleft" => "[",
        "bracketright" => "]",
        "space" => "Space",
        "return" => "Enter",
        "escape" => "Esc",
        "tab" => "Tab",
        "backspace" => "Backspace",
        "delete" => "Del",
        "prior" | "page_up" => "PgUp",
        "next" | "page_down" => "PgDn",
        _ => "",
    };
    if !named.is_empty() {
        return named.to_string();
    }
    let mut chars = k.chars();
    match chars.next() {
        Some(c) if k.chars().count() == 1 => c.to_uppercase().collect(),
        Some(c) => c.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Suggestions
// ---------------------------------------------------------------------------

/// A command worth a key that has none, with a ready-to-paste bind.
#[derive(Debug, Clone, PartialEq)]
struct Suggestion {
    what: String,
    lines: Vec<String>,
}

/// Commands worth a key, with mnemonic keys to try. "peek" is the hold
/// pair.
const USEFUL: [(&str, &[&str]); 14] = [
    ("select", &["T"]),
    ("auto", &["A"]),
    ("toggle", &["T", "H"]),
    ("capture", &["C", "T"]),
    ("frame", &["F"]),
    ("clear", &["X"]),
    ("peek", &["Z", "P"]),
    ("copy-jp", &["J"]),
    ("copy-en", &["K", "E"]),
    ("read", &["R"]),
    ("dub toggle", &["D"]),
    ("forget", &["N", "G"]),
    ("save-region", &["W", "P"]),
    ("settings", &["comma", "S"]),
];

/// Modifier sets to try, in order: (mask, Lua spelling, conf spelling).
const MOD_SETS: [(u8, &str, &str); 4] = [
    (SUPER, "SUPER", "SUPER"),
    (SUPER | SHIFT, "SUPER + SHIFT", "SUPER SHIFT"),
    (SUPER | ALT, "SUPER + ALT", "SUPER ALT"),
    (SUPER | CTRL, "SUPER + CTRL", "SUPER CTRL"),
];

fn suggest(binds: &[Bind], lua: bool) -> Vec<Suggestion> {
    let bound: Vec<String> = shortcuts_of(binds).into_iter().map(|s| s.command).collect();
    let has = |c: &str| bound.iter().any(|b| b == c);
    let mut taken: Vec<(u8, String)> = Vec::new();
    let mut out = Vec::new();
    for (command, keys) in USEFUL {
        let covered = match command {
            "toggle" => has("toggle") || (has("show") && has("hide")),
            "peek" => bound.iter().any(|b| b.split_whitespace().next() == Some("peek")),
            "dub toggle" => has("dub toggle") || has("dub auto") || has("dub manual"),
            c => has(c),
        };
        if covered {
            continue;
        }
        // Mnemonic key first, then modifier sets.
        let free = keys.iter().find_map(|k| {
            MOD_SETS.iter().find(|(m, _, _)| is_free(binds, &taken, *m, k)).map(|set| (*set, *k))
        });
        let (lua_keys, conf_keys) = match free {
            Some(((mask, lua_mods, conf_mods), key)) => {
                taken.push((mask, key.to_ascii_lowercase()));
                (format!("{lua_mods} + {key}"), format!("{conf_mods}, {key}"))
            }
            None => ("<keys>".to_string(), "<mods>, <key>".to_string()),
        };
        let line = |cmd: &str, release: bool| {
            if lua {
                let opts = if release { ", { release = true }" } else { "" };
                format!("hl.bind(\"{lua_keys}\", hl.dsp.exec_cmd(\"translate {cmd}\"){opts})")
            } else {
                format!("bind{} = {conf_keys}, exec, translate {cmd}", if release { "r" } else { "" })
            }
        };
        let (what, lines) = if command == "peek" {
            ("hold: peek at the original".to_string(), vec![line("peek on", false), line("peek off", true)])
        } else {
            (describe(command), vec![line(command, false)])
        };
        out.push(Suggestion { what, lines });
    }
    out
}

/// No bind (outside submaps) could be on these keys. An unresolved part
/// counts as matching anything.
fn is_free(binds: &[Bind], taken: &[(u8, String)], mods: u8, key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    !taken.iter().any(|(m, k)| *m == mods && *k == key)
        && !binds.iter().filter(|b| !b.submap).any(|b| {
            b.mods.is_none_or(|m| m == mods) && b.key.as_deref().is_none_or(|k| k.eq_ignore_ascii_case(&key))
        })
}

// ---------------------------------------------------------------------------
// Loading + cache
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct Hypr {
    file: Option<PathBuf>,
    lua: bool,
    binds: Vec<Bind>,
}

type Stamps = Vec<(PathBuf, Option<SystemTime>)>;

struct Cached<T> {
    stamps: Stamps,
    value: Arc<T>,
}

static HYPR: Mutex<Option<Cached<Hypr>>> = Mutex::new(None);
static WAYBAR: Mutex<Option<Cached<Vec<(String, String)>>>> = Mutex::new(None);

fn mtime(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

/// Reuse `slot` while `main` is the same file and no file it read changed.
fn cached<T>(
    slot: &Mutex<Option<Cached<T>>>,
    main: Option<PathBuf>,
    load: impl FnOnce(Option<&Path>) -> (T, Vec<PathBuf>),
) -> Arc<T> {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = guard.as_ref() {
        let same_main = c.stamps.first().map(|(p, _)| p) == main.as_ref();
        if same_main && c.stamps.iter().all(|(p, t)| mtime(p) == *t) {
            return c.value.clone();
        }
    }
    let (value, files) = load(main.as_deref());
    let stamps = main.into_iter().chain(files).map(|p| {
        let t = mtime(&p);
        (p, t)
    });
    let value = Arc::new(value);
    *guard = Some(Cached { stamps: stamps.collect(), value: value.clone() });
    value
}

/// $XDG_CONFIG_HOME, then ~/.config (a daemon started with another
/// XDG_CONFIG_HOME still finds the session's Hyprland config).
fn config_dirs(app: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME").filter(|x| !x.is_empty()) {
        dirs.push(PathBuf::from(x).join(app));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        let d = PathBuf::from(home).join(".config").join(app);
        if !dirs.contains(&d) {
            dirs.push(d);
        }
    }
    dirs
}

/// Whether this is a Hyprland session: a leftover Hyprland config says
/// nothing about the keys of another window manager.
fn on_hyprland() -> bool {
    std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some_and(|v| !v.is_empty())
}

fn hypr_file() -> Option<PathBuf> {
    if !on_hyprland() {
        return None;
    }
    config_dirs("hypr")
        .into_iter()
        .flat_map(|d| [d.join("hyprland.lua"), d.join("hyprland.conf")])
        .find(|p| p.is_file())
}

fn hypr() -> Arc<Hypr> {
    cached(&HYPR, hypr_file(), |main| {
        let Some(main) = main else {
            return (Hypr::default(), Vec::new());
        };
        let text = std::fs::read_to_string(main).unwrap_or_default();
        let lua = main.extension().is_some_and(|e| e == "lua");
        let mut files = Vec::new();
        let binds = if lua {
            parse_lua(&text)
        } else {
            let mut st = ConfState::default();
            parse_conf(&text, main.parent().unwrap_or(Path::new(".")), 0, &mut st, &mut files);
            st.binds
        };
        (Hypr { file: Some(main.to_path_buf()), lua, binds }, files)
    })
}

/// The waybar module running `translate status`: its click actions as
/// (how, translate command).
fn waybar_clicks() -> Vec<(String, String)> {
    let main = config_dirs("waybar")
        .into_iter()
        .flat_map(|d| [d.join("config"), d.join("config.jsonc")])
        .find(|p| p.is_file());
    let v = cached(&WAYBAR, main, |main| {
        let clicks = main
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&strip_jsonc(&t)).ok())
            .map(|v| clicks_of(&v))
            .unwrap_or_default();
        (clicks, Vec::new())
    });
    v.as_ref().clone()
}

fn clicks_of(v: &serde_json::Value) -> Vec<(String, String)> {
    const CLICKS: [(&str, &str); 5] = [
        ("on-click", "click"),
        ("on-click-right", "right-click"),
        ("on-click-middle", "middle-click"),
        ("on-scroll-up", "scroll up"),
        ("on-scroll-down", "scroll down"),
    ];
    let bars: Vec<&serde_json::Value> = match v {
        serde_json::Value::Array(a) => a.iter().collect(),
        other => vec![other],
    };
    for bar in bars {
        let Some(obj) = bar.as_object() else { continue };
        for (name, m) in obj {
            let exec = m.get("exec").and_then(|e| e.as_str()).unwrap_or("");
            let ours = name.starts_with("custom/")
                && translate_command(exec).is_some_and(|c| c.starts_with("status"));
            if !ours {
                continue;
            }
            return CLICKS
                .iter()
                .filter_map(|(k, how)| {
                    let cmd = translate_command(m.get(*k)?.as_str()?)?;
                    Some((how.to_string(), cmd))
                })
                .collect();
        }
    }
    Vec::new()
}

/// JSONC → JSON: drop comments and trailing commas (outside strings).
fn strip_jsonc(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let mut in_str = false;
    while i < c.len() {
        let ch = c[i];
        if in_str {
            out.push(ch);
            if ch == '\\' {
                if let Some(&n) = c.get(i + 1) {
                    out.push(n);
                    i += 1;
                }
            } else if ch == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match (ch, c.get(i + 1)) {
            ('"', _) => {
                in_str = true;
                out.push(ch);
                i += 1;
            }
            ('/', Some('/')) => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
            ('/', Some('*')) => {
                i += 2;
                while i < c.len() && !(c[i] == '*' && c.get(i + 1) == Some(&'/')) {
                    i += 1;
                }
                i += 2;
            }
            (',', _) => {
                let mut j = i + 1;
                // Skip whitespace and comments to see what follows.
                loop {
                    while j < c.len() && c[j].is_whitespace() {
                        j += 1;
                    }
                    match (c.get(j), c.get(j + 1)) {
                        (Some('/'), Some('/')) => {
                            while j < c.len() && c[j] != '\n' {
                                j += 1;
                            }
                        }
                        (Some('/'), Some('*')) => {
                            j += 2;
                            while j < c.len() && !(c[j] == '*' && c.get(j + 1) == Some(&'/')) {
                                j += 1;
                            }
                            j += 2;
                        }
                        _ => break,
                    }
                }
                if !matches!(c.get(j), Some('}') | Some(']')) {
                    out.push(',');
                }
                i += 1;
            }
            _ => {
                out.push(ch);
                i += 1;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// hyprland.conf
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ConfState {
    vars: Vec<(String, String)>,
    submap: bool,
    binds: Vec<Bind>,
}

/// `bind[flags] = MODS, KEY, [DESCRIPTION,] DISPATCHER, ARGS`, `$var =
/// value`, `submap = name|reset`, and plain `source = path` includes
/// (no globs; at most a few levels deep). `files` collects the includes
/// read.
fn parse_conf(text: &str, dir: &Path, depth: usize, st: &mut ConfState, files: &mut Vec<PathBuf>) {
    for raw in text.lines() {
        let line = conf_strip_comment(raw);
        let Some((lhs, rhs)) = line.split_once('=') else { continue };
        let (lhs, rhs) = (lhs.trim(), rhs.trim());
        if let Some(name) = lhs.strip_prefix('$') {
            let value = substitute(rhs, &st.vars);
            st.vars.retain(|(n, _)| n != name);
            st.vars.push((name.to_string(), value));
            continue;
        }
        let rhs = substitute(rhs, &st.vars);
        if lhs == "source" {
            if depth < 4
                && let Some(p) = include_path(&rhs, dir)
                && let Ok(t) = std::fs::read_to_string(&p)
            {
                files.push(p.clone());
                parse_conf(&t, p.parent().unwrap_or(dir), depth + 1, st, files);
            }
            continue;
        }
        if lhs == "submap" {
            st.submap = rhs.split(',').next().is_some_and(|s| s.trim() != "reset");
            continue;
        }
        let Some(flags) = lhs.strip_prefix("bind") else { continue };
        if !flags.chars().all(|c| c.is_ascii_lowercase()) {
            continue;
        }
        let n = if flags.contains('d') { 5 } else { 4 };
        let fields: Vec<&str> = rhs.splitn(n, ',').map(str::trim).collect();
        if fields.len() < n - 1 {
            continue;
        }
        let dispatcher = fields[n - 2];
        let args = fields.get(n - 1).copied().unwrap_or("");
        st.binds.push(Bind {
            mods: mods_of(fields[0]),
            key: key_of(fields[1]),
            exec: matches!(dispatcher, "exec" | "execr").then(|| args.to_string()),
            release: flags.contains('r'),
            submap: st.submap,
        });
    }
}

/// `#` starts a comment; `##` is a literal `#`.
fn conf_strip_comment(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '#' {
            if chars.peek() == Some(&'#') {
                chars.next();
                out.push('#');
                continue;
            }
            break;
        }
        out.push(c);
    }
    out
}

/// `$name` → value, longest names first.
fn substitute(s: &str, vars: &[(String, String)]) -> String {
    if !s.contains('$') {
        return s.to_string();
    }
    let mut sorted: Vec<&(String, String)> = vars.iter().collect();
    sorted.sort_by_key(|(n, _)| std::cmp::Reverse(n.len()));
    let mut out = s.to_string();
    for (name, value) in sorted {
        out = out.replace(&format!("${name}"), value);
    }
    out
}

fn include_path(p: &str, dir: &Path) -> Option<PathBuf> {
    if p.is_empty() || p.contains(['*', '?', '[', '$']) {
        return None;
    }
    let path = match p.strip_prefix("~/") {
        Some(rest) => PathBuf::from(std::env::var_os("HOME")?).join(rest),
        None => dir.join(p),
    };
    path.is_file().then_some(path)
}

// ---------------------------------------------------------------------------
// hyprland.lua
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Str(String),
    Num(String),
    Name(String),
    Sym(String),
}

/// Lua tokens; comments dropped.
fn lex(src: &str) -> Vec<Tok> {
    let c: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch == '-' && c.get(i + 1) == Some(&'-') {
            i += 2;
            if let Some(level) = long_bracket(&c, i) {
                i = read_long(&c, i, level).1;
            } else {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
        } else if let Some(level) = (ch == '[').then(|| long_bracket(&c, i)).flatten() {
            let (s, next) = read_long(&c, i, level);
            out.push(Tok::Str(s));
            i = next;
        } else if ch == '"' || ch == '\'' {
            let (s, next) = read_short(&c, i);
            out.push(Tok::Str(s));
            i = next;
        } else if ch.is_alphabetic() || ch == '_' {
            let start = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Tok::Name(c[start..i].iter().collect()));
        } else if ch.is_ascii_digit() {
            let start = i;
            while i < c.len()
                && (c[i].is_ascii_alphanumeric() || (c[i] == '.' && c.get(i + 1) != Some(&'.')))
            {
                i += 1;
            }
            out.push(Tok::Num(c[start..i].iter().collect()));
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            let sym = if two == ".." && c.get(i + 2) == Some(&'.') {
                "...".to_string()
            } else if ["..", "==", "~=", "<=", ">=", "::", "//", "<<", ">>"].contains(&two.as_str()) {
                two
            } else {
                ch.to_string()
            };
            i += sym.chars().count();
            out.push(Tok::Sym(sym));
        }
    }
    out
}

/// `[[`, `[=[`, …: the number of `=`.
fn long_bracket(c: &[char], i: usize) -> Option<usize> {
    if c.get(i) != Some(&'[') {
        return None;
    }
    let mut j = i + 1;
    while c.get(j) == Some(&'=') {
        j += 1;
    }
    (c.get(j) == Some(&'[')).then_some(j - i - 1)
}

/// A long string/comment's content and the index after it.
fn read_long(c: &[char], i: usize, level: usize) -> (String, usize) {
    let mut j = i + level + 2;
    if c.get(j) == Some(&'\n') {
        j += 1;
    }
    let start = j;
    while j < c.len() {
        if c[j] == ']' && c.get(j + level + 1) == Some(&']') && c[j + 1..j + 1 + level].iter().all(|&x| x == '=') {
            return (c[start..j].iter().collect(), j + level + 2);
        }
        j += 1;
    }
    (c[start.min(c.len())..].iter().collect(), c.len())
}

fn read_short(c: &[char], i: usize) -> (String, usize) {
    let quote = c[i];
    let mut s = String::new();
    let mut j = i + 1;
    while j < c.len() {
        let ch = c[j];
        if ch == quote {
            return (s, j + 1);
        }
        if ch == '\n' {
            break;
        }
        if ch != '\\' {
            s.push(ch);
            j += 1;
            continue;
        }
        j += 1;
        let Some(&e) = c.get(j) else { break };
        j += 1;
        match e {
            'n' => s.push('\n'),
            't' => s.push('\t'),
            'r' => s.push('\r'),
            'a' => s.push('\u{7}'),
            'b' => s.push('\u{8}'),
            'f' => s.push('\u{c}'),
            'v' => s.push('\u{b}'),
            'z' => {
                while c.get(j).is_some_and(|c| c.is_whitespace()) {
                    j += 1;
                }
            }
            'x' => {
                let hex: String = c[j..(j + 2).min(c.len())].iter().collect();
                if let Some(ch) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                    s.push(ch);
                }
                j += hex.chars().count();
            }
            'u' if c.get(j) == Some(&'{') => {
                let end = (j..c.len()).find(|&k| c[k] == '}').unwrap_or(c.len());
                let hex: String = c[j + 1..end].iter().collect();
                if let Some(ch) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                    s.push(ch);
                }
                j = end + 1;
            }
            d if d.is_ascii_digit() => {
                let mut n = d.to_digit(10).unwrap_or(0);
                for _ in 0..2 {
                    match c.get(j).and_then(|c| c.to_digit(10)) {
                        Some(x) => {
                            n = n * 10 + x;
                            j += 1;
                        }
                        None => break,
                    }
                }
                if let Some(ch) = char::from_u32(n) {
                    s.push(ch);
                }
            }
            other => s.push(other),
        }
    }
    (s, j)
}

/// A resolved Lua value: a string (UNKNOWN marks unresolved parts), a
/// table's `key = true` fields, or anything else.
#[derive(Debug, Clone, PartialEq)]
enum Val {
    Str(String),
    Table(Vec<String>),
    Unknown,
}

fn is_sym(t: &[Tok], i: usize, s: &str) -> bool {
    matches!(t.get(i), Some(Tok::Sym(x)) if x == s)
}

fn is_name(t: &[Tok], i: usize, s: &str) -> bool {
    matches!(t.get(i), Some(Tok::Name(x)) if x == s)
}

/// `hl . a . b (` style sequences.
fn is_seq(t: &[Tok], i: usize, seq: &[&str]) -> bool {
    seq.iter().enumerate().all(|(k, s)| match t.get(i + k) {
        Some(Tok::Name(x)) | Some(Tok::Sym(x)) => x == s,
        _ => false,
    })
}

fn opens(tok: &Tok) -> bool {
    match tok {
        Tok::Sym(s) => matches!(s.as_str(), "(" | "[" | "{"),
        Tok::Name(n) => matches!(n.as_str(), "function" | "if" | "do" | "repeat"),
        _ => false,
    }
}

fn closes(tok: &Tok) -> bool {
    match tok {
        Tok::Sym(s) => matches!(s.as_str(), ")" | "]" | "}"),
        Tok::Name(n) => matches!(n.as_str(), "end" | "until"),
        _ => false,
    }
}

/// Index of whatever closes the bracket/block opened at `i` (t.len() if
/// unterminated).
fn matching(t: &[Tok], i: usize) -> usize {
    let mut depth = 0usize;
    for (j, tok) in t.iter().enumerate().skip(i) {
        if opens(tok) {
            depth += 1;
        } else if closes(tok) {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return j;
            }
        }
    }
    t.len()
}

/// From inside an argument list: the index of the `,` or `)` that ends
/// the argument starting at `i`.
fn skip_arg(t: &[Tok], mut i: usize) -> usize {
    while i < t.len() {
        if opens(&t[i]) {
            i = matching(t, i) + 1;
            continue;
        }
        if is_sym(t, i, ",") || closes(&t[i]) {
            return i;
        }
        i += 1;
    }
    i
}

const BINOPS: [&str; 15] = ["+", "-", "*", "/", "//", "%", "^", "==", "~=", "<", ">", "<=", ">=", "&", "|"];

/// A `..` chain of terms; any other operator makes it Unknown. Returns the
/// index after what was read (callers re-sync with skip_arg).
fn expr(t: &[Tok], mut i: usize, vars: &HashMap<String, Val>) -> (Val, usize) {
    let mut parts = Vec::new();
    loop {
        let (v, next) = term(t, i, vars);
        parts.push(v);
        i = next;
        if !is_sym(t, i, "..") {
            break;
        }
        i += 1;
    }
    let more = matches!(t.get(i), Some(Tok::Sym(s)) if BINOPS.contains(&s.as_str()))
        || is_name(t, i, "and")
        || is_name(t, i, "or");
    if more {
        return (Val::Unknown, i);
    }
    if parts.len() == 1 {
        return (parts.pop().unwrap_or(Val::Unknown), i);
    }
    let s = parts
        .into_iter()
        .map(|p| match p {
            Val::Str(s) => s,
            _ => UNKNOWN.to_string(),
        })
        .collect();
    (Val::Str(s), i)
}

fn term(t: &[Tok], i: usize, vars: &HashMap<String, Val>) -> (Val, usize) {
    match t.get(i) {
        Some(Tok::Str(s)) => (Val::Str(s.clone()), i + 1),
        Some(Tok::Num(n)) => (Val::Str(n.clone()), i + 1),
        Some(Tok::Sym(s)) if s == "{" => {
            let end = matching(t, i);
            (Val::Table(table_flags(&t[i + 1..end.min(t.len())])), end + 1)
        }
        Some(Tok::Sym(s)) if s == "(" => {
            let end = matching(t, i);
            let (v, j) = expr(t, i + 1, vars);
            let v = if j == end && !is_sym(t, end + 1, "(") { v } else { Val::Unknown };
            (v, end + 1)
        }
        Some(Tok::Sym(s)) if matches!(s.as_str(), "-" | "#" | "~") => (Val::Unknown, term(t, i + 1, vars).1),
        Some(Tok::Name(n)) if n == "not" => (Val::Unknown, term(t, i + 1, vars).1),
        Some(Tok::Name(n)) if n == "function" => (Val::Unknown, matching(t, i) + 1),
        Some(Tok::Name(n)) if matches!(n.as_str(), "nil" | "true" | "false") => (Val::Unknown, i + 1),
        Some(Tok::Name(n)) => {
            // Field access / calls after a name: not a plain variable.
            let mut j = i + 1;
            let mut plain = true;
            loop {
                match t.get(j) {
                    Some(Tok::Sym(s)) if s == "." || s == ":" => j += 2,
                    Some(Tok::Sym(s)) if s == "(" || s == "[" || s == "{" => j = matching(t, j) + 1,
                    Some(Tok::Str(_)) => j += 1,
                    _ => break,
                }
                plain = false;
            }
            let v = if plain { vars.get(n).cloned().unwrap_or(Val::Unknown) } else { Val::Unknown };
            (v, j)
        }
        _ => (Val::Unknown, i),
    }
}

/// The `name = true` fields of a table constructor's body.
fn table_flags(body: &[Tok]) -> Vec<String> {
    let mut flags = Vec::new();
    let mut i = 0;
    while i < body.len() {
        if opens(&body[i]) {
            i = matching(body, i) + 1;
            continue;
        }
        if let Some(Tok::Name(k)) = body.get(i)
            && is_sym(body, i + 1, "=")
            && is_name(body, i + 2, "true")
        {
            flags.push(k.clone());
        }
        i += 1;
    }
    flags
}

const KEYWORDS: [&str; 8] = ["local", "return", "end", "then", "do", "else", "function", "in"];

/// Binds from hyprland.lua: `hl.bind(KEYS, DISPATCHER[, OPTS])`, with
/// `hl.dsp.exec_cmd(CMD)` dispatchers and string locals resolved.
fn parse_lua(src: &str) -> Vec<Bind> {
    let t = lex(src);
    let mut vars: HashMap<String, Val> = HashMap::new();
    let mut binds = Vec::new();
    let mut depth = 0i32;
    let mut submap_end = 0usize;
    for i in 0..t.len() {
        match &t[i] {
            Tok::Sym(s) if matches!(s.as_str(), "(" | "[" | "{") => depth += 1,
            Tok::Sym(s) if matches!(s.as_str(), ")" | "]" | "}") => depth -= 1,
            _ => {}
        }
        let fresh = i == 0 || !matches!(&t[i - 1], Tok::Sym(s) if s == "." || s == ":");
        if fresh && is_seq(&t, i, &["hl", ".", "bind", "("]) {
            if let Some(b) = parse_bind(&t, i + 3, &vars, i < submap_end) {
                binds.push(b);
            }
        } else if fresh && is_seq(&t, i, &["hl", ".", "define_submap", "("]) {
            submap_end = submap_end.max(matching(&t, i + 3));
        }
        // `[local] NAME = expr` at statement level (not table fields or
        // call arguments).
        if depth == 0
            && fresh
            && let Some(Tok::Name(n)) = t.get(i)
            && is_sym(&t, i + 1, "=")
            && !KEYWORDS.contains(&n.as_str())
        {
            let v = if i > 0 && is_name(&t, i - 1, "for") { Val::Unknown } else { expr(&t, i + 2, &vars).0 };
            vars.insert(n.clone(), v);
        }
    }
    binds
}

/// `open` indexes the call's `(`.
fn parse_bind(t: &[Tok], open: usize, vars: &HashMap<String, Val>, submap: bool) -> Option<Bind> {
    let (keys, j) = expr(t, open + 1, vars);
    let j = skip_arg(t, j);
    if !is_sym(t, j, ",") {
        return None;
    }
    let k = j + 1;
    let exec = if is_seq(t, k, &["hl", ".", "dsp", ".", "exec_cmd", "("]) {
        match expr(t, k + 6, vars).0 {
            Val::Str(s) if !s.contains(UNKNOWN) => Some(s),
            _ => None,
        }
    } else {
        None
    };
    let j = skip_arg(t, k);
    let release = is_sym(t, j, ",")
        && matches!(expr(t, j + 1, vars).0, Val::Table(f) if f.iter().any(|f| f == "release"));
    let (mods, key) = match keys {
        Val::Str(s) => split_lua_keys(&s),
        _ => (None, None),
    };
    Some(Bind { mods, key, exec, release, submap })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LUA: &str = r#"
local terminal = "ghostty"
local main_mod = "SUPER" -- the main modifier
--[[ a block comment with hl.bind("SUPER + Q", hl.dsp.exec_cmd("translate quit")) ]]
local tl = 'translate'
hl.bind(main_mod .. " + Return", hl.dsp.exec_cmd(terminal))
hl.bind(main_mod .. " + R", hl.dsp.submap("resize"))
hl.define_submap("resize", function()
    hl.bind("T", hl.dsp.exec_cmd("translate capture"))
    hl.bind("Return", hl.dsp.submap("reset"))
end)
for workspace = 1, 10 do
    local key = workspace % 10
    hl.bind(main_mod .. " + " .. key, hl.dsp.focus({ workspace = workspace }))
end
local locked = { locked = true, release = true }
hl.bind("SUPER + T", hl.dsp.exec_cmd("translate select"))
hl.bind("SUPER + SHIFT + T", hl.dsp.exec_cmd("translate capture"))
hl.bind(main_mod .. " + A", hl.dsp.exec_cmd(tl .. " auto"))
hl.bind(main_mod .. " + grave", hl.dsp.exec_cmd("~/.cargo/bin/translate toggle"))
-- Hold SUPER+Z to peek.
hl.bind("SUPER + Z", hl.dsp.exec_cmd("translate peek on"))
hl.bind("SUPER + Z", hl.dsp.exec_cmd("translate peek off"), { release = true })
hl.bind("SUPER + ALT + D", hl.dsp.exec_cmd("translate dub toggle"), { repeating = true })
hl.bind("SUPER + X", hl.dsp.exec_cmd([[translate clear]]), locked)
hl.bind("SUPER + C", hl.dsp.exec_cmd("translator --not-us"))
"#;

    fn sc(keys: &str, command: &str, release: bool) -> Shortcut {
        Shortcut { keys: keys.into(), command: command.into(), release }
    }

    #[test]
    fn lua_binds() {
        let binds = parse_lua(LUA);
        assert_eq!(
            shortcuts_of(&binds),
            vec![
                sc("Super+T", "select", false),
                sc("Super+Shift+T", "capture", false),
                sc("Super+A", "auto", false),
                sc("Super+`", "toggle", false),
                sc("Super+Z", "peek on", false),
                sc("Super+Z", "peek off", true),
                sc("Super+Alt+D", "dub toggle", false),
                sc("Super+X", "clear", true),
            ]
        );
        // The loop's key is unknown, its modifier isn't.
        assert!(binds.iter().any(|b| b.mods == Some(SUPER) && b.key.is_none()));
        // Submap binds are marked, the comment's bind isn't there.
        assert!(binds.iter().any(|b| b.submap && b.key.as_deref() == Some("T")));
        assert!(!binds.iter().any(|b| b.exec.as_deref() == Some("translate quit")));
        // `terminal` resolved.
        assert!(binds.iter().any(|b| b.exec.as_deref() == Some("ghostty")));
    }

    #[test]
    fn lua_shadowing_and_escapes() {
        let src = r#"
local m = "ALT"
m = "SUPER"
local s = "translate \"copy-jp\""
hl.bind(m .. "+J", hl.dsp.exec_cmd("translate copy-jp"))
hl.bind(m .. " + K", hl.dsp.exec_cmd('translate copy-en'), { release = false })
hl.bind(unknown_mod .. " + L", hl.dsp.exec_cmd("translate read"))
"#;
        let binds = parse_lua(src);
        assert_eq!(
            shortcuts_of(&binds),
            vec![sc("Super+J", "copy-jp", false), sc("Super+K", "copy-en", false)]
        );
        assert_eq!(binds[2].mods, None);
        assert_eq!(binds[2].key.as_deref(), Some("L"));
    }

    const CONF: &str = "
$mainMod = SUPER # Sets the main modifier
$tl = translate
bind = $mainMod, T, exec, translate select
bind = $mainMod SHIFT, T, exec, $tl capture
bind = SUPER_ALT, T, exec, translate toggle
bindr = SUPER, Z, exec, translate peek off
bind = SUPER, Z, exec, translate peek on
bindd = SUPER, R, Read aloud, exec, translate read
bind = $mainMod, Q, killactive,
#bind = SUPER, X, exec, translate clear
bind = SUPER, C, exec, sh -c 'echo ## not a comment'
submap = resize
bind = , F, exec, translate frame
submap = reset
";

    #[test]
    fn conf_binds() {
        let mut st = ConfState::default();
        parse_conf(CONF, Path::new("/nonexistent"), 0, &mut st, &mut Vec::new());
        assert_eq!(
            shortcuts_of(&st.binds),
            vec![
                sc("Super+T", "select", false),
                sc("Super+Shift+T", "capture", false),
                sc("Super+Alt+T", "toggle", false),
                sc("Super+Z", "peek off", true),
                sc("Super+Z", "peek on", false),
                sc("Super+R", "read", false),
            ]
        );
        assert!(st.binds.iter().any(|b| b.exec.as_deref() == Some("sh -c 'echo # not a comment'")));
        assert!(st.binds.iter().any(|b| b.submap && b.key.as_deref() == Some("F")));
    }

    #[test]
    fn fold_hold_pairs() {
        let list = vec![
            sc("Super+Z", "peek off", true),
            sc("Super+Z", "peek on", false),
            sc("Super+P", "peek on", false),
            sc("Super+A", "auto", false),
            sc("Super+A", "auto", false),
        ];
        let e = fold(&list);
        assert_eq!(e.len(), 3);
        assert_eq!(e[0].hint(), "hold Super+Z");
        assert_eq!(e[0].what, "peek at the original");
        assert_eq!(e[0].command, "peek");
        assert_eq!(e[1].hint(), "Super+P");
        assert_eq!(e[2].what, "auto-detect the dialogue box");
        assert_eq!(hint_for(&e, &["auto"]).as_deref(), Some("Super+A"));
        assert_eq!(hint_for(&e, &["read"]), None);
    }

    #[test]
    fn keys_and_commands() {
        assert_eq!(pretty(SUPER | SHIFT, "t"), "Super+Shift+T");
        assert_eq!(pretty(SUPER, "grave"), "Super+`");
        assert_eq!(pretty(SUPER | CTRL | ALT, "Return"), "Super+Ctrl+Alt+Enter");
        assert_eq!(pretty(0, "F5"), "F5");
        assert_eq!(translate_command("translate peek on").as_deref(), Some("peek on"));
        assert_eq!(translate_command("/usr/bin/translate").as_deref(), Some(""));
        assert_eq!(translate_command("FOO=1 translate read; notify-send x").as_deref(), Some("read"));
        assert_eq!(translate_command("uwsm app -- translate auto").as_deref(), Some("auto"));
        assert_eq!(translate_command("translator x"), None);
        assert_eq!(translate_command("echo translate"), None);
        assert_eq!(describe("profile my game"), "switch to profile my game");
    }

    #[test]
    fn tooltip_plain() {
        let e = fold(&[sc("Super+Z", "peek on", false), sc("Super+Z", "peek off", true), sc("Super+<", "read", false)]);
        let t = tooltip_text(&e, &[("click".into(), "toggle".into()), ("right-click".into(), "auto".into())]);
        assert_eq!(
            t,
            "Shortcuts\nhold Super+Z — peek at the original\n\
             Super+< — read the line aloud (dub on)\n\
             click: show/hide · right-click: auto-detect"
        );
        assert_eq!(markup_escape("a & <b>"), "a &amp; &lt;b&gt;");
    }

    #[test]
    fn suggestions_avoid_taken_keys() {
        let binds = parse_lua(LUA);
        let s = suggest(&binds, true);
        let all: Vec<&str> = s.iter().flat_map(|s| s.lines.iter().map(String::as_str)).collect();
        // select/capture/auto/toggle/peek/dub/clear are bound.
        assert!(!all.iter().any(|l| l.contains("translate select")));
        assert!(!all.iter().any(|l| l.contains("translate peek")));
        // SUPER + <anything> is taken by the workspace loop; SUPER+SHIFT is
        // free here apart from T.
        let frame = all.iter().find(|l| l.contains("translate frame")).unwrap();
        assert_eq!(*frame, r#"hl.bind("SUPER + SHIFT + F", hl.dsp.exec_cmd("translate frame"))"#);
        let read = all.iter().find(|l| l.contains("translate read")).unwrap();
        assert!(read.starts_with(r#"hl.bind("SUPER + SHIFT + R""#));
        // No two suggestions share keys.
        let keys: Vec<&str> = all.iter().filter_map(|l| l.split('"').nth(1)).collect();
        let mut dedup = keys.clone();
        dedup.sort();
        dedup.dedup();
        assert_eq!(keys.len(), dedup.len());

        let mut st = ConfState::default();
        parse_conf(CONF, Path::new("/nonexistent"), 0, &mut st, &mut Vec::new());
        let s = suggest(&st.binds, false);
        let peek = s.iter().find(|s| s.lines.iter().any(|l| l.contains("peek")));
        assert!(peek.is_none());
        let auto = s.iter().find(|s| s.lines[0].contains("translate auto")).unwrap();
        assert_eq!(auto.lines[0], "bind = SUPER, A, exec, translate auto");
    }

    #[test]
    fn unknown_mods_block_everything() {
        let binds = vec![Bind { mods: None, key: None, exec: None, release: false, submap: false }];
        let s = suggest(&binds, true);
        assert!(s.iter().all(|s| s.lines[0].contains("<keys>")));
    }

    #[test]
    fn hotkeys_listing() {
        // Not `Default`: on Windows that has keys set.
        let blank = String::new;
        let mut cfg = crate::config::Hotkeys {
            enabled: true,
            select: blank(),
            auto: blank(),
            toggle: blank(),
            peek: blank(),
            capture: blank(),
            select_text: blank(),
            copy_jp: blank(),
            copy_en: blank(),
            read: blank(),
            dub_toggle: blank(),
        };
        cfg.select = "Ctrl+Alt+T".into();
        cfg.peek = "ctrl + alt + z".into();
        cfg.toggle = "Ctrl+Alt+Shift+T".into();
        cfg.read = "Ctrl+Hyper".into();
        let e = fold(&hotkey_shortcuts(&cfg));
        assert_eq!(e.len(), 3);
        assert_eq!(hint_for(&e, &["peek"]).as_deref(), Some("hold Ctrl+Alt+Z"));
        assert_eq!(hint_for(&e, &["toggle"]).as_deref(), Some("Ctrl+Alt+Shift+T"));
        assert_eq!(hint_for(&e, &["read"]), None);
        assert_eq!(
            hotkeys_report(&cfg, Path::new("C:/x/config.toml")),
            "Hotkeys (from C:/x/config.toml):\n\
             \x20 Ctrl+Alt+T         select a region\n\
             \x20 Ctrl+Alt+Shift+T   show / hide\n\
             \x20 hold Ctrl+Alt+Z    peek at the original\n\
             \n\
             Not understood:\n\
             \x20 read: translate can't use \"Hyper\" as a key.\n\
             \n\
             No key yet. Set one in the settings window or under [hotkeys] in that file:\n\
             \x20 auto          auto-detect the dialogue box\n\
             \x20 capture       capture now\n\
             \x20 select_text   select text with the mouse (toggle)\n\
             \x20 copy_jp       copy the Japanese\n\
             \x20 copy_en       copy the English\n\
             \x20 dub_toggle    dubbing on / off\n"
        );
        cfg.enabled = false;
        assert_eq!(
            hotkeys_report(&cfg, Path::new("C:/x/config.toml")),
            "Hotkeys are off. Set enabled = true under [hotkeys] in C:/x/config.toml to use them.\n"
        );
        assert!(hotkey_shortcuts(&cfg).is_empty());
    }

    #[test]
    fn waybar_jsonc() {
        let src = r#"{
  // the bar
  "modules-right": ["custom/translate",],
  "custom/translate": {
    "exec": "translate status --json", /* json */
    "return-type": "json",
    "on-click": "translate toggle",
    "on-click-right": "translate auto",
    "on-click-middle": "pavucontrol",
  },
}"#;
        let v: serde_json::Value = serde_json::from_str(&strip_jsonc(src)).unwrap();
        assert_eq!(
            clicks_of(&v),
            vec![("click".to_string(), "toggle".to_string()), ("right-click".to_string(), "auto".to_string())]
        );
        assert_eq!(strip_jsonc(r#"{"a": "x // y, }"}"#), r#"{"a": "x // y, }"}"#);
    }
}
