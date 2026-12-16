// Global hotkeys from `[hotkeys]` (Windows). A combo like "Ctrl+Alt+T" is
// parsed into modifier bits and a virtual-key code; each bind runs a CLI
// command through `crate::run_command`. Off Windows nothing is registered
// (the desktop's own binds run the CLI).
//
// The key table is plain numbers (Windows VK_* values) so parsing and its
// tests run on every platform.

use crate::config;

#[cfg(windows)]
mod win32;

pub const CTRL: u8 = 1;
pub const ALT: u8 = 2;
pub const SHIFT: u8 = 4;
pub const WIN: u8 = 8;

/// Modifier bits (CTRL, ALT, SHIFT, WIN) plus a Windows virtual-key code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Combo {
    pub mods: u8,
    pub vk: u16,
}

// Virtual-key codes (winuser.h). Letters and digits are their ASCII codes.
pub const VK_BACK: u16 = 0x08;
pub const VK_TAB: u16 = 0x09;
pub const VK_RETURN: u16 = 0x0D;
pub const VK_SHIFT: u16 = 0x10;
pub const VK_CONTROL: u16 = 0x11;
pub const VK_MENU: u16 = 0x12;
pub const VK_PAUSE: u16 = 0x13;
pub const VK_CAPITAL: u16 = 0x14;
pub const VK_ESCAPE: u16 = 0x1B;
pub const VK_SPACE: u16 = 0x20;
pub const VK_PRIOR: u16 = 0x21;
pub const VK_NEXT: u16 = 0x22;
pub const VK_END: u16 = 0x23;
pub const VK_HOME: u16 = 0x24;
pub const VK_LEFT: u16 = 0x25;
pub const VK_UP: u16 = 0x26;
pub const VK_RIGHT: u16 = 0x27;
pub const VK_DOWN: u16 = 0x28;
pub const VK_SNAPSHOT: u16 = 0x2C;
pub const VK_INSERT: u16 = 0x2D;
pub const VK_DELETE: u16 = 0x2E;
pub const VK_LWIN: u16 = 0x5B;
pub const VK_RWIN: u16 = 0x5C;
pub const VK_APPS: u16 = 0x5D;
pub const VK_NUMPAD0: u16 = 0x60;
pub const VK_MULTIPLY: u16 = 0x6A;
pub const VK_ADD: u16 = 0x6B;
pub const VK_SUBTRACT: u16 = 0x6D;
pub const VK_DECIMAL: u16 = 0x6E;
pub const VK_DIVIDE: u16 = 0x6F;
pub const VK_F1: u16 = 0x70;
pub const VK_NUMLOCK: u16 = 0x90;
pub const VK_SCROLL: u16 = 0x91;
pub const VK_OEM_1: u16 = 0xBA;
pub const VK_OEM_PLUS: u16 = 0xBB;
pub const VK_OEM_COMMA: u16 = 0xBC;
pub const VK_OEM_MINUS: u16 = 0xBD;
pub const VK_OEM_PERIOD: u16 = 0xBE;
pub const VK_OEM_2: u16 = 0xBF;
pub const VK_OEM_3: u16 = 0xC0;
pub const VK_OEM_4: u16 = 0xDB;
pub const VK_OEM_5: u16 = 0xDC;
pub const VK_OEM_6: u16 = 0xDD;
pub const VK_OEM_7: u16 = 0xDE;
pub const VK_OEM_102: u16 = 0xE2;

/// Named keys: the code, the spelling `Display` writes, other spellings
/// `parse` takes (all compared without case). The OEM keys are named by
/// what they type on a US layout, except Plus, which Windows defines as
/// the "+" key on every layout.
const NAMED: &[(u16, &str, &[&str])] = &[
    (VK_SPACE, "Space", &[]),
    (VK_RETURN, "Enter", &["Return"]),
    (VK_TAB, "Tab", &[]),
    (VK_ESCAPE, "Esc", &["Escape"]),
    (VK_BACK, "Backspace", &["Back"]),
    (VK_INSERT, "Insert", &["Ins"]),
    (VK_DELETE, "Delete", &["Del"]),
    (VK_HOME, "Home", &[]),
    (VK_END, "End", &[]),
    (VK_PRIOR, "PageUp", &["PgUp", "Page Up", "Prior"]),
    (VK_NEXT, "PageDown", &["PgDn", "Page Down", "Next"]),
    (VK_LEFT, "Left", &[]),
    (VK_UP, "Up", &[]),
    (VK_RIGHT, "Right", &[]),
    (VK_DOWN, "Down", &[]),
    (VK_PAUSE, "Pause", &["Break"]),
    (VK_SNAPSHOT, "PrintScreen", &["PrtSc", "Print", "Print Screen"]),
    (VK_SCROLL, "ScrollLock", &["Scroll Lock"]),
    (VK_CAPITAL, "CapsLock", &["Caps Lock", "Caps"]),
    (VK_NUMLOCK, "NumLock", &["Num Lock"]),
    (VK_APPS, "Menu", &["Apps", "Application"]),
    (VK_MULTIPLY, "Num*", &["NumMultiply", "Multiply"]),
    // Not "Num+": a "+" in the name would split the combo.
    (VK_ADD, "NumPlus", &["NumAdd", "Add"]),
    (VK_SUBTRACT, "Num-", &["NumMinus", "NumSubtract", "Subtract"]),
    (VK_DECIMAL, "Num.", &["NumDecimal", "Decimal", "NumDel"]),
    (VK_DIVIDE, "Num/", &["NumDivide", "Divide"]),
    (VK_OEM_PLUS, "Plus", &["+", "=", "Equal", "Equals"]),
    (VK_OEM_MINUS, "-", &["Minus"]),
    (VK_OEM_COMMA, ",", &["Comma"]),
    (VK_OEM_PERIOD, ".", &["Period", "Dot"]),
    (VK_OEM_1, ";", &["Semicolon"]),
    (VK_OEM_2, "/", &["Slash"]),
    (VK_OEM_3, "`", &["Grave", "Backtick", "Backquote", "Tilde", "~"]),
    (VK_OEM_4, "[", &["BracketLeft", "LeftBracket"]),
    (VK_OEM_5, "\\", &["Backslash"]),
    (VK_OEM_6, "]", &["BracketRight", "RightBracket"]),
    (VK_OEM_7, "'", &["Apostrophe", "Quote"]),
    (VK_OEM_102, "<", &["IntlBackslash", "Oem102"]),
];

/// Modifier spellings `parse` takes.
const MODIFIERS: &[(u8, &[&str])] = &[
    (CTRL, &["ctrl", "control", "ctl"]),
    (ALT, &["alt"]),
    (SHIFT, &["shift"]),
    (WIN, &["win", "windows", "super", "meta"]),
];

/// The code for one key name, or None.
fn key_code(name: &str) -> Option<u16> {
    let lower = name.to_ascii_lowercase();
    let squashed: String = lower.chars().filter(|c| !c.is_whitespace()).collect();
    let mut chars = lower.chars();
    if let (Some(c), None) = (chars.next(), chars.next()) {
        if c.is_ascii_alphanumeric() {
            return Some(c.to_ascii_uppercase() as u16);
        }
    }
    if let Some(n) = squashed.strip_prefix('f').and_then(|n| n.parse::<u16>().ok())
        && (1..=24).contains(&n)
        && !squashed[1..].starts_with('0')
    {
        return Some(VK_F1 + n - 1);
    }
    if let Some(n) = squashed
        .strip_prefix("numpad")
        .or_else(|| squashed.strip_prefix("num"))
        .and_then(|n| n.parse::<u16>().ok())
        .filter(|n| *n <= 9)
        && squashed.chars().last().is_some_and(|c| c.is_ascii_digit())
        && squashed.chars().rev().nth(1).is_some_and(|c| !c.is_ascii_digit())
    {
        return Some(VK_NUMPAD0 + n);
    }
    for (vk, canonical, aliases) in NAMED {
        let same = |s: &str| {
            let s: String = s.to_ascii_lowercase().chars().filter(|c| !c.is_whitespace()).collect();
            s == squashed
        };
        if same(canonical) || aliases.iter().any(|a| same(a)) {
            return Some(*vk);
        }
    }
    // Any other key by its code, as Display writes it ("0x5F").
    if let Some(hex) = squashed.strip_prefix("0x")
        && let Ok(vk) = u16::from_str_radix(hex, 16)
        && (0x01..=0xFE).contains(&vk)
        && !is_modifier_key(vk)
    {
        return Some(vk);
    }
    None
}

/// Codes of the modifier keys themselves (not usable as the key).
fn is_modifier_key(vk: u16) -> bool {
    matches!(vk, VK_SHIFT | VK_CONTROL | VK_MENU | VK_LWIN | VK_RWIN | 0xA0..=0xA5)
}

/// The spelling `Display` writes for a key code.
fn key_name(vk: u16) -> String {
    match vk {
        0x30..=0x39 | 0x41..=0x5A => (vk as u8 as char).to_string(),
        _ if (VK_F1..VK_F1 + 24).contains(&vk) => format!("F{}", vk - VK_F1 + 1),
        _ if (VK_NUMPAD0..VK_NUMPAD0 + 10).contains(&vk) => format!("Num{}", vk - VK_NUMPAD0),
        _ => match NAMED.iter().find(|(code, _, _)| *code == vk) {
            Some((_, name, _)) => name.to_string(),
            None => format!("0x{vk:02X}"),
        },
    }
}

/// Keys that type something: taken alone (or with Shift) they would stop
/// working in every other program.
fn types_text(vk: u16) -> bool {
    matches!(vk, 0x30..=0x39 | 0x41..=0x5A | VK_SPACE | VK_RETURN | VK_TAB | VK_BACK | 0xBA..=0xC0 | 0xDB..=0xDE | VK_OEM_102)
        || (VK_NUMPAD0..=VK_DIVIDE).contains(&vk)
}

/// Keys every program needs alone (editing, moving, leaving): taken
/// without a modifier they would stop working everywhere.
fn needed_alone(vk: u16) -> bool {
    matches!(vk, VK_ESCAPE | VK_BACK | VK_INSERT | VK_DELETE | VK_HOME | VK_END | VK_PRIOR | VK_NEXT)
        || (VK_LEFT..=VK_DOWN).contains(&vk)
}

/// "Ctrl+Alt+T" → Combo. Case and spaces around `+` do not matter. The
/// error is a short sentence for people (the settings window shows it).
pub fn parse(s: &str) -> Result<Combo, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("No key given. Type a combination such as Ctrl+Alt+T.".to_string());
    }
    let mut parts: Vec<&str> = s.split('+').map(str::trim).collect();
    // "Ctrl++": the key is the "+" itself.
    if parts.len() >= 2 && parts[parts.len() - 1].is_empty() && parts[parts.len() - 2].is_empty() {
        parts.truncate(parts.len() - 2);
        parts.push("+");
    }
    let mut mods = 0u8;
    let mut key: Option<(u16, &str)> = None;
    for part in parts {
        if part.is_empty() {
            return Err(format!("\"{s}\" has an empty part. Write keys like Ctrl+Alt+T."));
        }
        let lower = part.to_ascii_lowercase();
        if let Some((bit, _)) = MODIFIERS.iter().find(|(_, names)| names.contains(&lower.as_str())) {
            if key.is_some() {
                return Err(format!("Put {part} before the key."));
            }
            mods |= bit;
            continue;
        }
        let Some(vk) = key_code(part) else {
            return Err(format!("translate can't use \"{part}\" as a key."));
        };
        if let Some((_, first)) = key {
            return Err(format!("Only one key can follow the modifiers, not {first} and {part}."));
        }
        key = Some((vk, part));
    }
    let Some((vk, _)) = key else {
        return Err("Add a key after the modifiers, for example Ctrl+Alt+T.".to_string());
    };
    if mods & !SHIFT == 0 && types_text(vk) {
        return Err(format!("{} alone is needed for typing. Add Ctrl or Alt.", Combo { mods, vk }));
    }
    if mods == 0 && needed_alone(vk) {
        return Err(format!("{} alone is needed in other programs. Add Ctrl or Alt.", Combo { mods, vk }));
    }
    Ok(Combo { mods, vk })
}

impl std::fmt::Display for Combo {
    /// The spelling `parse` takes ("Ctrl+Alt+T").
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (bit, name) in [(CTRL, "Ctrl"), (ALT, "Alt"), (SHIFT, "Shift"), (WIN, "Win")] {
            if self.mods & bit != 0 {
                write!(f, "{name}+")?;
            }
        }
        f.write_str(&key_name(self.vk))
    }
}

/// One registered key: `command` runs on press. A `hold` bind runs
/// `command on` on press and `command off` on release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bind {
    pub combo: Combo,
    pub command: String,
    pub hold: bool,
}

/// The `[hotkeys]` entries in config order: (config key, command, hold).
/// A hold entry runs `<command> on` on press and `<command> off` on release.
pub const ACTIONS: [(&str, &str, bool); 10] = [
    ("select", "select", false),
    ("auto", "auto", false),
    ("toggle", "toggle", false),
    ("peek", "peek", true),
    ("capture", "capture", false),
    ("select_text", "select-text", false),
    ("copy_jp", "copy-jp", false),
    ("copy_en", "copy-en", false),
    ("read", "read", false),
    ("dub_toggle", "dub toggle", false),
];

/// The combo text of one `[hotkeys]` entry, by its config key.
pub fn entry<'a>(cfg: &'a config::Hotkeys, key: &str) -> &'a str {
    match key {
        "select" => &cfg.select,
        "auto" => &cfg.auto,
        "toggle" => &cfg.toggle,
        "peek" => &cfg.peek,
        "capture" => &cfg.capture,
        "select_text" => &cfg.select_text,
        "copy_jp" => &cfg.copy_jp,
        "copy_en" => &cfg.copy_en,
        "read" => &cfg.read,
        "dub_toggle" => &cfg.dub_toggle,
        _ => "",
    }
}

/// The binds `[hotkeys]` asks for, and one line per entry that could not
/// be parsed. Empty entries are no key. Nothing when disabled.
pub fn binds(cfg: &config::Hotkeys) -> (Vec<Bind>, Vec<String>) {
    let (mut binds, mut problems) = (Vec::new(), Vec::new());
    if !cfg.enabled {
        return (binds, problems);
    }
    for (key, command, hold) in ACTIONS {
        let combo = entry(cfg, key);
        if combo.trim().is_empty() {
            continue;
        }
        match parse(combo) {
            Ok(combo) => binds.push(Bind { combo, command: command.to_string(), hold }),
            Err(e) => problems.push(format!("{key}: {e}")),
        }
    }
    (binds, problems)
}

/// The keys that must stay down for a held combo: the key, then each
/// required modifier as any-of (left or right Win).
#[cfg_attr(unix, allow(dead_code))] // used by hotkeys/win32.rs, tested everywhere
pub fn held_keys(combo: Combo) -> Vec<Vec<u16>> {
    let mut keys = vec![vec![combo.vk]];
    for (bit, vks) in [
        (CTRL, &[VK_CONTROL][..]),
        (ALT, &[VK_MENU][..]),
        (SHIFT, &[VK_SHIFT][..]),
        (WIN, &[VK_LWIN, VK_RWIN][..]),
    ] {
        if combo.mods & bit != 0 {
            keys.push(vks.to_vec());
        }
    }
    keys
}

/// Wait until the key or one of its required modifiers is up. `down`
/// reads one key, `tick` sleeps between reads. Returns how many reads
/// saw the combo still held.
#[cfg_attr(unix, allow(dead_code))] // used by hotkeys/win32.rs, tested everywhere
pub fn wait_release(combo: Combo, mut down: impl FnMut(u16) -> bool, mut tick: impl FnMut()) -> usize {
    let keys = held_keys(combo);
    let mut held = 0;
    while keys.iter().all(|any| any.iter().any(|vk| down(*vk))) {
        held += 1;
        tick();
    }
    held
}

/// On Windows AltGr is Ctrl+Alt. A Ctrl+Alt or Ctrl+Alt+Shift combo whose
/// key types a character with AltGr on the keyboard layout would take that
/// character away in every program. `types(vk, shift)` says whether it does.
#[cfg_attr(unix, allow(dead_code))] // used by hotkeys/win32.rs, tested everywhere
pub fn takes_altgr_char(combo: Combo, types: impl FnOnce(u16, bool) -> bool) -> bool {
    combo.mods & !SHIFT == CTRL | ALT && types(combo.vk, combo.mods & SHIFT != 0)
}

/// Register exactly `binds` (replacing what was registered before).
#[cfg(windows)]
pub use win32::{apply, failed};

/// Off Windows there is nothing to register. No Unix caller today: kept
/// so shared code can call it without a cfg.
#[cfg(unix)]
#[allow(dead_code)]
pub fn apply(_binds: Vec<Bind>) {}

/// Combos the system refused at the last `apply` (taken by another app).
#[cfg(unix)]
#[allow(dead_code)]
pub fn failed() -> Vec<String> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn c(mods: u8, vk: u16) -> Combo {
        Combo { mods, vk }
    }

    #[test]
    fn parses_common_combos() {
        assert_eq!(parse("Ctrl+Alt+T"), Ok(c(CTRL | ALT, 0x54)));
        assert_eq!(parse("ctrl + alt + shift + c"), Ok(c(CTRL | ALT | SHIFT, 0x43)));
        assert_eq!(parse("  Win+Shift+5 "), Ok(c(WIN | SHIFT, 0x35)));
        assert_eq!(parse("CONTROL+F12"), Ok(c(CTRL, 0x7B)));
        assert_eq!(parse("F9"), Ok(c(0, 0x78)));
        assert_eq!(parse("Shift+F24"), Ok(c(SHIFT, 0x87)));
        assert_eq!(parse("Alt+Page Up"), Ok(c(ALT, VK_PRIOR)));
        assert_eq!(parse("Alt+pgdn"), Ok(c(ALT, VK_NEXT)));
        assert_eq!(parse("Ctrl+Escape"), Ok(c(CTRL, VK_ESCAPE)));
        assert_eq!(parse("Ctrl+Alt+Space"), Ok(c(CTRL | ALT, VK_SPACE)));
        assert_eq!(parse("Super+Return"), Ok(c(WIN, VK_RETURN)));
        assert_eq!(parse("Ctrl+Num5"), Ok(c(CTRL, VK_NUMPAD0 + 5)));
        assert_eq!(parse("Ctrl+Numpad 0"), Ok(c(CTRL, VK_NUMPAD0)));
        assert_eq!(parse("Pause"), Ok(c(0, VK_PAUSE)));
        assert_eq!(parse("Ctrl+0x5F"), Ok(c(CTRL, 0x5F)));
    }

    #[test]
    fn parses_punctuation() {
        assert_eq!(parse("Ctrl+Alt+`"), Ok(c(CTRL | ALT, VK_OEM_3)));
        assert_eq!(parse("Ctrl+grave"), Ok(c(CTRL, VK_OEM_3)));
        assert_eq!(parse("Ctrl+,"), Ok(c(CTRL, VK_OEM_COMMA)));
        assert_eq!(parse("Ctrl+."), Ok(c(CTRL, VK_OEM_PERIOD)));
        assert_eq!(parse("Ctrl+/"), Ok(c(CTRL, VK_OEM_2)));
        assert_eq!(parse("Ctrl+\\"), Ok(c(CTRL, VK_OEM_5)));
        assert_eq!(parse("Ctrl+["), Ok(c(CTRL, VK_OEM_4)));
        assert_eq!(parse("Ctrl+]"), Ok(c(CTRL, VK_OEM_6)));
        assert_eq!(parse("Ctrl+;"), Ok(c(CTRL, VK_OEM_1)));
        assert_eq!(parse("Ctrl+'"), Ok(c(CTRL, VK_OEM_7)));
        assert_eq!(parse("Ctrl+-"), Ok(c(CTRL, VK_OEM_MINUS)));
        assert_eq!(parse("Ctrl+="), Ok(c(CTRL, VK_OEM_PLUS)));
        assert_eq!(parse("Ctrl++"), Ok(c(CTRL, VK_OEM_PLUS)));
        assert_eq!(parse("Ctrl + Alt + +"), Ok(c(CTRL | ALT, VK_OEM_PLUS)));
        assert_eq!(parse("Ctrl+Plus"), Ok(c(CTRL, VK_OEM_PLUS)));
        assert_eq!(parse("Ctrl+<"), Ok(c(CTRL, VK_OEM_102)));
    }

    #[test]
    fn display_round_trips() {
        for s in [
            "Ctrl+Alt+T",
            "Ctrl+Alt+Shift+C",
            "Win+Z",
            "Ctrl+Alt+Shift+Win+F24",
            "F1",
            "Alt+PageUp",
            "Ctrl+Plus",
            "Ctrl+`",
            "Ctrl+Num7",
            "Ctrl+Num*",
            "Ctrl+Esc",
            "Ctrl+0x5F",
            "Shift+Delete",
        ] {
            assert_eq!(parse(s).map(|c| c.to_string()), Ok(s.to_string()), "{s}");
        }
        // Every code that parses prints back to the same code.
        for mods in [CTRL, CTRL | ALT | SHIFT | WIN] {
            for vk in 1..=0xFEu16 {
                let combo = c(mods, vk);
                if is_modifier_key(vk) {
                    continue;
                }
                assert_eq!(parse(&combo.to_string()), Ok(combo), "{vk:#x}");
            }
        }
        // Spellings fold to one form.
        assert_eq!(parse("control+ALT+return").unwrap().to_string(), "Ctrl+Alt+Enter");
        assert_eq!(parse("super+shift+=").unwrap().to_string(), "Shift+Win+Plus");
    }

    #[test]
    fn config_defaults_parse() {
        for s in ["Ctrl+Alt+T", "Ctrl+Alt+A", "Ctrl+Alt+Shift+T", "Ctrl+Alt+Z", "Ctrl+Alt+C", "Ctrl+Alt+Shift+C"] {
            assert!(parse(s).is_ok(), "{s}");
        }
    }

    #[test]
    fn altgr_combos_that_type_are_caught() {
        // A layout where AltGr+Q types "@" and AltGr+Shift+7 types "{".
        let typing = |vk: u16, shift: bool| (vk, shift) == (0x51, false) || (vk, shift) == (0x37, true);
        let takes = |s: &str| takes_altgr_char(parse(s).unwrap(), typing);
        assert!(takes("Ctrl+Alt+Q"));
        assert!(takes("Ctrl+Alt+Shift+7"));
        assert!(!takes("Ctrl+Alt+T"));
        assert!(!takes("Ctrl+Alt+7"));
        assert!(!takes("Ctrl+Alt+Shift+Q"));
        // Other modifiers are not AltGr, whatever the key types.
        assert!(!takes("Ctrl+Alt+Win+Q"));
        assert!(!takes("Alt+Q"));
        assert!(!takes("Ctrl+Q"));
        assert!(!takes("Ctrl+Shift+Q"));
    }

    #[test]
    fn errors_are_plain() {
        let err = |s: &str| parse(s).unwrap_err();
        assert_eq!(err(""), "No key given. Type a combination such as Ctrl+Alt+T.");
        assert_eq!(err("Ctrl+Alt"), "Add a key after the modifiers, for example Ctrl+Alt+T.");
        assert_eq!(err("Ctrl+Hyper"), "translate can't use \"Hyper\" as a key.");
        assert_eq!(err("Ctrl+A+B"), "Only one key can follow the modifiers, not A and B.");
        assert_eq!(err("T+Ctrl"), "Put Ctrl before the key.");
        assert_eq!(err("Ctrl++Alt"), "\"Ctrl++Alt\" has an empty part. Write keys like Ctrl+Alt+T.");
        assert_eq!(err("T"), "T alone is needed for typing. Add Ctrl or Alt.");
        assert_eq!(err("shift+t"), "Shift+T alone is needed for typing. Add Ctrl or Alt.");
        assert_eq!(err("Space"), "Space alone is needed for typing. Add Ctrl or Alt.");
        for key in ["Esc", "Left", "Up", "Right", "Down", "Delete", "Insert", "Home", "End", "PageUp", "PageDown"] {
            assert_eq!(err(key), format!("{key} alone is needed in other programs. Add Ctrl or Alt."));
        }
        assert_eq!(err("Backspace"), "Backspace alone is needed for typing. Add Ctrl or Alt.");
        assert!(parse("F5").is_ok());
        assert!(parse("Pause").is_ok());
        assert!(parse("Shift+Home").is_ok());
        assert!(parse("F0").is_err());
        assert!(parse("F25").is_err());
        assert!(parse("F01").is_err());
        assert!(parse("Ctrl+0x11").is_err());
        assert!(parse("Ctrl+0x100").is_err());
        assert!(parse("Ctrl+Num10").is_err());
        // Nothing an error says reads as machine text.
        for s in ["", "Ctrl+Alt", "Ctrl+Hyper", "Ctrl+A+B", "T"] {
            let e = err(s);
            assert!(!e.contains('—') && !e.contains('–') && !e.contains(';'), "{e}");
        }
    }

    #[test]
    fn binds_map_config() {
        let mut cfg = config::Hotkeys { enabled: true, ..config::Hotkeys::default() };
        cfg.select = "Ctrl+Alt+T".into();
        cfg.peek = "ctrl+alt+z".into();
        cfg.dub_toggle = "Ctrl+Alt+D".into();
        cfg.read = "nonsense+key".into();
        let (binds, problems) = binds(&cfg);
        let select = binds.iter().find(|b| b.command == "select").unwrap();
        assert_eq!(select.combo, c(CTRL | ALT, 0x54));
        assert!(!select.hold);
        let peek = binds.iter().find(|b| b.command == "peek").unwrap();
        assert!(peek.hold);
        assert!(binds.iter().any(|b| b.command == "dub toggle"));
        assert_eq!(problems, vec!["read: translate can't use \"nonsense\" as a key.".to_string()]);

        cfg.enabled = false;
        assert_eq!(super::binds(&cfg), (Vec::new(), Vec::new()));

        // Every action reads its own field.
        let mut all = config::Hotkeys { enabled: true, ..config::Hotkeys::default() };
        for (i, (key, _, _)) in ACTIONS.iter().enumerate() {
            let field = match *key {
                "select" => &mut all.select,
                "auto" => &mut all.auto,
                "toggle" => &mut all.toggle,
                "peek" => &mut all.peek,
                "capture" => &mut all.capture,
                "select_text" => &mut all.select_text,
                "copy_jp" => &mut all.copy_jp,
                "copy_en" => &mut all.copy_en,
                "read" => &mut all.read,
                "dub_toggle" => &mut all.dub_toggle,
                _ => panic!("{key}"),
            };
            *field = format!("Ctrl+F{}", i + 1);
        }
        let (binds, problems) = super::binds(&all);
        assert!(problems.is_empty());
        let got: Vec<(String, &str)> = binds.iter().map(|b| (b.combo.to_string(), b.command.as_str())).collect();
        let want: Vec<(String, &str)> =
            ACTIONS.iter().enumerate().map(|(i, (_, command, _))| (format!("Ctrl+F{}", i + 1), *command)).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn hold_waits_for_key_and_modifiers() {
        let combo = c(CTRL | ALT, 0x5A);
        assert_eq!(held_keys(combo), vec![vec![0x5A], vec![VK_CONTROL], vec![VK_MENU]]);
        assert_eq!(held_keys(c(WIN, 0x5A))[1], vec![VK_LWIN, VK_RWIN]);

        // Key up after three reads.
        let ticks = Cell::new(0);
        let tick = || ticks.set(ticks.get() + 1);
        assert_eq!(wait_release(combo, |vk| vk != 0x5A || ticks.get() < 3, tick), 3);

        // A modifier let go ends it too, even with the key still down.
        let ticks = Cell::new(0);
        let tick = || ticks.set(ticks.get() + 1);
        assert_eq!(wait_release(combo, |vk| vk != VK_MENU || ticks.get() < 1, tick), 1);

        // Right Win counts for Win.
        let ticks = Cell::new(0);
        let tick = || ticks.set(ticks.get() + 1);
        assert_eq!(wait_release(c(WIN, 0x5A), |vk| vk != VK_LWIN && (vk != 0x5A || ticks.get() < 2), tick), 2);

        // Already up: no wait at all.
        assert_eq!(wait_release(combo, |_| false, || panic!("no tick")), 0);
    }
}
