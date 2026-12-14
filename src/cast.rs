//! Per-game voice casting for dubbing: which voice speaks for which
//! character. One TOML file per game in `config::casts_dir()`, named by
//! `game_key` — a slug of the window class, plus a hash of the window's
//! initial title for generic hosts (Wine, emulators, players…); the title
//! itself is never stored. Cast files are the only persisted data derived
//! from game text (character names, user-approved); callers create and
//! update them only while dubbing is on. Nothing here logs names, titles,
//! classes, voice choices or text.
//!
//! Characters are keyed by their name plate's source text (`plate_key`),
//! which stays the same however the translator romanizes it; the
//! romanization is only the display name. Other names of a character
//! (a nickname before the real name, OCR misreads, keys of files from
//! before plate keys) are `aliases`. Who is who is worked out in
//! identity.rs.

use crate::config;
use crate::dub::VoiceInfo;
use crate::ocr::OcrBox;
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use unicode_normalization_alignments::UnicodeNormalization;

/// Inferred character traits (`traits_prompt` → LLM → `parse_traits`).
/// gender: "male" | "female" | "neutral" | "unknown";
/// age: "child" | "young" | "middle_aged" | "old" | "" (unknown);
/// tone: one or two lowercase words ("calm", "cheerful") or "".
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Traits {
    pub gender: String,
    pub age: String,
    pub tone: String,
}

/// One character's voice. `manual` entries are the user's pick and are
/// never changed automatically; an auto entry's voice is picked on first
/// sight and may be re-picked once, within its first REPICK_LINES lines,
/// when the gender evidence settles on another gender (`settle`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CastEntry {
    /// Display name (the plate as the translator renders it). Empty in
    /// files from before plate keys: the key is the romanized name there.
    pub name: String,
    pub voice_id: String,
    pub gender: String,
    /// How sure `gender` is, 0.5–1 (0: no evidence recorded).
    pub gender_confidence: f32,
    pub age: String,
    pub tone: String,
    pub manual: bool,
    pub lines_seen: u32,
    /// The one automatic re-pick of the voice has been used.
    pub repicked: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CastFile {
    pub display_name: String,
    /// "" = the Dub default (config), else automatic.
    pub narrator_voice_id: String,
    /// Plate key (`plate_key`) → voice. Files from before plate keys are
    /// keyed by romanized name; those entries move to their plate key the
    /// first time they're seen (`identify`).
    pub characters: BTreeMap<String, CastEntry>,
    /// Another name of a character (plate key) → its key in `characters`.
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
}

/// A character's gender as the evidence has it (identity.rs): "male" |
/// "female" | "neutral" | "unknown", and how sure (0.5–1).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Verdict {
    pub gender: String,
    pub confidence: f32,
}

/// What `settle` did to a character's voice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recast {
    /// The first pick.
    First,
    /// The one re-pick after a confident gender flip.
    Repick,
}

/// An auto voice may be re-picked (once) within this many lines…
pub const REPICK_LINES: u32 = 10;
/// …when the gender verdict is at least this sure.
pub const CONFIDENT: f32 = 0.85;
/// OCR noise must not grow a cast without bound: past this, a new
/// character evicts the least-seen auto entry.
const MAX_CHARACTERS: usize = 300;
const MAX_NAME_CHARS: usize = 48;
const MAX_SLUG: usize = 48;

// ---------------------------------------------------------------- keys

/// Programs whose window class names the runtime, not the game. Matched
/// against the lowercased class without ".exe" (and the last part of a
/// reverse-DNS app id), exactly or followed by - _ . or a space.
const GENERIC_HOSTS: &[&str] = &[
    // Players, launchers, compatibility layers.
    "steam_app_0", "steam_app_default", "explorer", "mpv", "vlc", "electron", "nw", "nwjs",
    "love", "scummvm", "dosbox", "86box", "pcem", "mame", "retroarch",
    // Emulators.
    "np2", "np2kai", "np21", "np21kai", "xm6", "xm6g", "mednafen", "pcsx2", "dolphin",
    "duckstation", "ppsspp", "ppssppqt", "ppssppsdl", "rpcs3", "citra", "lime3ds", "azahar",
    "yuzu", "suyu", "ryujinx", "cemu", "melonds", "desmume", "mgba", "snes9x", "bsnes", "higan",
    "ares", "fceux", "flycast", "redream", "xemu", "vita3k", "xenia", "shadps4", "eka2l1",
    "quasi88", "unz", "onscripter", "ponscripter", "nscripter",
    // Engine runtimes many games ship unrenamed (under Wine the class is
    // the exe name).
    "game", "start", "launcher", "main", "play", "app", "rpg_rt", "siglusengine", "reallive",
    "bgi", "advhd", "krkr", "krkrz", "tvpwin32", "malie", "cs2", "system",
];
const GENERIC_PREFIXES: &[&str] = &["wine", "proton", "steam_proton", "gamescope", "java", "sun-awt-"];

/// Stable, filename-safe cast key for a game window: the class slug
/// ("kanon.exe" → "kanon"); generic hosts add 8 hex digits of a hash of
/// the initial title ("wine-1a2b3c4d") — the title is never stored.
pub fn game_key(class: &str, initial_title: &str) -> String {
    let name = host_name(class);
    let mut key = slug(&name);
    // A non-ASCII class (a Japanese exe name) mostly vanishes from the
    // slug: a hash of it keeps such games apart.
    if name.chars().any(|c| !c.is_ascii() && c.is_alphanumeric()) {
        if key.is_empty() {
            key.push_str("app");
        }
        key.push('-');
        key.push_str(&hash8(&name));
    }
    if key.is_empty() {
        key.push_str("unknown");
    }
    let title = initial_title.trim();
    if is_generic_host(&name) && !title.is_empty() {
        key.push('-');
        key.push_str(&hash8(title));
    }
    key
}

/// Lowercased class without a trailing ".exe".
fn host_name(class: &str) -> String {
    let c = class.trim().to_lowercase();
    match c.strip_suffix(".exe") {
        Some(stem) => stem.trim_end().to_string(),
        None => c,
    }
}

fn is_generic_host(name: &str) -> bool {
    if name.is_empty() {
        return true;
    }
    // Flatpak-style ids ("org.libretro.retroarch"): the last part names it.
    let last = name.rsplit('.').next().unwrap_or(name);
    [name, last].into_iter().any(|n| {
        GENERIC_PREFIXES.iter().any(|p| n.starts_with(p))
            || GENERIC_HOSTS.iter().any(|h| {
                n.strip_prefix(h)
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with(['-', '_', '.', ' ']))
            })
    })
}

fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if out.len() >= MAX_SLUG {
            break;
        }
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

fn hash8(s: &str) -> String {
    format!("{:08x}", (xxhash_rust::xxh3::xxh3_64(s.as_bytes()) >> 32) as u32)
}

/// Keys name files: plain ASCII, no path separators, no dotfiles.
fn valid_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 96
        && !key.starts_with('.')
        && key.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// Display name from a key — a cleaned-up class: "kanon" → "Kanon",
/// "steam_app_1234" → "Steam App 1234", "wine-1a2b3c4d" → "Wine 1a2b3c4d".
fn pretty_key(key: &str) -> String {
    let mut out = String::new();
    let mut prev: Option<char> = None;
    for c in key.chars() {
        let c = if matches!(c, '_' | '-' | '.') { ' ' } else { c };
        if c.is_uppercase() && prev.is_some_and(char::is_lowercase) {
            out.push(' ');
        }
        out.push(c);
        prev = Some(c);
    }
    let words: Vec<String> = out
        .split_whitespace()
        .map(|w| {
            let mut cs = w.chars();
            match cs.next() {
                Some(f) if w.chars().all(|c| !c.is_uppercase()) => f.to_uppercase().chain(cs).collect(),
                _ => w.to_string(),
            }
        })
        .collect();
    let name = truncate(&words.join(" "), MAX_SLUG);
    if name.is_empty() { "Unknown game".to_string() } else { name }
}

// ---------------------------------------------------------------- files

const HEADER: &str = "\
# translate: dub cast for one game (character -> ElevenLabs voice id).
# manual = true keeps your pick; auto entries may be re-cast while unsure.
# Shortcut: `Name = \"VOICE_ID\"` under [characters] is a manual pick.

";

/// Dev tools (`translate test-cast`) keep their casts elsewhere: set
/// once, before any cast is read or written.
static DIR_OVERRIDE: OnceLock<PathBuf> = OnceLock::new();

pub fn set_dir_override(dir: PathBuf) {
    let _ = DIR_OVERRIDE.set(dir);
}

fn casts_dir() -> PathBuf {
    DIR_OVERRIDE.get().cloned().unwrap_or_else(config::casts_dir)
}

fn cast_path(key: &str) -> Option<PathBuf> {
    valid_key(key).then(|| casts_dir().join(format!("{key}.toml")))
}

/// The game's cast; empty when missing. Tolerates hand edits: unknown
/// keys, loose types (`manual = "yes"`, `lines_seen = "3"`), and
/// `Name = "VOICE_ID"` shorthand. An unparseable file is copied to
/// `<key>.toml.bak` first (the next save replaces it).
pub fn load(key: &str) -> CastFile {
    cast_path(key).map(|p| read_file(&p)).unwrap_or_default()
}

/// Atomic write (temp file + rename, 0600). An empty display name is
/// filled from the key.
pub fn save(key: &str, file: &CastFile) -> Result<()> {
    let path = cast_path(key).ok_or_else(|| anyhow!("invalid cast key"))?;
    std::fs::create_dir_all(casts_dir()).context("create the casts directory")?;
    write_file(&path, key, file)
}

/// Removes the game's cast file (and its `.bak`). Errors never name the
/// file: the key is derived from the window class.
pub fn delete(key: &str) -> std::io::Result<()> {
    let path = cast_path(key).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "unexpected cast key")
    })?;
    std::fs::remove_file(&path)?;
    let _ = std::fs::remove_file(path.with_extension("toml.bak"));
    Ok(())
}

/// All casts (key, file), by display name. Display names are filled in.
pub fn list() -> Vec<(String, CastFile)> {
    let Ok(dir) = std::fs::read_dir(casts_dir()) else {
        return Vec::new();
    };
    let mut out: Vec<(String, CastFile)> = dir
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            if path.extension().and_then(|s| s.to_str()) != Some("toml") {
                return None;
            }
            let key = path.file_stem()?.to_str()?.to_string();
            if !valid_key(&key) {
                return None;
            }
            let mut file = read_file(&path);
            if file.display_name.is_empty() {
                file.display_name = pretty_key(&key);
            }
            Some((key, file))
        })
        .collect();
    out.sort_by_cached_key(|(k, f)| (f.display_name.to_lowercase(), k.clone()));
    out
}

fn read_file(path: &Path) -> CastFile {
    let Ok(body) = std::fs::read_to_string(path) else {
        return CastFile::default();
    };
    match body.parse::<toml::Table>() {
        Ok(table) => from_table(&table),
        Err(e) => {
            // Keep the user's file: the next save would replace it.
            let bak = path.with_extension("toml.bak");
            let kept = std::fs::read_to_string(&bak).is_ok_and(|b| b == body)
                || write_atomic(&bak, &body).is_ok();
            let line = e
                .span()
                .and_then(|r| body.get(..r.start))
                .map(|pre| pre.matches('\n').count() + 1);
            // No path or message: both can carry the class or names.
            eprintln!(
                "translate: a dub cast file is invalid (line {}); using an empty cast{}",
                line.map_or("?".to_string(), |l| l.to_string()),
                if kept { ", copy kept as .toml.bak" } else { "" }
            );
            CastFile::default()
        }
    }
}

fn write_file(path: &Path, key: &str, file: &CastFile) -> Result<()> {
    let mut file = file.clone();
    file.display_name = file.display_name.trim().to_string();
    if file.display_name.is_empty() {
        file.display_name = pretty_key(key);
    }
    tidy_aliases(&mut file);
    for e in file.characters.values_mut() {
        // Two decimals are plenty (and read better than f32 noise).
        e.gender_confidence = (e.gender_confidence.clamp(0.0, 1.0) * 100.0).round() / 100.0;
    }
    let body = format!("{HEADER}{}", toml::to_string_pretty(&file).context("serialize the cast")?);
    write_atomic(path, &body)
}

fn from_table(t: &toml::Table) -> CastFile {
    let text = |v: Option<&toml::Value>| {
        v.and_then(toml::Value::as_str).map(|s| s.trim().to_string()).unwrap_or_default()
    };
    let mut file = CastFile {
        display_name: text(t.get("display_name")),
        narrator_voice_id: text(t.get("narrator_voice_id")),
        characters: BTreeMap::new(),
        aliases: BTreeMap::new(),
    };
    let chars = t.get("characters").and_then(toml::Value::as_table);
    for (name, v) in chars.into_iter().flatten() {
        let name = clean_name(name);
        if name.is_empty() {
            continue;
        }
        let entry = match v {
            toml::Value::String(id) => CastEntry {
                voice_id: id.trim().to_string(),
                manual: !id.trim().is_empty(),
                ..Default::default()
            },
            toml::Value::Table(e) => {
                let voice_id = text(e.get("voice_id").or_else(|| e.get("voice")));
                let gender = text(e.get("gender"));
                let age = text(e.get("age"));
                CastEntry {
                    name: clean_name(&text(e.get("name"))),
                    // We always write `manual`; without it, a voice is a
                    // hand-made pick.
                    manual: e.get("manual").and_then(as_flag).unwrap_or(!voice_id.is_empty()),
                    gender: if gender.is_empty() { gender } else { norm_gender(&gender).to_string() },
                    gender_confidence: e
                        .get("gender_confidence")
                        .and_then(as_fraction)
                        .unwrap_or(0.0),
                    age: if age.is_empty() { age } else { norm_age(&age).to_string() },
                    tone: text(e.get("tone")),
                    lines_seen: e.get("lines_seen").and_then(as_count).unwrap_or(0),
                    repicked: e.get("repicked").and_then(as_flag).unwrap_or(false),
                    voice_id,
                }
            }
            _ => continue,
        };
        // Two spellings of one name after hand edits: a manual one wins.
        if file.characters.get(&name).is_some_and(|old| old.manual && !entry.manual) {
            continue;
        }
        file.characters.insert(name, entry);
    }
    let aliases = t.get("aliases").and_then(toml::Value::as_table);
    for (alias, v) in aliases.into_iter().flatten() {
        let Some(to) = v.as_str().map(clean_name) else { continue };
        let alias = plate_key(alias);
        if !alias.is_empty() && !to.is_empty() {
            file.aliases.insert(alias, to);
        }
    }
    tidy_aliases(&mut file);
    file
}

/// Aliases point at an existing character (by its key, else its name),
/// never at another alias, and never shadow a character key.
fn tidy_aliases(file: &mut CastFile) {
    let aliases = std::mem::take(&mut file.aliases);
    for (alias, to) in aliases {
        if file.characters.contains_key(&alias) {
            continue;
        }
        let target = if file.characters.contains_key(&to) {
            Some(to)
        } else {
            by_name(file, &to).map(|(k, _)| k.clone())
        };
        if let Some(target) = target.filter(|t| *t != alias) {
            file.aliases.insert(alias, target);
        }
    }
}

fn as_flag(v: &toml::Value) -> Option<bool> {
    match v {
        toml::Value::Boolean(b) => Some(*b),
        toml::Value::Integer(i) => Some(*i != 0),
        toml::Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "yes" | "on" | "1" => Some(true),
            "false" | "no" | "off" | "0" | "" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn as_fraction(v: &toml::Value) -> Option<f32> {
    let f = match v {
        toml::Value::Float(f) => *f,
        toml::Value::Integer(i) => *i as f64,
        toml::Value::String(s) => s.trim().trim_end_matches('%').trim().parse().ok()?,
        _ => return None,
    };
    // "85" (percent) reads as 0.85.
    let f = if f > 1.0 { f / 100.0 } else { f };
    f.is_finite().then_some(f.clamp(0.0, 1.0) as f32)
}

fn as_count(v: &toml::Value) -> Option<u32> {
    match v {
        toml::Value::Integer(i) => Some((*i).clamp(0, u32::MAX as i64) as u32),
        toml::Value::Float(f) if f.is_finite() => Some(f.clamp(0.0, u32::MAX as f64) as u32),
        toml::Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// Write to a temp file in the same dir (0600), fsync, rename over `path`.
/// Follows a symlinked file instead of replacing it. (Same approach as
/// config.rs; errors don't name the file.)
fn write_atomic(path: &Path, body: &str) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let path = resolved.as_path();
    let dir = path.parent().unwrap_or(Path::new("."));
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("cast");
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!(".{name}.tmp.{}.{seq}", std::process::id()));
    let res = (|| -> Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(body.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)?;
        if let Ok(d) = std::fs::File::open(dir) {
            let _ = d.sync_all();
        }
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res.context("write the cast file")
}

// ---------------------------------------------------------------- names

/// Control characters dropped, whitespace collapsed, length capped.
fn clean_name(s: &str) -> String {
    let s: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    truncate(&s.split_whitespace().collect::<Vec<_>>().join(" "), MAX_NAME_CHARS)
}

/// Letters and digits only, lowercased: "Akiya" == "AKIYA:" == "akiya".
/// Empty for non-names like "???".
fn name_key(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

fn truncate(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((cut, _)) => s[..cut].trim_end().to_string(),
        None => s.to_string(),
    }
}

/// Titles before a Latin name ("Mr. Tanaka" → "tanaka"); kept when they're
/// all there is ("Prince").
const TITLES: &[&str] = &[
    "the", "mr", "mrs", "ms", "miss", "mx", "dr", "doctor", "prof", "professor", "sir", "lord",
    "lady", "dame", "madam", "madame", "master", "mistress", "captain", "capt", "sgt",
    "sergeant", "officer", "detective", "inspector", "king", "queen", "prince", "princess",
    "father", "mother", "sister", "brother", "uncle", "aunt", "auntie", "grandpa", "grandma",
    "old", "young", "big", "little",
];
/// Japanese honorifics after a romanized name ("Akiya-kun" → "akiya").
const HONORIFICS: &[&str] = &[
    "san", "kun", "chan", "sama", "sensei", "senpai", "sempai", "dono", "tan", "chin", "kouhai",
    "kohai", "shi", "nee", "nii", "neesan", "niisan", "oneesan", "oniisan", "oneechan",
    "oniichan", "jr",
];

/// Stable key of a character's name plate, from the plate's text as the
/// game shows it (the source, not the translation): NFKC, whitespace,
/// brackets and punctuation dropped ("【 淳平 】" → "淳平", "ｾﾌﾞﾝ" →
/// "セブン"); Latin names also case-folded without titles and honorifics
/// ("Mr. Tanaka" → "tanaka", "AKIYA-kun" → "akiya", "Jean-Luc" → "jean
/// luc"). "" for plates without letters ("???", "…").
pub fn plate_key(plate: &str) -> String {
    let s: String = plate.nfkc().map(|(c, _)| c).collect();
    if crate::ocr::has_japanese(&s) {
        let key: String = s.chars().filter(|c| c.is_alphanumeric()).collect();
        return truncate(&key, MAX_NAME_CHARS);
    }
    let low = s.to_lowercase();
    let mut words: Vec<&str> = low.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    while words.len() > 1 && words.last().is_some_and(|w| HONORIFICS.contains(w)) {
        words.pop();
    }
    let titles = words.iter().take_while(|w| TITLES.contains(w)).count();
    if titles < words.len() {
        words.drain(..titles);
    }
    truncate(&words.join(" "), MAX_NAME_CHARS)
}

/// Generic plates that hide who's speaking.
const HIDDEN_JA: &[&str] = &[
    "声", "謎の声", "男", "女", "男性", "女性", "少年", "少女", "老人", "老婆", "子供", "子ども",
    "誰か", "誰", "不明", "人影", "影", "男の声", "女の声", "男の子", "女の子", "青年", "謎の人物",
    "アナウンス", "放送", "通信", "無線", "電話", "モノローグ",
];
const HIDDEN_EN: &[&str] = &[
    "unknown", "voice", "stranger", "someone", "man", "woman", "boy", "girl", "old man",
    "old woman", "young man", "young woman", "figure", "shadow", "announcement", "announcer",
    "radio", "phone", "intercom", "speaker", "unknown voice", "mysterious voice", "mystery",
];

/// A plate that says nobody in particular is speaking: "???", "？？？",
/// "謎の男", "声", "Unknown", "Mysterious Girl"… Such lines are never cast
/// as their own character (see identity.rs).
pub fn is_unknown_plate(plate: &str) -> bool {
    let s: String = plate.nfkc().map(|(c, _)| c).collect();
    let t = s.trim().trim_matches(|c: char| !c.is_alphanumeric() && c != '?' && c != '？').trim();
    if t.chars().all(|c| !c.is_alphanumeric()) {
        return true;
    }
    let key = plate_key(t);
    if key.is_empty() || key.chars().all(|c| c == 'x') {
        return true;
    }
    if crate::ocr::has_japanese(&key) {
        return HIDDEN_JA.contains(&key.as_str()) || key.starts_with("謎の") || key.starts_with('謎');
    }
    let low = t.to_lowercase();
    let low = low.trim_start_matches("the ").trim();
    HIDDEN_EN.contains(&low)
        || ["mysterious ", "unknown ", "strange ", "hooded ", "masked "].iter().any(|p| low.starts_with(p))
}

/// How the character for a plate was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    /// The plate key is a character key.
    Key,
    /// One of a character's other names.
    Alias,
    /// A character from a file keyed by romanized names, found by the
    /// plate's display name (and moved to its plate key).
    Legacy,
    /// An OCR misreading of a known plate (now an alias).
    Misread,
}

/// The character key `name` resolves to: a character key, a plate whose
/// key is one, an alias, or a character's (romanized) name — a manual
/// entry first. None for unknown names and "???".
pub fn resolve(file: &CastFile, name: &str) -> Option<String> {
    if file.characters.contains_key(name) {
        return Some(name.to_string());
    }
    let key = plate_key(name);
    if key.is_empty() {
        return None;
    }
    if file.characters.contains_key(&key) {
        return Some(key);
    }
    if let Some(to) = file.aliases.get(&key).filter(|to| file.characters.contains_key(*to)) {
        return Some(to.clone());
    }
    by_name(file, name).map(|(k, _)| k.clone())
}

/// A character whose key (files from before plate keys) or display name
/// is `name` spelled differently (case, punctuation), a manual one first.
fn by_name<'a>(file: &'a CastFile, name: &str) -> Option<(&'a String, &'a CastEntry)> {
    let want = name_key(name);
    if want.is_empty() {
        return None;
    }
    let mut hits = file
        .characters
        .iter()
        .filter(|(k, e)| (e.name.is_empty() && name_key(k) == want) || (!e.name.is_empty() && name_key(&e.name) == want));
    let first = hits.next()?;
    if first.1.manual {
        return Some(first);
    }
    Some(hits.find(|(_, e)| e.manual).unwrap_or(first))
}

/// The character for a name plate (`plate`: its source text; `display`:
/// its romanization): `resolve`'s answer by plate key or alias; else a
/// character of a file from before plate keys, found by `display`, which
/// moves to the plate key (its old key becomes an alias); else a known
/// plate one OCR misreading away (`near_duplicate`), recorded as an
/// alias. None: a name not seen before. Never for "???"-type plates.
pub fn identify(file: &mut CastFile, plate: &str, display: Option<&str>) -> Option<(String, Found)> {
    let key = plate_key(plate);
    if key.is_empty() || is_unknown_plate(plate) {
        return None;
    }
    if file.characters.contains_key(&key) {
        return Some((key, Found::Key));
    }
    if let Some(to) = file.aliases.get(&key).filter(|to| file.characters.contains_key(*to)) {
        return Some((to.clone(), Found::Alias));
    }
    // A file from before plate keys: its entries are keyed by the name
    // the translator gave the plate.
    let legacy = [display.unwrap_or(""), plate]
        .into_iter()
        .filter(|n| !name_key(n).is_empty())
        .find_map(|n| {
            let want = name_key(n);
            let mut hits = file.characters.iter().filter(|(k, e)| e.name.is_empty() && name_key(k) == want);
            let first = hits.next()?;
            Some(if first.1.manual { first } else { hits.find(|(_, e)| e.manual).unwrap_or(first) }.0.clone())
        });
    if let Some(old) = legacy {
        let Some(mut entry) = file.characters.remove(&old) else { return None };
        entry.name = clean_name(display.unwrap_or(&old));
        file.characters.insert(key.clone(), entry);
        for to in file.aliases.values_mut().filter(|to| **to == old) {
            *to = key.clone();
        }
        let old_key = plate_key(&old);
        if !old_key.is_empty() && old_key != key {
            file.aliases.insert(old_key, key.clone());
        }
        return Some((key, Found::Legacy));
    }
    // OCR noise: one confusable character away from exactly one known name.
    let mut near = file
        .characters
        .iter()
        .filter(|(_, e)| !e.name.is_empty())
        .map(|(k, _)| (k, k))
        .chain(file.aliases.iter())
        .filter(|(name, _)| near_duplicate(name, &key))
        .map(|(_, to)| to.clone())
        .collect::<Vec<_>>();
    near.sort();
    near.dedup();
    match near.as_slice() {
        [to] if file.characters.contains_key(to) => {
            let to = to.clone();
            file.aliases.insert(key, to.clone());
            Some((to, Found::Misread))
        }
        _ => None,
    }
}

/// A new character under its plate key (an auto entry without a voice
/// yet; `settle` picks one). Past MAX_CHARACTERS, the least-seen auto
/// entry goes first.
pub fn add_character(file: &mut CastFile, key: &str, display: &str) {
    if file.characters.contains_key(key) || key.is_empty() {
        return;
    }
    make_room(file);
    file.aliases.remove(key);
    file.characters.insert(
        key.to_string(),
        CastEntry { name: clean_name(display), ..Default::default() },
    );
}

/// Record `alias` (a plate key) as another name of the character `key`.
pub fn add_alias(file: &mut CastFile, alias: &str, key: &str) -> bool {
    if alias.is_empty() || alias == key || file.characters.contains_key(alias) || !file.characters.contains_key(key) {
        return false;
    }
    file.aliases.insert(alias.to_string(), key.to_string());
    true
}

/// A character's other names (plate keys), sorted.
pub fn aliases_of<'a>(file: &'a CastFile, key: &str) -> Vec<&'a str> {
    file.aliases.iter().filter(|(_, to)| *to == key).map(|(a, _)| a.as_str()).collect()
}

/// Settings: `from` is the same character as `into`. Its key and other
/// names become aliases of `into`, which keeps its own voice (unless only
/// `from`'s was the user's pick); the larger line count stays.
pub fn merge(file: &mut CastFile, from: &str, into: &str) -> bool {
    if from == into || !file.characters.contains_key(into) {
        return false;
    }
    let Some(gone) = file.characters.remove(from) else { return false };
    for to in file.aliases.values_mut().filter(|to| *to == from) {
        *to = into.to_string();
    }
    let alias = if gone.name.is_empty() { plate_key(from) } else { from.to_string() };
    if !alias.is_empty() && alias != into {
        file.aliases.insert(alias, into.to_string());
    }
    if let Some(e) = file.characters.get_mut(into) {
        if gone.manual && !e.manual && !gone.voice_id.trim().is_empty() {
            e.voice_id = gone.voice_id.clone();
            e.manual = true;
        }
        e.lines_seen = e.lines_seen.max(gone.lines_seen);
    }
    true
}

/// Settings: `alias` is someone else after all. It becomes a character of
/// its own, without a voice: it's cast again when it next speaks.
pub fn unmerge(file: &mut CastFile, alias: &str) -> bool {
    if file.aliases.remove(alias).is_none() || file.characters.contains_key(alias) {
        return false;
    }
    file.characters.insert(alias.to_string(), CastEntry { name: alias.to_string(), ..Default::default() });
    true
}

/// Two plate keys that are one OCR misreading apart. Japanese: same
/// length, and either ≥3 characters with one differing, or every
/// difference a visually confusable pair (ー/一, 口/ロ, 鳥/島, ば/ぱ, ツ/シ…)
/// and no more than half of them. Latin: ≥5 letters, edit distance 1.
pub fn near_duplicate(a: &str, b: &str) -> bool {
    if a == b || a.is_empty() || b.is_empty() {
        return false;
    }
    let (ca, cb): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if crate::ocr::has_japanese(a) || crate::ocr::has_japanese(b) {
        if ca.len() != cb.len() || ca.len() < 2 {
            return false;
        }
        let diffs: Vec<(char, char)> = ca.iter().zip(&cb).filter(|(x, y)| x != y).map(|(x, y)| (*x, *y)).collect();
        if diffs.len() == 1 && ca.len() >= 3 {
            return true;
        }
        return diffs.len() * 2 <= ca.len() && diffs.iter().all(|&(x, y)| confusable(x, y));
    }
    ca.len().min(cb.len()) >= 5 && edit_distance(&ca, &cb) <= 1
}

/// Glyphs OCR mixes up: kana that differ only in dakuten/size/script, and
/// look-alike kanji and kana.
fn confusable(a: char, b: char) -> bool {
    if fold_kana(a) == fold_kana(b) {
        return true;
    }
    const GROUPS: &[&str] = &[
        "ー一—－-", "口ロ□", "力カ刀", "工エ", "夕タ", "二ニ", "八ハ", "卜ト", "へヘ", "りリ",
        "未末", "土士", "己已巳", "人入", "日曰", "千干", "大太犬", "王玉主", "白自", "目且", "本木",
        "休体", "天夭", "田由甲申", "氏民", "崎埼", "島鳥", "爪瓜", "問間門", "待持特", "シツ",
        "ソンリ", "クケ", "ヌス", "ワクウ", "チテ", "ノメ", "ミ三", "オ才", "ホ木", "ネ礻", "ト卜",
        "子孑", "了子", "犬尤", "母毋", "折析", "績積", "網綱", "陽揚場", "話活", "晴睛", "壁璧",
        "侍待", "微徴", "鳴嗚", "義儀", "郎朗", "也也", "己巳",
    ];
    GROUPS.iter().any(|g| g.contains(a) && g.contains(b))
}

/// Kana folded for OCR comparison: katakana → hiragana, small → full
/// size, dakuten/handakuten dropped.
fn fold_kana(c: char) -> char {
    let c = match c {
        '\u{30A1}'..='\u{30F6}' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
        _ => c,
    };
    let c = match c {
        'ぁ' => 'あ', 'ぃ' => 'い', 'ぅ' => 'う', 'ぇ' => 'え', 'ぉ' => 'お', 'っ' => 'つ',
        'ゃ' => 'や', 'ゅ' => 'ゆ', 'ょ' => 'よ', 'ゎ' => 'わ', 'ゕ' => 'か', 'ゖ' => 'け',
        _ => c,
    };
    // NFD splits a voiced kana into base + combining mark.
    std::iter::once(c).collect::<String>().nfd().map(|(c, _)| c).next().unwrap_or(c)
}

fn edit_distance(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != cb)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

// ---------------------------------------------------------------- voices

/// The voice for a line: the speaker's (a character key, alias or name;
/// see `resolve`), else the narrator's — the game's, else
/// `cfg.narrator_voice_id`, else a default narrator picked from `voices`
/// ("" if there are none).
pub fn voice_for(
    file: &CastFile,
    speaker: Option<&str>,
    cfg: &config::Dub,
    voices: &[VoiceInfo],
) -> String {
    let entry = speaker.and_then(|s| resolve(file, s)).and_then(|k| file.characters.get(&k));
    if let Some(e) = entry {
        if !e.voice_id.trim().is_empty() {
            return e.voice_id.trim().to_string();
        }
    }
    [file.narrator_voice_id.trim(), cfg.narrator_voice_id.trim()]
        .into_iter()
        .find(|id| !id.is_empty())
        .map(str::to_string)
        .or_else(|| default_narrator(voices))
        .unwrap_or_default()
}

/// Bring character `key`'s auto entry in line with the gender evidence
/// (`verdict`) and the LLM's age/tone (`traits`, may be blank), and give
/// it a voice: on first sight the best match for what's known so far;
/// after that the voice stays, except for ONE re-pick within the first
/// REPICK_LINES lines when the verdict becomes CONFIDENT and the voice's
/// gender doesn't match it (a flip, or a resolution of a blind pick).
/// Then it's locked. Picks prefer voices no other character of the game
/// uses and spare the narrator's; deterministic (ties broken by a hash of
/// key and voice id). Manual entries are never changed.
pub fn settle(file: &mut CastFile, key: &str, verdict: &Verdict, traits: &Traits, voices: &[VoiceInfo]) -> Option<Recast> {
    let narrator = Some(file.narrator_voice_id.trim())
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .or_else(|| default_narrator(voices))
        .unwrap_or_default();
    let uses = usage(file, key);
    let entry = file.characters.get_mut(key).filter(|e| !e.manual)?;
    let traits = norm_traits(traits.clone());
    let early = entry.lines_seen <= REPICK_LINES && !entry.repicked;
    // Newer LLM traits are better informed while the voice can still
    // change; after that they only fill blanks.
    let take = |old: &mut String, new: &str| {
        if !new.is_empty() && (early || old.trim().is_empty()) {
            *old = new.to_string();
        }
    };
    take(&mut entry.age, &traits.age);
    take(&mut entry.tone, &traits.tone);
    let gender = norm_gender(&verdict.gender);
    entry.gender = gender.to_string();
    entry.gender_confidence = if gender == "unknown" { 0.0 } else { verdict.confidence.clamp(0.0, 1.0) };
    let want = Traits { gender: gender.to_string(), age: entry.age.clone(), tone: entry.tone.clone() };
    if entry.voice_id.trim().is_empty() {
        entry.voice_id = pick(key, &want, voices, &uses, &narrator)?;
        return Some(Recast::First);
    }
    let sure = matches!(gender, "male" | "female") && verdict.confidence >= CONFIDENT;
    if !(early && sure) {
        return None;
    }
    // Only voices we know: a custom voice id's gender can't be judged.
    let current = voices.iter().find(|v| v.id.trim() == entry.voice_id.trim())?;
    if norm_gender(&current.gender) == gender {
        return None;
    }
    let id = pick(key, &want, voices, &uses, &narrator)?;
    entry.repicked = true;
    if id == entry.voice_id.trim() {
        return None;
    }
    entry.voice_id = id;
    Some(Recast::Repick)
}

/// How many other characters use each voice.
fn usage(file: &CastFile, except: &str) -> HashMap<String, u32> {
    let mut uses = HashMap::new();
    for (key, e) in &file.characters {
        let id = e.voice_id.trim();
        if !id.is_empty() && key != except {
            *uses.entry(id.to_string()).or_insert(0) += 1;
        }
    }
    uses
}

/// At the cap, drop the least-seen auto entry.
fn make_room(file: &mut CastFile) {
    if file.characters.len() < MAX_CHARACTERS {
        return;
    }
    let victim = file
        .characters
        .iter()
        .filter(|(_, e)| !e.manual)
        .min_by_key(|(k, e)| (e.lines_seen, (*k).clone()))
        .map(|(k, _)| k.clone());
    if let Some(k) = victim {
        file.characters.remove(&k);
        file.aliases.retain(|_, to| *to != k);
    }
}

fn pick(
    who: &str,
    traits: &Traits,
    voices: &[VoiceInfo],
    uses: &HashMap<String, u32>,
    narrator: &str,
) -> Option<String> {
    let mut seen = HashSet::new();
    let mut best: Option<(i32, u64, &str)> = None;
    for v in voices {
        let id = v.id.trim();
        if id.is_empty() || !seen.insert(id) {
            continue;
        }
        let mut score = fit(traits, v);
        let n = uses.get(id).copied().unwrap_or(0) as i32;
        if n > 0 {
            // Below a gender mismatch's cost, so a used voice of the
            // right gender still beats an unused one of the wrong one.
            score -= (50 + 10 * (n - 1)).min(120);
        }
        if id == narrator {
            score -= 110;
        }
        let tie = xxhash_rust::xxh3::xxh3_64(format!("{who}\0{id}").as_bytes());
        let better = match best {
            None => true,
            Some((s, t, i)) => score > s || (score == s && (tie, id) < (t, i)),
        };
        if better {
            best = Some((score, tie, id));
        }
    }
    best.map(|(_, _, id)| id.to_string())
}

/// How well a voice fits the traits (distinctness aside).
fn fit(t: &Traits, v: &VoiceInfo) -> i32 {
    let mut s = 0;
    let vg = norm_gender(&v.gender);
    s += match (t.gender.as_str(), vg) {
        ("male", "male") | ("female", "female") => 100,
        ("male" | "female", "neutral") => 20,
        ("male" | "female", "unknown") => 0,
        ("male" | "female", _) => -100,
        ("neutral", "neutral") => 60,
        (_, "neutral") => 15,
        _ => 0,
    };
    let rank = |a: &str| match a {
        "child" => Some(0u32),
        "young" => Some(1),
        "middle_aged" => Some(2),
        "old" => Some(3),
        _ => None,
    };
    if let (Some(a), Some(b)) = (rank(&t.age), rank(norm_age(&v.age))) {
        s += match a.abs_diff(b) {
            0 => 30,
            1 => 10,
            2 => -40,
            _ => -60,
        };
    }
    let vmask = tone_mask(&voice_words(v));
    let mut tmask = tone_mask(&words(&t.tone));
    if t.age == "old" {
        tmask |= 1 << WISE;
    }
    s += 12 * (tmask & vmask & !(1 << SPECIAL)).count_ones().min(2) as i32;
    if OPPOSITES
        .iter()
        .any(|&(a, b)| (tmask >> a & 1 == 1 && vmask >> b & 1 == 1) || (tmask >> b & 1 == 1 && vmask >> a & 1 == 1))
    {
        s -= 8;
    }
    // Children need childlike voices; adults must not get them.
    if vmask >> CUTE & 1 == 1 {
        match t.age.as_str() {
            "child" => s += 20,
            "middle_aged" | "old" => s -= 20,
            _ => {}
        }
    }
    if vmask >> SPECIAL & 1 == 1 {
        s -= 8;
    }
    if v.builtin {
        s += 3;
    }
    if plain_accent(&v.accent) {
        s += 2;
    }
    s
}

/// The narrator when nothing is configured: a voice described for
/// narration, else a calm/warm/deep adult one. Deterministic.
fn default_narrator(voices: &[VoiceInfo]) -> Option<String> {
    let mut best: Option<(i32, &str)> = None;
    for v in voices {
        let id = v.id.trim();
        if id.is_empty() {
            continue;
        }
        let w = voice_words(v);
        let mut s = 0;
        if w.iter().any(|w| {
            w.starts_with("narrat") || w.starts_with("storytell") || w.starts_with("documentar") || w == "audiobook"
        }) {
            s += 40;
        }
        let good = ["calm", "warm", "deep", "clear", "smooth", "articulate", "soothing", "measured",
            "pleasant", "confident", "mature", "well-rounded", "trustworthy", "orotund", "rich", "resonant"];
        s += 6 * w.iter().filter(|w| good.contains(&w.as_str())).count().min(3) as i32;
        if tone_mask(&w) & (1 << CUTE | 1 << 18 | 1 << 2) != 0 {
            s -= 15;
        }
        s += match norm_age(&v.age) {
            "middle_aged" => 10,
            "old" => 6,
            _ => 0,
        };
        if v.builtin {
            s += 3;
        }
        if plain_accent(&v.accent) {
            s += 3;
        }
        if best.is_none_or(|(bs, bid)| s > bs || (s == bs && id < bid)) {
            best = Some((s, id));
        }
    }
    best.map(|(_, id)| id.to_string())
}

fn plain_accent(accent: &str) -> bool {
    matches!(
        accent.trim().to_lowercase().as_str(),
        "" | "american" | "british" | "us" | "uk" | "english" | "standard" | "neutral" | "transatlantic"
    )
}

fn voice_words(v: &VoiceInfo) -> Vec<String> {
    words(&format!("{} {}", v.description, v.name))
}

/// Tone vocabulary in groups of near-synonyms; a voice's description and
/// a character's tone match when they share a group.
const TONE_GROUPS: &[&[&str]] = &[
    /* 0 calm */
    &["calm", "soothing", "relaxed", "mellow", "composed", "serene", "peaceful", "quiet", "measured",
        "steady", "collected", "gentle"],
    /* 1 soft */
    &["soft", "gentle", "tender", "breathy", "whisper", "whispery", "whispering", "sweet", "delicate",
        "soft-spoken", "kind", "light"],
    /* 2 energetic */
    &["energetic", "lively", "excited", "excitable", "enthusiastic", "hyper", "spirited", "peppy",
        "loud", "vibrant", "overhyped", "dynamic", "animated", "expressive", "intense"],
    /* 3 cheerful */
    &["cheerful", "happy", "friendly", "upbeat", "bubbly", "sunny", "pleasant", "jolly", "bright",
        "positive", "optimistic", "fun"],
    /* 4 deep */
    &["deep", "low", "resonant", "booming", "bass", "orotund", "rich", "baritone"],
    /* 5 authoritative */
    &["authoritative", "commanding", "stern", "strict", "confident", "assertive", "serious",
        "formal", "dignified", "regal", "noble", "firm", "strong", "bold", "professional"],
    /* 6 cold */
    &["cold", "aloof", "cool", "distant", "icy", "stoic", "detached", "emotionless", "flat",
        "monotone", "reserved", "blunt"],
    /* 7 gruff */
    &["gruff", "rough", "raspy", "gravelly", "husky", "harsh", "hoarse", "rugged", "tough",
        "grizzled", "coarse"],
    /* 8 shy */
    &["shy", "timid", "nervous", "meek", "hesitant", "anxious", "insecure", "awkward", "quiet",
        "soft-spoken"],
    /* 9 playful */
    &["playful", "mischievous", "teasing", "cheeky", "sly", "sassy", "witty", "quirky", "goofy",
        "silly"],
    /* 10 arrogant */
    &["arrogant", "haughty", "smug", "proud", "snobbish", "condescending", "cocky", "pompous"],
    /* 11 wise (old) */
    &["wise", "sage", "old", "elderly", "grandfatherly", "grandmotherly", "aged", "venerable",
        "mature", "seasoned", "veteran"],
    /* 12 cute (child) */
    &["cute", "childish", "childlike", "youthful", "innocent", "girly", "high-pitched", "squeaky",
        "kid", "child", "adorable", "naive"],
    /* 13 menacing */
    &["villainous", "menacing", "sinister", "dark", "evil", "threatening", "creepy", "ominous",
        "cruel", "cunning"],
    /* 14 casual */
    &["casual", "laid-back", "relaxed", "conversational", "easygoing", "natural", "chill", "lazy",
        "carefree"],
    /* 15 elegant */
    &["elegant", "refined", "polite", "graceful", "sophisticated", "posh", "classy", "proper",
        "ladylike", "gentlemanly", "seductive", "sultry", "sensual"],
    /* 16 sad */
    &["sad", "melancholic", "melancholy", "gloomy", "tired", "weary", "somber", "depressed",
        "lonely", "emotional"],
    /* 17 warm */
    &["warm", "kind", "caring", "motherly", "fatherly", "gentle", "friendly", "trustworthy",
        "comforting", "nurturing", "sincere"],
    /* 18 angry */
    &["angry", "hot-headed", "hotheaded", "aggressive", "fiery", "brash", "rowdy", "shouty", "loud",
        "rude", "hostile", "impatient"],
    /* 19 not character voices */
    &["asmr", "meditation", "meditative", "sleep", "news", "newsreader", "documentary", "announcer",
        "commercial", "advertisement", "audiobook", "narration", "narrator", "storyteller"],
];
const WISE: usize = 11;
const CUTE: usize = 12;
const SPECIAL: usize = 19;
/// Tone groups that clash (calm vs energetic, shy vs authoritative, …).
const OPPOSITES: &[(usize, usize)] =
    &[(0, 2), (1, 7), (8, 5), (6, 3), (12, 7), (12, 4), (0, 18), (8, 10), (17, 13), (17, 6)];

fn tone_mask(words: &[String]) -> u32 {
    let mut mask = 0;
    for w in words {
        for (i, group) in TONE_GROUPS.iter().enumerate() {
            if group.contains(&w.as_str()) {
                mask |= 1 << i;
            }
        }
    }
    mask
}

// ---------------------------------------------------------------- traits

const TRAITS_SYSTEM: &str = "\
You help cast English voice actors for characters in a Japanese video game. From the character's name and some of their recent lines, judge the character's gender, age group and usual speaking tone.
Hints (not rules):
- Given names ending in 子 -ko, 美 -mi, -ka, -na, -ne, -ri, -yo, -e are often female; 郎 -rō, 太 -ta, 介 -suke, -hei, -ji, -ya, -to, -o are often male.
- How others address them: くん -kun usually a boy or young man; ちゃん -chan a girl or child; さん -san / 様 -sama any adult; おじさん/おばさん middle-aged; おじいさん/おばあさん old.
- First-person pronoun: 俺 ore, 僕 boku, わし washi (old man) are male; あたし atashi, うち uchi are female; 私 watashi says little.
- Sentence endings: わ, のよ, かしら sound feminine; ぜ, ぞ, だな masculine; じゃ, のじゃ elderly.
- English cues: he/she, his/her, boy/girl, man/woman, sir/ma'am, Mr./Ms., brother/sister, mom/dad, grandpa/granny.
These cues may be in the Japanese source lines or only in the English translation. When the evidence is weak, say \"unknown\" for gender.
Answer with ONE line of compact JSON and nothing else:
{\"gender\":\"male|female|neutral|unknown\",\"age\":\"child|young|middle_aged|old\",\"tone\":\"one or two words\"}
age: child = under 13, young = teens and twenties, middle_aged = 30 to 59, old = 60 and over.
tone examples: calm, cheerful, energetic, shy, cold, gruff, soft, gentle, authoritative, playful, serious, arrogant.";

const PROMPT_LINES: usize = 8;
const PROMPT_LINE_CHARS: usize = 240;
const PROMPT_CHARS: usize = 1600;

/// (system, user) for `Translator::complete`: classify `speaker` from the
/// name and `lines` — their recent lines, oldest first, Japanese source
/// and/or English translation (a line may start with "Name:" for someone
/// else speaking around them). Ask for ~48 tokens; parse the reply with
/// `parse_traits`.
pub fn traits_prompt(speaker: &str, lines: &[String]) -> (String, String) {
    let name = clean_name(speaker);
    let mut picked: Vec<String> = Vec::new();
    let mut budget = PROMPT_CHARS;
    for line in lines.iter().rev() {
        let line = truncate(&flatten(line), PROMPT_LINE_CHARS);
        let n = line.chars().count();
        if line.is_empty() {
            continue;
        }
        if picked.len() >= PROMPT_LINES || n > budget {
            break;
        }
        budget -= n;
        picked.push(line);
    }
    picked.reverse();
    let mut user = format!("Character: {name}\n");
    if picked.is_empty() {
        user.push_str("No lines yet: judge from the name alone (gender \"unknown\" if unsure).\n");
    } else {
        user.push_str(&format!("Recent lines by {name}, oldest first:\n"));
        for (i, l) in picked.iter().enumerate() {
            user.push_str(&format!("{}. {l}\n", i + 1));
        }
    }
    user.push_str("JSON:");
    (TRAITS_SYSTEM.to_string(), user)
}

/// One prompt line: control characters and line breaks flattened.
fn flatten(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Traits from the model's reply: a JSON object anywhere (code fences,
/// chatter and <think> blocks are fine), else `key: value` lines, else
/// bare words ("Female, teen, cheerful"). Synonyms map onto the fixed
/// vocabulary ("teen" → young, "elderly" → old, "girl" → female, ages in
/// years). None when nothing usable is there.
pub fn parse_traits(output: &str) -> Option<Traits> {
    let text = match output.rfind("</think>") {
        Some(i) => &output[i + "</think>".len()..],
        None => output,
    };
    let mut gender: Option<&'static str> = None;
    let mut age: Option<&'static str> = None;
    let mut tone: Option<String> = None;
    for obj in json_objects(text) {
        let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(obj) else {
            continue;
        };
        for (k, v) in &map {
            let value = match v {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Number(n) => n.to_string(),
                serde_json::Value::Array(a) => {
                    a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(" ")
                }
                _ => continue,
            };
            match field_of(&k.trim().to_ascii_lowercase()) {
                Some(Field::Gender) if gender.is_none() => gender = Some(norm_gender(&value)),
                Some(Field::Age) if age.is_none() => age = Some(norm_age(&value)).filter(|a| !a.is_empty()),
                Some(Field::Tone) if tone.is_none() => tone = Some(norm_tone(&value)),
                _ => {}
            }
        }
        if gender.is_some() || age.is_some() || tone.is_some() {
            break;
        }
    }
    if gender.is_none() {
        gender = scan_value(text, GENDER_KEYS).map(norm_gender);
    }
    if age.is_none() {
        age = scan_value(text, AGE_KEYS).map(norm_age).filter(|a| !a.is_empty());
    }
    if tone.is_none() {
        tone = scan_value(text, TONE_KEYS).map(norm_tone);
    }
    if gender.is_none() && age.is_none() && tone.is_none() {
        (gender, age, tone) = bare_traits(text);
    }
    if gender.is_none() && age.is_none() && tone.as_deref().is_none_or(str::is_empty) {
        return None;
    }
    Some(Traits {
        gender: gender.unwrap_or("unknown").to_string(),
        age: age.unwrap_or("").to_string(),
        tone: tone.unwrap_or_default(),
    })
}

enum Field {
    Gender,
    Age,
    Tone,
}

const GENDER_KEYS: &[&str] = &["gender", "sex"];
const AGE_KEYS: &[&str] = &["age_group", "age group", "age_bucket", "age_range", "agegroup", "age"];
const TONE_KEYS: &[&str] = &[
    "tone", "voice_tone", "speaking_style", "speech_style", "manner", "personality", "demeanor",
    "style", "voice", "attitude",
];

fn field_of(key: &str) -> Option<Field> {
    if GENDER_KEYS.contains(&key) {
        Some(Field::Gender)
    } else if AGE_KEYS.contains(&key) {
        Some(Field::Age)
    } else if TONE_KEYS.contains(&key) {
        Some(Field::Tone)
    } else {
        None
    }
}

/// Balanced `{…}` spans (quote-aware), in order.
pub(crate) fn json_objects(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0;
    while let Some(off) = text[start..].find('{') {
        let open = start + off;
        let (mut depth, mut in_str, mut esc) = (0usize, false, false);
        let mut close = None;
        for (i, &b) in bytes.iter().enumerate().skip(open) {
            if in_str {
                match b {
                    _ if esc => esc = false,
                    b'\\' => esc = true,
                    b'"' => in_str = false,
                    _ => {}
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        match close {
            Some(c) => {
                out.push(&text[open..=c]);
                start = c + 1;
            }
            None => break,
        }
    }
    out
}

/// The value after `key` in `key: value`, `"key": "value"`, `key = value`,
/// `'key': 'value'` or `**Key**: value`, for the first key found.
fn scan_value<'a>(text: &'a str, keys: &[&str]) -> Option<&'a str> {
    // ASCII lowercasing keeps byte offsets.
    let lower = text.to_ascii_lowercase();
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    for key in keys {
        let mut from = 0;
        while let Some(pos) = lower[from..].find(key) {
            let start = from + pos;
            let end = start + key.len();
            from = end;
            if (start > 0 && word(lower.as_bytes()[start - 1]))
                || lower.as_bytes().get(end).is_some_and(|&b| word(b))
            {
                continue;
            }
            let rest = text[end..].trim_start_matches(['"', '\'', '`', '*', ' ', '\t']);
            let Some(rest) = rest.strip_prefix([':', '=', '：']) else {
                continue;
            };
            let rest = rest.trim_start_matches([' ', '\t', '*']);
            let value = match rest.strip_prefix(['"', '\'', '“', '‘', '`']) {
                Some(r) => r.split(['"', '\'', '”', '’', '`', '\n']).next(),
                None => rest.split([',', '}', ']', '\n', ';', '|']).next(),
            };
            let value = value.unwrap_or("").trim().trim_end_matches(['.', ',', '*']).trim();
            if !value.is_empty() {
                return Some(value);
            }
        }
    }
    None
}

/// Last resort: gender/age/tone words anywhere in free text.
fn bare_traits(text: &str) -> (Option<&'static str>, Option<&'static str>, Option<String>) {
    let ws: Vec<String> = words(text).into_iter().filter(|w| w.chars().count() >= 2).collect();
    let genders: HashSet<&str> = ws
        .iter()
        .filter_map(|w| gender_word(w))
        .filter(|g| *g != "unknown")
        .collect();
    let gender = match genders.len() {
        0 => None,
        1 => genders.into_iter().next(),
        _ => Some("unknown"),
    };
    let age = ws.iter().find_map(|w| age_word(w));
    let tone = ws
        .iter()
        .find(|w| {
            gender_word(w).is_none()
                && age_word(w).is_none()
                && tone_mask(std::slice::from_ref(*w)) & !(1 << SPECIAL) != 0
        })
        .cloned();
    (gender, age, tone)
}

fn norm_traits(t: Traits) -> Traits {
    Traits { gender: norm_gender(&t.gender).to_string(), age: norm_age(&t.age).to_string(), tone: norm_tone(&t.tone) }
}

/// "male" | "female" | "neutral" | "unknown". Conflicting words ("male
/// or female") are unknown.
fn norm_gender(s: &str) -> &'static str {
    let t = s.trim().to_lowercase();
    if t == "n/a" {
        return "unknown";
    }
    let found: HashSet<&str> = words(&t)
        .iter()
        .filter_map(|w| gender_word(w))
        .filter(|g| *g != "unknown")
        .collect();
    if found.len() == 1 { found.into_iter().next().unwrap_or("unknown") } else { "unknown" }
}

fn gender_word(w: &str) -> Option<&'static str> {
    Some(match w {
        "female" | "f" | "woman" | "women" | "girl" | "girls" | "lady" | "feminine" | "she" | "her"
        | "gal" | "heroine" | "mother" | "mom" | "sister" | "daughter" | "wife" | "queen"
        | "princess" | "grandmother" | "grandma" | "granny" | "aunt" | "女" | "女性" | "女の子"
        | "少女" => "female",
        "male" | "m" | "man" | "men" | "boy" | "boys" | "guy" | "masculine" | "he" | "him"
        | "gentleman" | "father" | "dad" | "brother" | "son" | "husband" | "king" | "prince"
        | "grandfather" | "grandpa" | "uncle" | "男" | "男性" | "男の子" | "少年" => "male",
        "neutral" | "nonbinary" | "non-binary" | "androgynous" | "genderless" | "agender"
        | "other" | "robot" | "machine" => "neutral",
        "unknown" | "unclear" | "uncertain" | "unsure" | "ambiguous" | "undetermined" | "none"
        | "null" | "unspecified" => "unknown",
        _ => return None,
    })
}

/// "child" | "young" | "middle_aged" | "old" | "".
fn norm_age(s: &str) -> &'static str {
    let t = s
        .trim()
        .to_lowercase()
        .replace("middle aged", "middle_aged")
        .replace("young adult", "young")
        .replace("high school", "teen")
        .replace("middle school", "teen")
        .replace("elementary school", "child");
    let ws = words(&t);
    if let Some(a) = ws.iter().find_map(|w| age_word(w)) {
        return a;
    }
    // "16", "around 30", "20s".
    let digits: String = t
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(char::is_ascii_digit)
        .collect();
    match digits.parse::<u32>() {
        Ok(n) if n < 13 => "child",
        Ok(n) if n < 30 => "young",
        Ok(n) if n < 60 => "middle_aged",
        Ok(n) if n <= 130 => "old",
        _ => "",
    }
}

fn age_word(w: &str) -> Option<&'static str> {
    Some(match w {
        "child" | "children" | "kid" | "kids" | "little" | "toddler" | "infant" | "baby"
        | "preteen" | "elementary" | "childlike" | "子供" | "子ども" | "幼女" | "幼児" => "child",
        "young" | "teen" | "teens" | "teenage" | "teenaged" | "teenager" | "adolescent" | "youth"
        | "youthful" | "student" | "college" | "twenties" | "young_adult" | "young-adult"
        | "girl" | "boy" | "若い" | "若者" | "少年" | "少女" | "青年" => "young",
        "middle_aged" | "middle-aged" | "middle" | "middle-age" | "midlife" | "mature" | "adult"
        | "thirties" | "forties" | "fifties" | "中年" | "大人" => "middle_aged",
        "old" | "elderly" | "elder" | "senior" | "aged" | "older" | "ancient" | "geriatric"
        | "old_aged" | "old-aged" | "sixties" | "seventies" | "eighties" | "grandfather"
        | "grandmother" | "grandpa" | "grandma" | "granny" | "老人" | "高齢" | "老婆" => "old",
        _ => return None,
    })
}

/// Up to two lowercase descriptive words ("Calm and gentle." → "calm
/// gentle"); "" for unknown/none.
fn norm_tone(s: &str) -> String {
    const SKIP: &[&str] = &[
        "and", "or", "but", "a", "an", "the", "very", "quite", "somewhat", "slightly", "rather",
        "bit", "little", "tone", "voice", "speaking", "speech", "manner", "style", "sounding",
        "mostly", "usually", "often", "generally", "is", "with", "of", "character", "overall",
        "kind", "sort", "unknown", "none", "null", "unclear", "n", "na",
    ];
    let kept: Vec<String> = words(&s.replace('_', " "))
        .into_iter()
        .filter(|w| !SKIP.contains(&w.as_str()) && w.chars().any(char::is_alphabetic))
        .take(2)
        .collect();
    truncate(&kept.join(" "), 32)
}

/// Lowercase words: runs of letters/digits with inner - _ ' kept
/// ("middle_aged", "well-rounded").
fn words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || matches!(c, '-' | '_' | '\'')))
        .map(|w| w.trim_matches(['-', '_', '\'']))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

// ---------------------------------------------------------------- English games

/// Whole-box UI labels of English games (and legend words when a whole
/// button row was read as one box).
const EN_UI: &[&str] = &[
    "save", "load", "auto", "skip", "log", "backlog", "menu", "options", "option", "config",
    "settings", "setting", "system", "title", "quick save", "quick load", "qsave", "qload",
    "q.save", "q.load", "q save", "q load", "q.s", "q.l", "hide", "close", "back", "exit", "quit",
    "voice", "history", "help", "next", "ok", "cancel", "yes", "no", "fast forward",
    "fast-forward", "ff", "prefs", "preferences", "rollback", "autoplay", "auto-play", "auto mode",
    "skip mode", "main menu", "return", "continue", "new game", "gallery", "extras", "extra",
    "music", "replay", "screenshot", "window", "text", "hide ui", "ui", "more", "page", "prev",
    "previous",
];
const EN_LEGEND_EXTRA: &[&str] = &["quick", "q", "mode", "&", "screen", "game", "main", "fast", "forward"];

/// Single words / headings that look like names but aren't speakers.
const NOT_NAMES: &[&str] = &[
    "chapter", "prologue", "epilogue", "interlude", "intermission", "scene", "part", "act", "day",
    "morning", "noon", "afternoon", "evening", "night", "the end", "end", "fin", "oh", "ah", "eh",
    "uh", "um", "umm", "hmm", "huh", "hm", "well", "what", "why", "wait", "hey", "hi", "hello",
    "thanks", "sorry", "please", "right", "sure", "good", "fine", "really", "whoa", "wow", "ugh",
    "okay", "tutorial", "note", "hint", "tip", "warning", "info", "notice", "objective", "quest",
    "location", "time", "date", "he", "she", "they", "it", "we", "i", "you", "his", "her", "their",
    "someone", "everyone", "nobody", "the", "a", "an", "this", "that", "and", "but", "so", "then",
];
/// Plates that mean "no particular character": narration voice.
const NARRATION_PLATES: &[&str] = &["narrator", "narration", "monologue", "system"];
const NAME_CONNECTORS: &[&str] = &["of", "the", "de", "van", "von", "da", "del", "la", "le", "du", "di", "no"];
const SAID: &[&str] = &[
    "said", "says", "asked", "asks", "replied", "replies", "answered", "answers", "shouted",
    "shouts", "yelled", "yells", "cried", "cries", "whispered", "whispers", "muttered", "mutters",
    "murmured", "murmurs", "called", "calls", "added", "adds", "continued", "exclaimed", "sighed",
    "laughed", "snapped", "growled", "explained", "insisted", "admitted", "began", "protested",
    "mumbled", "stammered", "declared", "remarked", "retorted", "teased", "chuckled", "grumbled",
    "pleaded", "demanded", "announced", "whimpered", "screamed", "hissed", "breathed",
];
const BRACKETS: &[char] = &[
    '【', '】', '[', ']', '［', '］', '<', '>', '《', '》', '〈', '〉', '(', ')', '（', '）', '「',
    '」', '『', '』', '"', '“', '”', '*', '~',
];
const QUOTES: &[char] = &['"', '“', '”'];

#[derive(Debug, PartialEq)]
enum EnKind {
    Ui,
    /// A name-shaped box ("???": a hidden speaker; "": "Narrator").
    Name(String),
    Dialogue,
    Stray,
}

/// English games: the speaker and the dialogue boxes to read, in order.
/// Speaker from a name plate (1–3 capitalised words just above or left of
/// a dialogue box), else a "Name: text" / "[Name] text" / "NAME — text"
/// prefix (the last one on an NVL page; its line and what follows are
/// read), else quote attribution (`"Hi," said Alice.`). Excluded: the
/// plate, UI labels (Save/Load/Auto/Skip/Log/Menu/Options…), headings and
/// stray single words. Read the text with `en_dialogue_text`, which drops
/// the "Name:" prefix. All-caps names come back title-cased.
#[cfg(test)]
pub fn speaker_from_en_boxes(boxes: &[OcrBox]) -> (Option<String>, Vec<usize>) {
    let (plate, dialogue) = en_plate(boxes);
    (plate.filter(|p| !is_unknown_plate(p)), dialogue)
}

/// `speaker_from_en_boxes`, but a hidden speaker's plate ("???", "Unknown
/// Voice") comes back as shown instead of None. None: narration.
pub fn en_plate(boxes: &[OcrBox]) -> (Option<String>, Vec<usize>) {
    let kinds: Vec<EnKind> = boxes.iter().map(|b| en_kind(&b.text)).collect();
    let dialogue: Vec<usize> = (0..boxes.len()).filter(|&i| kinds[i] == EnKind::Dialogue).collect();
    // A name plate; the nearest one when several qualify, none on a tie.
    let mut plates: Vec<(i64, usize)> = kinds
        .iter()
        .enumerate()
        .filter(|(_, k)| matches!(k, EnKind::Name(_)))
        .filter_map(|(p, _)| {
            dialogue
                .iter()
                .filter(|&&d| labels(&boxes[p], &boxes[d]))
                .map(|&d| plate_gap(&boxes[p], &boxes[d]))
                .min()
                .map(|gap| (gap, p))
        })
        .collect();
    plates.sort_unstable();
    let plate = match plates.as_slice() {
        [] => None,
        [one] => Some(one.1),
        [a, b, ..] => (a.0 < b.0).then_some(a.1),
    };
    if let Some(p) = plate {
        let speaker = match &kinds[p] {
            EnKind::Name(n) if !n.is_empty() => Some(n.clone()),
            _ => None,
        };
        return (speaker, dialogue);
    }
    let prefixed = dialogue
        .iter()
        .enumerate()
        .filter_map(|(at, &i)| split_prefix(&boxes[i].text).map(|(name, _)| (at, name)))
        .last();
    if let Some((at, name)) = prefixed {
        return ((!name.is_empty()).then_some(name), dialogue[at..].to_vec());
    }
    let speaker = dialogue.iter().find_map(|&i| attributed_speaker(&boxes[i].text));
    (speaker, dialogue)
}

/// The text to speak for `speaker_from_en_boxes`' result: the boxes
/// joined with spaces, without a "Name:" prefix; for attributed quotes
/// (`"Hi," said Alice.`) only the quoted words.
pub fn en_dialogue_text(boxes: &[OcrBox], indices: &[usize], speaker: Option<&str>) -> String {
    let want = speaker.map(name_key);
    let mut parts: Vec<String> = Vec::new();
    for b in indices.iter().filter_map(|&i| boxes.get(i)) {
        let mut t = b.text.trim();
        if let Some((name, off)) = split_prefix(t) {
            if name.is_empty() || is_unknown_plate(&name) || Some(name_key(&name)) == want {
                t = t[off..].trim();
            }
        }
        let attributed = want.as_ref().is_some_and(|w| {
            attributed_speaker(t).is_some_and(|n| &name_key(&n) == w)
        });
        let text = if attributed { quoted_parts(t) } else { t.to_string() };
        if !text.is_empty() {
            parts.push(text);
        }
    }
    parts.join(" ")
}

fn en_kind(text: &str) -> EnKind {
    let t = text.trim();
    if is_en_ui(t) {
        EnKind::Ui
    } else if let Some(name) = plate_name(t) {
        EnKind::Name(name)
    } else if is_en_dialogue(t) {
        EnKind::Dialogue
    } else {
        EnKind::Stray
    }
}

fn is_en_ui(t: &str) -> bool {
    // Sentence punctuation makes it a line ("Yes." / "No!").
    if t.ends_with(['.', '!', '?', '…', '"', '”']) || t.contains(['!', '?', '"', '“', '”', '…']) {
        return false;
    }
    let low = t.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
    if EN_UI.contains(&low.as_str()) {
        return true;
    }
    let toks: Vec<&str> = low
        .split(|c: char| c.is_whitespace() || matches!(c, '|' | '/' | '·' | '•'))
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '&'))
        .filter(|w| !w.is_empty())
        .collect();
    toks.len() >= 2
        && toks.iter().any(|w| EN_UI.contains(w))
        && toks.iter().all(|w| EN_UI.contains(w) || EN_LEGEND_EXTRA.contains(w))
}

/// The speaker name a name-plate-shaped box holds: 1–3 capitalised words
/// (connectors like "of"/"van" allowed between), letters and - ' . only,
/// optional brackets or trailing colon. "???" for a hidden speaker, ""
/// for "Narrator".
fn plate_name(t: &str) -> Option<String> {
    let inner = t
        .trim()
        .trim_matches(BRACKETS)
        .trim()
        .trim_end_matches([':', '：'])
        .trim()
        .trim_matches(BRACKETS)
        .trim();
    if inner.chars().count() >= 2 && inner.chars().all(|c| c == '?' || c == '？') {
        return Some("???".to_string());
    }
    if inner.is_empty() || inner.chars().count() > 32 {
        return None;
    }
    if !inner.chars().all(|c| c.is_alphabetic() || matches!(c, ' ' | '-' | '\'' | '’' | '.')) {
        return None;
    }
    if inner.chars().filter(|c| c.is_alphabetic()).count() < 2 {
        return None;
    }
    let ws: Vec<&str> = inner.split_whitespace().collect();
    let names = ws.iter().filter(|w| !NAME_CONNECTORS.contains(&w.to_lowercase().as_str())).count();
    let capital = |w: &str| w.chars().find(|c| c.is_alphabetic()).is_some_and(char::is_uppercase);
    if !(1..=3).contains(&names)
        || ws.len() > 5
        || !capital(ws[0])
        || !ws.iter().all(|w| capital(*w) || NAME_CONNECTORS.contains(&w.to_lowercase().as_str()))
    {
        return None;
    }
    let low = inner.to_lowercase();
    if NARRATION_PLATES.contains(&low.as_str()) {
        return Some(String::new());
    }
    if NOT_NAMES.contains(&low.trim_end_matches('.')) || EN_UI.contains(&low.as_str()) {
        return None;
    }
    Some(pretty_name(inner))
}

/// ALL-CAPS words (3+ letters) title-cased: "ALICE" → "Alice",
/// "JEAN-LUC" → "Jean-Luc"; mixed case kept ("McCoy").
fn pretty_name(s: &str) -> String {
    s.split_whitespace()
        .map(|w| {
            let letters: Vec<char> = w.chars().filter(|c| c.is_alphabetic()).collect();
            if letters.len() < 3 || letters.iter().any(|c| c.is_lowercase()) {
                return w.to_string();
            }
            w.split('-')
                .map(|seg| {
                    let mut cs = seg.chars();
                    match cs.next() {
                        Some(f) => f.to_uppercase().chain(cs.flat_map(char::to_lowercase)).collect(),
                        None => String::new(),
                    }
                })
                .collect::<Vec<String>>()
                .join("-")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A spoken/narrated line: two or more words (not a short Title Case
/// heading like "Main Street"), or one word with sentence punctuation
/// ("Huh?") or quotes.
fn is_en_dialogue(t: &str) -> bool {
    if t.chars().filter(|c| c.is_alphabetic()).count() < 2 {
        return false;
    }
    let ws: Vec<&str> = t.split_whitespace().filter(|w| w.chars().any(char::is_alphabetic)).collect();
    let ends = t
        .trim_end_matches(['"', '”', '’', '\'', ')', '」', '』'])
        .ends_with(['.', '!', '?', '…', '~', ',', ';', '-', '—']);
    let quoted = t.starts_with(['"', '“', '‘', '\'', '(', '「', '『']);
    if ws.len() >= 2 {
        let heading = ws.len() <= 3
            && ws.iter().all(|w| w.chars().find(|c| c.is_alphabetic()).is_some_and(char::is_uppercase));
        return !heading || ends || quoted;
    }
    ends || quoted
}

/// `p` sits just above `d` (over its span) or just left of its first
/// line — where a name plate goes — and `d` isn't much narrower.
fn labels(p: &OcrBox, d: &OcrBox) -> bool {
    let (px, py, pw, ph) = (p.x as i64, p.y as i64, p.w as i64, p.h.max(1) as i64);
    let (dx, dy, dw) = (d.x as i64, d.y as i64, d.w as i64);
    let above_gap = dy - (py + ph);
    let above = (-ph / 2..=3 * ph).contains(&above_gap) && px < dx + dw && px + pw > dx - 4 * ph;
    let left_gap = dx - (px + pw);
    let left = (-ph / 2..=4 * ph).contains(&left_gap) && (py - dy).abs() <= ph;
    (above || left) && 2 * dw >= pw
}

fn plate_gap(p: &OcrBox, d: &OcrBox) -> i64 {
    let above = d.y as i64 - (p.y as i64 + p.h as i64);
    let left = d.x as i64 - (p.x as i64 + p.w as i64);
    above.abs().min(left.abs())
}

/// "Name: text", "[Name] text", "【Name】text", "NAME — text",
/// "Name \"text\"" → (name or "" for narration plates, byte offset of the
/// speech in `text`).
fn split_prefix(text: &str) -> Option<(String, usize)> {
    let s = text.trim_start();
    let speech = |rest: &str| -> Option<usize> {
        let r = rest.trim_start().trim_start_matches([':', '：']).trim_start();
        (r.chars().filter(|c| c.is_alphabetic()).count() >= 2).then(|| text.len() - r.len())
    };
    for (open, close) in [('[', ']'), ('【', '】'), ('<', '>'), ('［', '］'), ('《', '》')] {
        if let Some(rest) = s.strip_prefix(open) {
            let end = rest.find(close)?;
            let name = plate_name(&rest[..end])?;
            return Some((name, speech(&rest[end + close.len_utf8()..])?));
        }
    }
    let head: String = s.chars().take(40).collect();
    const SEPS: &[&str] = &[":", "：", " — ", " – ", " - ", " -- ", "\"", "“", "「"];
    let (pos, sep) = SEPS.iter().filter_map(|sep| head.find(sep).map(|p| (p, *sep))).min()?;
    if pos == 0 {
        return None;
    }
    let name = plate_name(&s[..pos])?;
    let rest = if sep.starts_with(['"', '“', '「']) { &s[pos..] } else { &s[pos + sep.len()..] };
    Some((name, speech(rest)?))
}

/// Narration naming a quote's speaker: `"…," said Alice.`, `"…" Alice
/// asked.`, `Alice said, "…"`. Pronouns don't count.
fn attributed_speaker(text: &str) -> Option<String> {
    let segs: Vec<&str> = text.split(QUOTES).collect();
    if segs.len() < 2 {
        return None;
    }
    let tokens = |s: &str| -> Vec<String> {
        s.split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '\'').to_string())
            .map(|w| w.trim_end_matches('.').to_string())
            .filter(|w| !w.is_empty())
            .collect()
    };
    let said = |w: &str| SAID.contains(&w.to_lowercase().as_str());
    // 1–2 capitalised words that aren't pronouns or sentence words.
    let name_at = |ws: &[String]| -> Option<String> {
        let mut parts = Vec::new();
        for w in ws.iter().take(2) {
            let low = w.to_lowercase();
            if said(w) || !w.starts_with(char::is_uppercase) || NOT_NAMES.contains(&low.as_str()) {
                break;
            }
            parts.push(w.as_str());
        }
        if parts.is_empty() {
            return None;
        }
        plate_name(&parts.join(" ")).filter(|n| !n.is_empty())
    };
    // Outside-quote text sits at even indices.
    for (i, seg) in segs.iter().enumerate().step_by(2) {
        let ws = tokens(seg);
        if ws.is_empty() {
            continue;
        }
        if i > 0 {
            // After a closing quote: "said Alice" / "Alice said".
            if said(&ws[0]) {
                if let Some(n) = name_at(&ws[1..]) {
                    return Some(n);
                }
            } else if let Some(n) = name_at(&ws) {
                let len = n.split_whitespace().count();
                if ws.get(len).is_some_and(|w| said(w)) {
                    return Some(n);
                }
            }
        }
        if i + 1 < segs.len() && ws.len() >= 2 && said(&ws[ws.len() - 1]) {
            // Before an opening quote: "Alice said, "…"" (nearest first).
            let verb = ws.len() - 1;
            for from in (verb.saturating_sub(2)..verb).rev() {
                if let Some(n) = name_at(&ws[from..ws.len() - 1]) {
                    if n.split_whitespace().count() == verb - from {
                        return Some(n);
                    }
                }
            }
        }
    }
    None
}

/// The quoted words of a line, joined; the line itself when unquoted.
fn quoted_parts(t: &str) -> String {
    let parts: Vec<&str> = t
        .split(QUOTES)
        .skip(1)
        .step_by(2)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() { t.to_string() } else { parts.join(" ") }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice(id: &str, gender: &str, age: &str, description: &str) -> VoiceInfo {
        VoiceInfo {
            id: id.into(),
            name: id.to_uppercase(),
            gender: gender.into(),
            age: age.into(),
            accent: "american".into(),
            description: description.into(),
            builtin: true,
        }
    }

    fn catalog() -> Vec<VoiceInfo> {
        vec![
            voice("f_young_soft", "female", "young", "soft, gentle"),
            voice("f_young_cheer", "female", "young", "upbeat, cheerful"),
            voice("f_mid_warm", "female", "middle_aged", "warm, confident"),
            voice("f_child", "female", "young", "childish, cute"),
            voice("m_young_calm", "male", "young", "calm"),
            voice("m_mid_deep", "male", "middle_aged", "deep, authoritative"),
            voice("m_old_raspy", "male", "old", "raspy, wise"),
            voice("n_mid_narr", "neutral", "middle_aged", "calm narration, audiobook"),
        ]
    }

    fn traits(g: &str, a: &str, t: &str) -> Traits {
        Traits { gender: g.into(), age: a.into(), tone: t.into() }
    }

    fn b(x: u32, y: u32, w: u32, h: u32, text: &str) -> OcrBox {
        OcrBox { x, y, w, h, text: text.into(), confidence: 0.9 }
    }

    #[test]
    fn game_key_slugs_and_hashes() {
        assert_eq!(game_key("Kanon.exe", "カノン"), "kanon");
        assert_eq!(game_key("steam_app_1234560", "Some Title"), "steam_app_1234560");
        let a = game_key("wine", "Game One");
        let b2 = game_key("wine", "Game Two");
        assert!(a.starts_with("wine-") && a.len() == "wine-".len() + 8, "{a}");
        assert_ne!(a, b2);
        assert_eq!(a, game_key("wine", " Game One "));
        assert!(!a.contains("game") && !a.contains("one"));
        for (class, base) in [
            ("steam_app_0", "steam_app_0-"),
            ("Game.exe", "game-"),
            ("RPG_RT.exe", "rpg_rt-"),
            ("org.libretro.RetroArch", "org-libretro-retroarch-"),
            ("pcsx2-qt", "pcsx2-qt-"),
            ("gamescope", "gamescope-"),
            ("mpv", "mpv-"),
            ("np2kai", "np2kai-"),
        ] {
            let k = game_key(class, "t");
            assert!(k.starts_with(base) && k.len() == base.len() + 8, "{class} → {k}");
        }
        assert_eq!(game_key("steam_app_01", "t"), "steam_app_01");
        assert_eq!(game_key("wine", ""), "wine");
        assert_eq!(game_key("", ""), "unknown");
        let jp1 = game_key("ゲーム一.exe", "x");
        let jp2 = game_key("ゲーム二.exe", "x");
        assert!(jp1.starts_with("app-") && jp1 != jp2, "{jp1} {jp2}");
        for k in [a, jp1, game_key("Weird / Name:*?", "")] {
            assert!(valid_key(&k), "{k}");
        }
        assert_eq!(pretty_key("steam_app_1234"), "Steam App 1234");
        assert_eq!(pretty_key("kanon"), "Kanon");
    }

    fn verdict(g: &str, c: f32) -> Verdict {
        Verdict { gender: g.into(), confidence: c }
    }

    /// A new character with these traits, its voice picked.
    fn cast_one(f: &mut CastFile, key: &str, t: Traits, voices: &[VoiceInfo]) -> String {
        add_character(f, key, key);
        let g = t.gender.clone();
        let conf = if g == "unknown" || g.is_empty() { 0.5 } else { 0.9 };
        settle(f, key, &verdict(&g, conf), &t, voices);
        voice_for(f, Some(key), &config::Dub::default(), voices)
    }

    #[test]
    fn settle_is_distinct_and_deterministic() {
        let voices = catalog();
        let run = |voices: &[VoiceInfo]| {
            let mut f = CastFile::default();
            let ids: Vec<String> = ["Aiko", "Bea", "Chie", "Dora"]
                .iter()
                .map(|n| cast_one(&mut f, n, traits("female", "young", ""), voices))
                .collect();
            (f, ids)
        };
        let (f, ids) = run(&voices);
        let distinct: HashSet<&String> = ids[..3].iter().collect();
        assert_eq!(distinct.len(), 3, "{ids:?}");
        for id in &ids {
            assert!(id.starts_with("f_"), "female got {id}");
        }
        // Same result across runs and regardless of catalog order.
        let mut rev = voices.clone();
        rev.reverse();
        assert_eq!(run(&rev).1, ids);
        assert!(!f.characters["Aiko"].manual);
        assert_eq!(f.characters["Aiko"].gender_confidence, 0.9);
    }

    #[test]
    fn settle_matches_traits_and_spares_narrator() {
        let voices = catalog();
        let mut f = CastFile::default();
        assert_eq!(cast_one(&mut f, "Genzo", traits("male", "old", "gruff"), &voices), "m_old_raspy");
        assert_eq!(cast_one(&mut f, "Boss", traits("male", "middle_aged", "stern"), &voices), "m_mid_deep");
        assert_eq!(cast_one(&mut f, "Mei", traits("female", "child", "cheerful"), &voices), "f_child");
        // The default narrator is the neutral narration voice; an unknown
        // character avoids it while others are free.
        assert_eq!(voice_for(&f, None, &config::Dub::default(), &voices), "n_mid_narr");
        assert_ne!(cast_one(&mut f, "Stranger", Traits::default(), &voices), "n_mid_narr");
        f.narrator_voice_id = "f_mid_warm".into();
        assert_ne!(cast_one(&mut f, "Ms Sato", traits("female", "middle_aged", "warm"), &voices), "f_mid_warm");
    }

    #[test]
    fn manual_entries_win_and_stay() {
        let voices = catalog();
        let mut f = CastFile::default();
        f.characters.insert(
            "Akiya".into(),
            CastEntry { voice_id: "custom".into(), manual: true, ..Default::default() },
        );
        assert_eq!(settle(&mut f, "Akiya", &verdict("female", 0.99), &traits("female", "old", ""), &voices), None);
        assert_eq!(f.characters["Akiya"].gender, "");
        assert_eq!(voice_for(&f, Some("akiya"), &config::Dub::default(), &voices), "custom");
        assert_eq!(voice_for(&f, Some("AKIYA:"), &config::Dub::default(), &voices), "custom");
    }

    #[test]
    fn one_repick_on_a_confident_flip_then_locked() {
        let voices = catalog();
        let mut f = CastFile::default();
        add_character(&mut f, "kaoru", "Kaoru");
        // First sight: a weak female lean.
        assert_eq!(settle(&mut f, "kaoru", &verdict("female", 0.7), &Traits::default(), &voices), Some(Recast::First));
        let first = f.characters["kaoru"].voice_id.clone();
        assert!(first.starts_with("f_"), "{first}");
        // Unsure evidence never re-picks.
        f.characters.get_mut("kaoru").unwrap().lines_seen = 3;
        assert_eq!(settle(&mut f, "kaoru", &verdict("male", 0.8), &Traits::default(), &voices), None);
        assert_eq!(f.characters["kaoru"].voice_id, first);
        // A confident flip early on: one re-pick.
        assert_eq!(
            settle(&mut f, "kaoru", &verdict("male", 0.9), &traits("", "young", "calm"), &voices),
            Some(Recast::Repick)
        );
        assert_eq!(f.characters["kaoru"].voice_id, "m_young_calm");
        assert!(f.characters["kaoru"].repicked);
        // Never again, even on another confident flip.
        assert_eq!(settle(&mut f, "kaoru", &verdict("female", 0.95), &Traits::default(), &voices), None);
        assert_eq!(f.characters["kaoru"].voice_id, "m_young_calm");
        assert_eq!(f.characters["kaoru"].gender, "female");
        // Too late: past REPICK_LINES the voice is locked.
        add_character(&mut f, "rin", "Rin");
        settle(&mut f, "rin", &verdict("unknown", 0.5), &Traits::default(), &voices);
        let blind = f.characters["rin"].voice_id.clone();
        f.characters.get_mut("rin").unwrap().lines_seen = REPICK_LINES + 1;
        assert_eq!(settle(&mut f, "rin", &verdict("male", 0.99), &Traits::default(), &voices), None);
        assert_eq!(f.characters["rin"].voice_id, blind);
    }

    #[test]
    fn plate_keys() {
        assert_eq!(plate_key("【 淳平 】"), "淳平");
        assert_eq!(plate_key("「セブン」："), "セブン");
        assert_eq!(plate_key("ｾﾌﾞﾝ"), "セブン");
        assert_eq!(plate_key("ジャン・リュック"), "ジャンリュック");
        assert_eq!(plate_key("一宮(イチミヤ)"), "一宮イチミヤ");
        assert_eq!(plate_key("Ｍｒ．　Ｔａｎａｋａ"), "tanaka");
        assert_eq!(plate_key("Mr. Tanaka"), "tanaka");
        assert_eq!(plate_key("AKIYA-kun"), "akiya");
        assert_eq!(plate_key("Akiya"), plate_key("akiya:"));
        assert_eq!(plate_key("Jean-Luc"), "jean luc");
        assert_eq!(plate_key("Prince"), "prince");
        assert_eq!(plate_key("Lady Grace"), "grace");
        assert_eq!(plate_key("???"), "");
        assert_eq!(plate_key("？？？"), "");
        for p in ["???", "？？？", "?", "…", "謎の男", "謎の声", "声", "少女", "Unknown", "Mysterious Girl", "The Stranger", "[???]"] {
            assert!(is_unknown_plate(p), "{p}");
        }
        for p in ["淳平", "岩男", "銀髪", "王子", "Alice", "Mr. Tanaka", "セブン", "鳥の巣"] {
            assert!(!is_unknown_plate(p), "{p}");
        }
    }

    #[test]
    fn misreads_are_near_duplicates() {
        // One kanji off in a 3-character name, a confusable pair in a
        // 2-character one, dakuten / small kana / script mix-ups.
        assert!(near_duplicate("獅子翁", "獅于翁"));
        assert!(near_duplicate("鳥の巣", "島の巣"));
        assert!(near_duplicate("セブン", "セプン"));
        assert!(near_duplicate("ニルス", "二ルス"));
        assert!(!near_duplicate("岩男", "岩田"));
        assert!(!near_duplicate("雪菜", "雪乃"));
        assert!(!near_duplicate("淳平", "淳平"));
        assert!(!near_duplicate("四葉", "四葉子"));
        assert!(near_duplicate("ロック", "口ック"));
        assert!(near_duplicate("tanaka", "tanaku"));
        assert!(near_duplicate("christina", "christine"));
        assert!(!near_duplicate("anna", "anne"));
    }

    #[test]
    fn identify_keys_aliases_legacy_and_misreads() {
        let voices = catalog();
        let mut f = CastFile::default();
        // A file from before plate keys: keyed by the romanization.
        f.characters.insert(
            "Akane".into(),
            CastEntry { voice_id: "f_young_soft".into(), gender: "female".into(), lines_seen: 4, ..Default::default() },
        );
        assert_eq!(identify(&mut f, "茜", Some("Akane")), Some(("茜".to_string(), Found::Legacy)));
        assert!(!f.characters.contains_key("Akane"));
        assert_eq!(f.characters["茜"].name, "Akane");
        assert_eq!(f.characters["茜"].voice_id, "f_young_soft");
        assert_eq!(f.aliases.get("akane").map(String::as_str), Some("茜"));
        // The old romanized key keeps working.
        assert_eq!(voice_for(&f, Some("Akane"), &config::Dub::default(), &voices), "f_young_soft");
        assert_eq!(identify(&mut f, "茜", Some("Akane-chan")), Some(("茜".to_string(), Found::Key)));
        // Renames are aliases.
        add_character(&mut f, "岩男", "Rock Man");
        assert!(add_alias(&mut f, "セブン", "岩男"));
        assert_eq!(identify(&mut f, "【セブン】", Some("Seven")), Some(("岩男".to_string(), Found::Alias)));
        assert_eq!(resolve(&f, "セブン").as_deref(), Some("岩男"));
        // An OCR misreading of a known name or alias.
        assert_eq!(identify(&mut f, "セプン", None), Some(("岩男".to_string(), Found::Misread)));
        assert_eq!(f.aliases.get("セプン").map(String::as_str), Some("岩男"));
        // New names and hidden speakers.
        assert_eq!(identify(&mut f, "鳥の巣", Some("Bird's Nest")), None);
        assert_eq!(identify(&mut f, "？？？", None), None);
        // Settings: merge and unmerge.
        add_character(&mut f, "サンタ", "Santa");
        add_character(&mut f, "銀髪", "Silver Hair");
        assert!(merge(&mut f, "サンタ", "銀髪"));
        assert_eq!(resolve(&f, "サンタ").as_deref(), Some("銀髪"));
        assert_eq!(aliases_of(&f, "銀髪"), vec!["サンタ"]);
        assert!(unmerge(&mut f, "サンタ"));
        assert_eq!(resolve(&f, "サンタ").as_deref(), Some("サンタ"));
        assert!(f.characters["サンタ"].voice_id.is_empty());
    }

    #[test]
    fn parse_traits_variants() {
        let t = parse_traits(r#"{"gender":"female","age":"young","tone":"cheerful"}"#).unwrap();
        assert_eq!((t.gender.as_str(), t.age.as_str(), t.tone.as_str()), ("female", "young", "cheerful"));
        let t = parse_traits("Sure!\n```json\n{\"gender\": \"Male\", \"age\": \"elderly\", \"tone\": \"Calm and gentle.\"}\n```\nHope it helps.").unwrap();
        assert_eq!((t.gender.as_str(), t.age.as_str(), t.tone.as_str()), ("male", "old", "calm gentle"));
        let t = parse_traits("<think>name ends in -ko</think>{'gender': 'girl', 'age': 'teen', 'tone': 'shy',}").unwrap();
        assert_eq!((t.gender.as_str(), t.age.as_str(), t.tone.as_str()), ("female", "young", "shy"));
        let t = parse_traits("Gender: woman\nAge: 35\nTone: authoritative").unwrap();
        assert_eq!((t.gender.as_str(), t.age.as_str(), t.tone.as_str()), ("female", "middle_aged", "authoritative"));
        let t = parse_traits("**Gender**: unknown\n**Age group**: child").unwrap();
        assert_eq!((t.gender.as_str(), t.age.as_str()), ("unknown", "child"));
        let t = parse_traits(r#"{"gender":"male or female","age":"middle-aged","tone":"unknown"}"#).unwrap();
        assert_eq!((t.gender.as_str(), t.age.as_str(), t.tone.as_str()), ("unknown", "middle_aged", ""));
        let t = parse_traits("Probably a young man, cheerful.").unwrap();
        assert_eq!((t.gender.as_str(), t.age.as_str(), t.tone.as_str()), ("male", "young", "cheerful"));
        let t = parse_traits(r#"{"sex": "F", "age": 8}"#).unwrap();
        assert_eq!((t.gender.as_str(), t.age.as_str()), ("female", "child"));
        assert!(parse_traits("").is_none());
        assert!(parse_traits("I cannot help with that.").is_none());
    }

    #[test]
    fn traits_prompt_shape() {
        let lines: Vec<String> = (0..20).map(|i| format!("line {i}\nmore")).collect();
        let (sys, user) = traits_prompt("Akiya", &lines);
        assert!(sys.contains("JSON") && sys.contains("middle_aged"));
        assert!(user.starts_with("Character: Akiya\n") && user.ends_with("JSON:"));
        assert!(user.contains("line 19 more") && !user.contains("line 11 "));
        let (_, user) = traits_prompt("Rin", &[]);
        assert!(user.contains("name alone"));
    }

    #[test]
    fn en_name_plate_above_and_left() {
        let boxes = vec![
            b(100, 500, 90, 30, "ALICE"),
            b(100, 540, 800, 70, "I told you not to open that door, didn't I?"),
            b(950, 650, 60, 20, "Save"),
            b(1020, 650, 60, 20, "Load"),
            b(1090, 650, 60, 20, "Auto"),
        ];
        assert_eq!(speaker_from_en_boxes(&boxes), (Some("Alice".into()), vec![1]));
        let boxes = vec![
            b(20, 540, 120, 30, "Mr. Tanaka"),
            b(160, 540, 700, 60, "Please sit down."),
            b(20, 20, 50, 20, "Kitchen"),
        ];
        assert_eq!(speaker_from_en_boxes(&boxes), (Some("Mr. Tanaka".into()), vec![1]));
        // "???" plate: excluded, nobody in particular.
        let boxes = vec![b(100, 500, 60, 30, "???"), b(100, 540, 800, 70, "Who goes there?")];
        assert_eq!(speaker_from_en_boxes(&boxes), (None, vec![1]));
    }

    #[test]
    fn en_prefixes_and_attribution() {
        let boxes = vec![b(100, 540, 800, 70, "Alice: Where were you last night?")];
        let (s, idx) = speaker_from_en_boxes(&boxes);
        assert_eq!((s.as_deref(), idx.as_slice()), (Some("Alice"), &[0][..]));
        assert_eq!(en_dialogue_text(&boxes, &idx, s.as_deref()), "Where were you last night?");
        for text in ["[Bob] Hey there.", "BOB — Hey there.", "Bob - Hey there.", "【Bob】Hey there."] {
            let boxes = vec![b(0, 0, 500, 40, text)];
            let (s, idx) = speaker_from_en_boxes(&boxes);
            assert_eq!(s.as_deref(), Some("Bob"), "{text}");
            assert_eq!(en_dialogue_text(&boxes, &idx, s.as_deref()), "Hey there.", "{text}");
        }
        // Not names: notes, times, pronoun narration.
        for text in ["Note: the shop closes at 9.", "12:30 - the bell rang.", "He said: go away."] {
            let boxes = vec![b(0, 0, 500, 40, text)];
            assert_eq!(speaker_from_en_boxes(&boxes).0, None, "{text}");
        }
        let boxes = vec![b(0, 0, 600, 40, "\"It's late,\" said Marie. \"Go home.\"")];
        let (s, idx) = speaker_from_en_boxes(&boxes);
        assert_eq!(s.as_deref(), Some("Marie"));
        assert_eq!(en_dialogue_text(&boxes, &idx, s.as_deref()), "It's late, Go home.");
        let boxes = vec![b(0, 0, 600, 40, "Ken shouted, \"Run!\"")];
        assert_eq!(speaker_from_en_boxes(&boxes).0.as_deref(), Some("Ken"));
        let boxes = vec![b(0, 0, 600, 40, "\"Fine,\" she said.")];
        assert_eq!(speaker_from_en_boxes(&boxes).0, None);
    }

    #[test]
    fn en_narration_ui_and_strays() {
        let boxes = vec![
            b(20, 20, 80, 20, "Chapter"),
            b(100, 540, 800, 70, "The rain had not stopped for three days."),
            b(900, 650, 300, 20, "Q.Save Q.Load Auto Skip Log"),
            b(400, 300, 40, 20, "x"),
            b(100, 620, 60, 25, "Huh?"),
            b(300, 20, 200, 20, "Main Street"),
        ];
        assert_eq!(speaker_from_en_boxes(&boxes), (None, vec![1, 4]));
        // A plate with no dialogue next to it is just a stray label.
        let boxes = vec![b(20, 20, 80, 20, "Alice"), b(100, 540, 800, 70, "Nobody answered.")];
        assert_eq!(speaker_from_en_boxes(&boxes), (None, vec![1]));
    }

    #[test]
    fn files_round_trip_and_tolerate_hand_edits() {
        let dir = std::env::temp_dir().join(format!("translate-cast-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("demo.toml");
        let mut f = CastFile::default();
        f.characters.insert(
            "Mr. Tanaka".into(),
            CastEntry { voice_id: "v1".into(), gender: "male".into(), lines_seen: 2, ..Default::default() },
        );
        write_file(&path, "demo_game", &f).unwrap();
        let back = read_file(&path);
        assert_eq!(back.display_name, "Demo Game");
        assert_eq!(back.characters["Mr. Tanaka"].voice_id, "v1");
        assert!(!back.characters["Mr. Tanaka"].manual);
        std::fs::write(
            &path,
            "display_name = \"Mine\"\nextra = 1\n[characters]\nRin = \"v9\"\n\
             [characters.Kaito]\nvoice_id = \"v2\"\nmanual = \"yes\"\nlines_seen = \"7\"\ngender = \"M\"\nfoo = [1]\n\
             [characters.Yui]\nvoice_id = \"v3\"\n",
        )
        .unwrap();
        let hand = read_file(&path);
        assert_eq!(hand.display_name, "Mine");
        assert!(hand.characters["Rin"].manual && hand.characters["Rin"].voice_id == "v9");
        let k = &hand.characters["Kaito"];
        assert!(k.manual && k.lines_seen == 7 && k.gender == "male");
        assert!(hand.characters["Yui"].manual);
        // Plate keys, display names, confidence and aliases round-trip;
        // dangling aliases are dropped, aliases by name are re-pointed.
        let mut f = CastFile::default();
        f.characters.insert(
            "岩男".into(),
            CastEntry { name: "Rock Man".into(), voice_id: "v7".into(), gender: "male".into(), gender_confidence: 0.912_345, ..Default::default() },
        );
        f.aliases.insert("セブン".into(), "岩男".into());
        write_file(&path, "demo_game", &f).unwrap();
        let back = read_file(&path);
        assert_eq!(back.characters["岩男"].name, "Rock Man");
        assert_eq!(back.characters["岩男"].gender_confidence, 0.91);
        assert_eq!(back.aliases.get("セブン").map(String::as_str), Some("岩男"));
        std::fs::write(
            &path,
            "[characters.\"岩男\"]\nname = \"Rock Man\"\nvoice_id = \"v7\"\ngender_confidence = \"85%\"\n\
             [aliases]\n\"【セブン】\" = \"Rock Man\"\nghost = \"nobody\"\n",
        )
        .unwrap();
        let hand = read_file(&path);
        assert_eq!(hand.characters["岩男"].gender_confidence, 0.85);
        assert_eq!(hand.aliases.get("セブン").map(String::as_str), Some("岩男"));
        assert!(!hand.aliases.contains_key("ghost"));
        std::fs::write(&path, "characters = [oops").unwrap();
        assert!(read_file(&path).characters.is_empty());
        assert!(dir.join("demo.toml.bak").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
