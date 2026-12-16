// Config from $XDG_CONFIG_HOME/translate/config.toml. Defaults written
// if missing. Unknown fields ignored, missing fields default.
// Colors as "#rrggbb" or "#rrggbbaa".

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub overlay: Overlay,
    pub render: Render,
    pub behavior: Behavior,
    pub ocr: Ocr,
    pub translation: Translation,
    pub audio: Audio,
    pub dub: Dub,
    pub decide: Decide,
    /// Global hotkeys (Windows). Not written while at its defaults, so
    /// Linux config files stay as they are.
    #[serde(skip_serializing_if = "Hotkeys::is_unset")]
    pub hotkeys: Hotkeys,
    /// Fixed JP → EN renderings (names, terms) the translator must use.
    /// Per profile, since profiles are whole config files. Takes priority
    /// over the learned in-memory name memory.
    pub glossary: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Overlay {
    /// Monitor the overlay opens on (e.g. "DP-3"); initial_x/initial_y are
    /// relative to it. Empty or not connected = the focused monitor.
    pub initial_output: String,
    pub initial_x: i32,
    pub initial_y: i32,
    pub initial_width: u32,
    pub initial_height: u32,
    pub border_width: f32,
    pub hit_border: u32,
    pub resize_edge: u32,
    pub border_active: HexColor,
    pub border_frame: HexColor,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Render {
    pub text_size: f32,
    pub text_color: HexColor,
    pub background_color: HexColor,
    pub border_color: HexColor,
    pub padding: u16,
    pub corner_radius: f32,
    /// Minimum pixel size for the rendered translation box. Source rects
    /// from OCR can be as small as ~17 px tall (small UI labels) which
    /// makes the translated English unreadable — clamp up to these.
    pub min_box_width: u32,
    pub min_box_height: u32,
    /// Auto-fit floor: text shrinks from its starting size down to this so
    /// the English fits its box.
    pub min_text_size: f32,
    /// "match": the English starts at the size of the game's own text
    /// (source line height × `match_scale`, within min_text_size..=
    /// max_text_size); "fixed": always at `text_size`. Subtitles (no game
    /// text to match) always use `text_size`.
    pub size_mode: String,
    pub match_scale: f32,
    pub max_text_size: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Behavior {
    /// 0 = manual hide only.
    pub auto_hide_secs: u32,
    /// "frame_only" | "active" | "hidden"
    pub default_mode: String,
    /// Dump every capture to /tmp/translate-capture.png.
    pub debug_dump_capture: bool,
    /// 0 = off. In Active mode, recapture every N ms.
    pub poll_interval_ms: u32,
    /// Hide translations and pause the pipeline while the captured game
    /// window isn't the focused window; resume when it is again.
    pub follow_focus: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Ocr {
    /// Drop boxes below this confidence (0..1).
    pub confidence_threshold: f32,
    /// MeikiOCR detector ONNX.
    pub det_model_path: String,
    /// MeikiOCR recognizer ONNX.
    pub rec_model_path: String,
    /// MeikiOCR vertical (tategaki) recognizer ONNX. Empty = disabled:
    /// vertical columns go through the horizontal recognizer.
    pub rec_vertical_model_path: String,
    /// Source language of the game text: "ja" (MeikiOCR + translation),
    /// "en" (English OCR, no translation — for dubbing English games), or
    /// "auto" (decided per game from the first frames).
    pub language: String,
    /// English OCR models, used when `language = "en"`.
    pub en_det_model_path: String,
    pub en_rec_model_path: String,
    /// Character dictionary for the English recognizer (if it needs one).
    pub en_dict_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Translation {
    /// false = OCR only: the boxes show the text as read, nothing is
    /// translated and the LLM isn't loaded. `translate translation
    /// on|off` switches it for the running daemon.
    pub enabled: bool,
    /// Path to the LLM GGUF (Qwen3, shisa, ...).
    pub model_path: String,
    /// Per-request cap; the actual limit scales with the JP input length.
    pub max_tokens: u32,
    // No temperature: decoding is greedy. A leftover `temperature` key in
    // an older config.toml is ignored like any other unknown key.
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct HexColor(pub [f32; 4]); // RGBA in 0..=1

impl Default for Overlay {
    fn default() -> Self {
        Self {
            initial_output: String::new(),
            initial_x: 200,
            initial_y: 200,
            initial_width: 600,
            initial_height: 300,
            border_width: 3.0,
            hit_border: 32,
            resize_edge: 12,
            border_active: HexColor([0.95, 0.30, 0.30, 1.0]),
            border_frame: HexColor([0.55, 0.55, 0.55, 1.0]),
        }
    }
}

impl Default for Render {
    fn default() -> Self {
        Self {
            text_size: 18.0,
            text_color: HexColor([1.0, 1.0, 1.0, 1.0]),
            background_color: HexColor([0.0, 0.0, 0.0, 0.82]),
            border_color: HexColor([1.0, 1.0, 1.0, 0.15]),
            padding: 6,
            corner_radius: 4.0,
            min_box_width: 80,
            min_box_height: 32,
            min_text_size: 11.0,
            size_mode: "match".to_string(),
            match_scale: 0.85,
            max_text_size: 48.0,
        }
    }
}

impl Default for Behavior {
    fn default() -> Self {
        Self {
            auto_hide_secs: 0,
            default_mode: "frame_only".to_string(),
            debug_dump_capture: false,
            poll_interval_ms: 0,
            follow_focus: true,
        }
    }
}

impl Default for Ocr {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.5,
            det_model_path: String::new(),
            rec_model_path: String::new(),
            rec_vertical_model_path: String::new(),
            language: "ja".to_string(),
            en_det_model_path: String::new(),
            en_rec_model_path: String::new(),
            en_dict_path: String::new(),
        }
    }
}

/// Voice dubbing preferences (ElevenLabs, cloud). Whether dubbing is ON is
/// deliberately NOT stored: it starts off in every daemon session and must
/// be switched on explicitly (`translate dub manual|auto`). While off, no
/// data is sent anywhere (no reads, previews or voice lookups).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Dub {
    /// ElevenLabs model id, e.g. "eleven_flash_v2_5" (fastest),
    /// "eleven_turbo_v2_5", "eleven_multilingual_v2", "eleven_v3".
    pub model_id: String,
    /// Playback volume, 0.0..=1.5.
    pub volume: f32,
    /// Speaking speed, 0.7..=1.2 (ElevenLabs voice_settings.speed).
    pub speed: f32,
    /// Cut the current line off when new text appears (else queue it).
    pub interrupt: bool,
    /// Voice for lines without a speaker; empty = automatic.
    pub narrator_voice_id: String,
    /// Give new characters voices automatically (inferred gender/age).
    pub auto_cast: bool,
}

impl Default for Dub {
    fn default() -> Self {
        Self {
            model_id: "eleven_flash_v2_5".to_string(),
            volume: 1.0,
            speed: 1.0,
            interrupt: true,
            narrator_voice_id: String::new(),
            auto_cast: true,
        }
    }
}

/// Local decision model (Cloudflare's open-weight Clef-flash, run on this
/// GPU — nothing leaves the machine): line emotion and speaker gender for
/// dubbing, dialogue-vs-menu gating, and the language of ambiguous games.
/// Loaded lazily only when needed and unloaded when idle.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Decide {
    pub enabled: bool,
    /// Directory with the Hugging Face `Cloudflare/clef-flash` files.
    pub model_dir: String,
    /// Load-time quantization: "q4k" (~4.5 GB) or "q8_0" (~8 GB).
    pub quant: String,
    /// Use the vision encoder (screenshots/portraits); +~1 GB.
    pub vision: bool,
    /// Screenshots are downscaled to at most this many pixels.
    pub max_image_pixels: u32,
    /// Quantized-weights cache; empty = ~/.cache/translate/clef.
    pub cache_dir: String,
    /// Drop the model after this long unused (0 = keep loaded).
    pub idle_unload_secs: u32,
    /// Give each dubbed line an emotion (delivery) from the model.
    pub emotion: bool,
    /// Auto-dub only screens the model classifies as dialogue.
    pub screen_gate: bool,
}

impl Default for Decide {
    fn default() -> Self {
        Self {
            enabled: true,
            model_dir: String::new(),
            quant: "q4k".to_string(),
            vision: true,
            max_image_pixels: 230_400,
            cache_dir: String::new(),
            idle_unload_secs: 120,
            emotion: true,
            screen_gate: true,
        }
    }
}

/// Spoken-line subtitles: game audio → VAD → Japanese ASR → translator.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Audio {
    /// Off by default (costs extra VRAM for the ASR model).
    pub enabled: bool,
    /// Japanese ASR model file.
    pub asr_model_path: String,
    /// Voice-activity-detection model file (empty = energy-based VAD).
    pub vad_model_path: String,
    /// PipeWire node/app name substring to record. Empty = the default
    /// sink's monitor (everything you hear).
    pub source: String,
}

/// Global hotkeys, one key combination per command ("Ctrl+Alt+T"; empty =
/// no key). Windows only: on Linux the desktop's own binds run the CLI
/// (`translate keys`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Hotkeys {
    pub enabled: bool,
    pub select: String,
    pub auto: String,
    pub toggle: String,
    /// Held: translations hidden while the keys are down.
    pub peek: String,
    pub capture: String,
    pub select_text: String,
    pub copy_jp: String,
    pub copy_en: String,
    pub read: String,
    pub dub_toggle: String,
}

impl Default for Hotkeys {
    fn default() -> Self {
        // Ctrl+Alt: Win+T/A/Z/C are taken by the shell.
        let key = |combo: &str| if cfg!(windows) { combo.to_string() } else { String::new() };
        Self {
            enabled: cfg!(windows),
            select: key("Ctrl+Alt+T"),
            auto: key("Ctrl+Alt+A"),
            toggle: key("Ctrl+Alt+Shift+T"),
            peek: key("Ctrl+Alt+Z"),
            capture: key("Ctrl+Alt+C"),
            select_text: String::new(),
            copy_jp: String::new(),
            copy_en: key("Ctrl+Alt+Shift+C"),
            read: String::new(),
            dub_toggle: String::new(),
        }
    }
}

impl Hotkeys {
    /// Left out of a saved config: on Unix while at its (empty) defaults.
    /// Windows always writes it, so the keys can be edited.
    fn is_unset(&self) -> bool {
        cfg!(unix) && *self == Self::default()
    }
}

impl Default for Translation {
    fn default() -> Self {
        Self {
            enabled: true,
            model_path: String::new(),
            max_tokens: 1024,
        }
    }
}

impl TryFrom<String> for HexColor {
    type Error = String;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        parse_hex_color(&s).map_err(|e| e.to_string())
    }
}

impl From<HexColor> for String {
    fn from(c: HexColor) -> Self {
        let [r, g, b, a] = c.0;
        let r = (r * 255.0).round() as u8;
        let g = (g * 255.0).round() as u8;
        let b = (b * 255.0).round() as u8;
        let a = (a * 255.0).round() as u8;
        if a == 255 {
            format!("#{r:02x}{g:02x}{b:02x}")
        } else {
            format!("#{r:02x}{g:02x}{b:02x}{a:02x}")
        }
    }
}

fn parse_hex_color(s: &str) -> Result<HexColor> {
    let hex = s.trim_start_matches('#');
    // Validate before slicing: byte-indexing a non-ASCII string can panic.
    if !(hex.len() == 6 || hex.len() == 8) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(anyhow!("hex color must be #rrggbb or #rrggbbaa, got {s:?}"));
    }
    let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16);
    let a = if hex.len() == 8 { byte(6)? } else { 0xff };
    Ok(HexColor([
        byte(0)? as f32 / 255.0,
        byte(2)? as f32 / 255.0,
        byte(4)? as f32 / 255.0,
        a as f32 / 255.0,
    ]))
}

pub fn config_dir() -> PathBuf {
    if let Some(d) = directories::ProjectDirs::from("", "", "translate") {
        d.config_dir().to_path_buf()
    } else {
        PathBuf::from(".")
    }
}

pub fn config_path() -> PathBuf {
    config_dir().join("config.toml")
}

/// Per-game dub casts (character → voice), one TOML file per game.
pub fn casts_dir() -> PathBuf {
    config_dir().join("casts")
}

/// API credentials, kept out of config.toml in a 0600 `secrets.toml`
/// (ELEVENLABS_API_KEY / ELEVENLABS_API_BASE in the environment win).
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Secrets {
    pub elevenlabs_api_key: String,
    /// e.g. "https://api.elevenlabs.io" or a data-residency host like
    /// "https://api.us.elevenlabs.io". Empty = the global default.
    pub elevenlabs_api_base: String,
}

impl std::fmt::Debug for Secrets {
    // Never print the key.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Secrets")
            .field("elevenlabs_api_key", &if self.elevenlabs_api_key.is_empty() { "<unset>" } else { "<set>" })
            .field("elevenlabs_api_base", &self.elevenlabs_api_base)
            .finish()
    }
}

impl Secrets {
    pub fn api_base(&self) -> &str {
        let b = self.elevenlabs_api_base.trim_end_matches('/');
        if b.is_empty() { "https://api.elevenlabs.io" } else { b }
    }
}

pub fn secrets_path() -> PathBuf {
    config_dir().join("secrets.toml")
}

/// Missing/unreadable file = empty secrets. Never logs values.
pub fn load_secrets() -> Secrets {
    let mut s: Secrets = std::fs::read_to_string(secrets_path())
        .ok()
        .and_then(|t| toml::from_str(&t).ok())
        .unwrap_or_default();
    if let Ok(k) = std::env::var("ELEVENLABS_API_KEY") {
        if !k.trim().is_empty() {
            s.elevenlabs_api_key = k.trim().to_string();
        }
    }
    if let Ok(b) = std::env::var("ELEVENLABS_API_BASE") {
        if !b.trim().is_empty() {
            s.elevenlabs_api_base = b.trim().to_string();
        }
    }
    s
}

/// Atomic 0600 write of secrets.toml.
pub fn save_secrets(secrets: &Secrets) -> Result<()> {
    use std::io::Write;
    std::fs::create_dir_all(config_dir())?;
    let path = secrets_path();
    let tmp = config_dir().join(format!(".secrets.toml.tmp.{}", std::process::id()));
    let body = format!(
        "# Secrets for translate. Never commit or share this file.\n{}",
        toml::to_string_pretty(secrets)?
    );
    let res = (|| -> Result<()> {
        let mut f = crate::sys::private_file(&tmp)?;
        f.write_all(body.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res.context("write secrets.toml")
}

pub fn profiles_dir() -> PathBuf {
    config_dir().join("profiles")
}

pub fn profile_path(name: &str) -> PathBuf {
    profiles_dir().join(format!("{name}.toml"))
}

/// Read a named profile. Replaces the live config wholesale on switch.
pub fn load_profile(name: &str) -> Result<Config> {
    let path = profile_path(name);
    let body = std::fs::read_to_string(&path)
        .with_context(|| format!("read {}", path.display()))?;
    let mut cfg: Config = toml::from_str(&body)
        .with_context(|| format!("parse {}", path.display()))?;
    cfg.sanitize();
    Ok(cfg)
}

pub fn list_profiles() -> Vec<String> {
    let dir = profiles_dir();
    let Ok(read) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for entry in read.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("toml") {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            names.push(stem.to_string());
        }
    }
    names.sort();
    names
}

pub fn load() -> Config {
    load_with_status().0
}

/// Like `load`, plus a one-line problem description when config.toml
/// exists but couldn't be read or parsed — i.e. the returned config is
/// defaults, and saving it would replace the user's file.
pub fn load_with_status() -> (Config, Option<String>) {
    let path = config_path();
    if !path.exists() {
        let cfg = Config::default();
        if let Err(e) = save(&cfg) {
            eprintln!("translate: could not write default config: {e:#}");
        } else {
            eprintln!("translate: wrote defaults to {}", path.display());
        }
        return (cfg, None);
    }
    let body = match std::fs::read_to_string(&path) {
        Ok(b) => b,
        Err(e) => {
            let msg = format!("config {} unreadable, using defaults: {e}", path.display());
            eprintln!("translate: {msg}");
            return (Config::default(), Some(msg));
        }
    };
    match toml::from_str::<Config>(&body) {
        Ok(mut cfg) => {
            cfg.sanitize();
            (cfg, None)
        }
        Err(e) => {
            // Keep the user's file: a later save() from defaults would
            // otherwise silently wipe model paths etc.
            let bak = path.with_extension("toml.bak");
            let backed_up = std::fs::read_to_string(&bak).is_ok_and(|b| b == body)
                || write_atomic(&bak, &body).is_ok();
            let line = e
                .span()
                .and_then(|r| body.get(..r.start))
                .map(|pre| pre.matches('\n').count() + 1);
            let msg = format!(
                "config {} invalid (line {}: {}){}; using defaults",
                path.display(),
                line.map_or("?".to_string(), |l| l.to_string()),
                e.message().trim().replace('\n', " "),
                if backed_up { format!(", copy kept at {}", bak.display()) } else { String::new() },
            );
            eprintln!("translate: {msg}");
            (Config::default(), Some(msg))
        }
    }
}

/// [overlay] as currently on disk; None if missing/unparseable.
pub fn load_saved_overlay() -> Option<Overlay> {
    let body = std::fs::read_to_string(config_path()).ok()?;
    Some(toml::from_str::<Config>(&body).ok()?.overlay)
}

impl Config {
    /// Replace values that would crash the renderer (cosmic-text asserts a
    /// non-zero line height) with defaults.
    fn sanitize(&mut self) {
        let d = Config::default();
        if !(self.render.text_size.is_finite() && self.render.text_size > 0.0) {
            eprintln!("translate: render.text_size must be > 0, using {}", d.render.text_size);
            self.render.text_size = d.render.text_size;
        }
        if !(self.render.match_scale.is_finite() && self.render.match_scale > 0.0) {
            eprintln!("translate: render.match_scale must be > 0, using {}", d.render.match_scale);
            self.render.match_scale = d.render.match_scale;
        }
        if !(self.render.max_text_size.is_finite() && self.render.max_text_size > 0.0) {
            eprintln!("translate: render.max_text_size must be > 0, using {}", d.render.max_text_size);
            self.render.max_text_size = d.render.max_text_size;
        }
        if self.overlay.initial_width == 0 || self.overlay.initial_height == 0 {
            eprintln!("translate: overlay.initial_width/height must be > 0, using defaults");
            self.overlay.initial_width = d.overlay.initial_width;
            self.overlay.initial_height = d.overlay.initial_height;
        }
    }
}

pub fn save(cfg: &Config) -> Result<()> {
    std::fs::create_dir_all(config_dir())?;
    let body = toml::to_string_pretty(cfg)?;
    write_atomic(&config_path(), &body)
}

/// Re-read config.toml and patch only the [overlay] initial_* keys, so a
/// position save can't clobber edits made on disk since the daemon loaded.
/// `output` is the monitor x/y are relative to ("" = focused monitor).
/// Comments are not preserved (the file is re-serialized).
pub fn save_overlay_rect(output: &str, x: i32, y: i32, w: u32, h: u32) -> Result<()> {
    let path = config_path();
    let mut table: toml::Table = match std::fs::read_to_string(&path) {
        Ok(body) => body
            .parse()
            .map_err(|e: toml::de::Error| anyhow!("parse {}: {}", path.display(), e.message()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            toml::Table::try_from(Config::default())?
        }
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let overlay = table
        .entry("overlay")
        .or_insert_with(|| toml::Value::Table(toml::Table::new()))
        .as_table_mut()
        .ok_or_else(|| anyhow!("{}: [overlay] is not a table", path.display()))?;
    overlay.insert("initial_output".into(), toml::Value::String(output.to_string()));
    overlay.insert("initial_x".into(), toml::Value::Integer(x.into()));
    overlay.insert("initial_y".into(), toml::Value::Integer(y.into()));
    overlay.insert("initial_width".into(), toml::Value::Integer(w.into()));
    overlay.insert("initial_height".into(), toml::Value::Integer(h.into()));
    std::fs::create_dir_all(config_dir())?;
    write_atomic(&path, &toml::to_string_pretty(&table)?)
}

/// Write to a temp file in the same dir, fsync, rename over `path`.
/// Follows a symlinked config (dotfile managers) instead of replacing it.
fn write_atomic(path: &std::path::Path, body: &str) -> Result<()> {
    use std::io::Write;
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let path = resolved.as_path();
    let dir = path.parent().unwrap_or(std::path::Path::new("."));
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("config");
    // Unique per process and call: the settings window may save from more
    // than one thread.
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!(".{name}.tmp.{}.{seq}", std::process::id()));
    let res = (|| -> Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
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
    res.with_context(|| format!("write {}", path.display()))
}

impl HexColor {
    pub fn iced(self) -> iced::Color {
        let [r, g, b, a] = self.0;
        iced::Color::from_rgba(r, g, b, a)
    }
}
