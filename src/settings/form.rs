// The editable form: every config value the window edits, held as typed,
// plus parsing/validation into a Config. Validation runs after every edit
// so problems show next to their field instead of only at Save.

use super::Section;
use crate::config::{self, Config};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Text fields. Also the keys problems are reported under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum F {
    // [overlay]
    InitialOutput,
    InitialX,
    InitialY,
    InitialW,
    InitialH,
    BorderActive,
    BorderFrame,
    BorderWidth,
    HitBorder,
    ResizeEdge,
    // [render]
    TextSize,
    MinTextSize,
    MaxTextSize,
    TextColor,
    BgColor,
    BoxBorder,
    Padding,
    CornerRadius,
    MinBoxW,
    MinBoxH,
    // [behavior]
    AutoHide,
    PollMs,
    // [ocr]
    OcrDet,
    OcrRec,
    OcrRecVertical,
    EnDet,
    EnRec,
    EnDict,
    // [translation]
    MtModel,
    MtMaxTokens,
    // [audio]
    AsrModel,
    VadModel,
    AudioSource,
    // [decide]
    DecideModelDir,
    DecideCacheDir,
    DecideMaxPixels,
    DecideIdle,
    // secrets.toml (never the key itself)
    ApiBase,
    /// [glossary]: problems only; the text is `Form::glossary`.
    Glossary,
    // [hotkeys]
    #[cfg(windows)]
    Hotkey(Hk),
}

/// One `[hotkeys]` entry (Windows registers them itself; elsewhere the
/// desktop's own binds run the CLI).
#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Hk {
    Select,
    Auto,
    Toggle,
    Peek,
    Capture,
    SelectText,
    CopyJp,
    CopyEn,
    Read,
    DubToggle,
}

#[cfg(windows)]
impl Hk {
    pub const ALL: [Hk; 10] = [
        Hk::Select,
        Hk::Auto,
        Hk::Toggle,
        Hk::Peek,
        Hk::Capture,
        Hk::SelectText,
        Hk::CopyJp,
        Hk::CopyEn,
        Hk::Read,
        Hk::DubToggle,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Hk::Select => "Select a region",
            Hk::Auto => "Find the dialogue box",
            Hk::Toggle => "Show or hide the overlay",
            Hk::Peek => "Peek at the original",
            Hk::Capture => "Capture now",
            Hk::SelectText => "Select text with the mouse",
            Hk::CopyJp => "Copy the Japanese",
            Hk::CopyEn => "Copy the English",
            Hk::Read => "Read the line aloud",
            Hk::DubToggle => "Dubbing on or off",
        }
    }

    fn slot(self, h: &mut config::Hotkeys) -> &mut String {
        match self {
            Hk::Select => &mut h.select,
            Hk::Auto => &mut h.auto,
            Hk::Toggle => &mut h.toggle,
            Hk::Peek => &mut h.peek,
            Hk::Capture => &mut h.capture,
            Hk::SelectText => &mut h.select_text,
            Hk::CopyJp => &mut h.copy_jp,
            Hk::CopyEn => &mut h.copy_en,
            Hk::Read => &mut h.read,
            Hk::DubToggle => &mut h.dub_toggle,
        }
    }
}

/// On/off settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum B {
    FollowFocus,
    DebugDump,
    AudioEnabled,
    DubInterrupt,
    AutoCast,
    DecideEnabled,
    DecideVision,
    DecideEmotion,
    DecideScreenGate,
    #[cfg(windows)]
    HotkeysEnabled,
}

/// Slider settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum S {
    MatchScale,
    OcrConf,
    DubVolume,
    DubSpeed,
}

/// One-of-a-list settings (stored as their config string).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum C {
    DefaultMode,
    /// [render] size_mode: "match" | "fixed".
    SizeMode,
    OcrLanguage,
    DubModel,
    Narrator,
    DecideQuant,
}

impl F {
    pub fn section(self) -> Section {
        use F::*;
        match self {
            InitialOutput | InitialX | InitialY | InitialW | InitialH | BorderActive
            | BorderFrame | BorderWidth | HitBorder | ResizeEdge | TextSize | MinTextSize
            | MaxTextSize | TextColor | BgColor | BoxBorder | Padding | CornerRadius | MinBoxW | MinBoxH
            | AutoHide | PollMs => Section::Overlay,
            OcrDet | OcrRec | OcrRecVertical | EnDet | EnRec | EnDict => Section::TextOcr,
            MtModel | MtMaxTokens | Glossary => Section::Translation,
            AsrModel | VadModel | AudioSource => Section::Subtitles,
            ApiBase => Section::Voice,
            DecideModelDir | DecideCacheDir | DecideMaxPixels | DecideIdle => Section::Decide,
            #[cfg(windows)]
            Hotkey(_) => Section::Overview,
        }
    }

    /// Fields that also count as "geometry": left untouched, the on-disk
    /// values win at Save (the daemon's save-region may be newer).
    pub fn is_geometry(self) -> bool {
        matches!(self, F::InitialOutput | F::InitialX | F::InitialY | F::InitialW | F::InitialH)
    }
}

impl B {
    fn section(self) -> Section {
        match self {
            B::FollowFocus => Section::Overlay,
            B::DebugDump => Section::Advanced,
            B::AudioEnabled => Section::Subtitles,
            B::DubInterrupt | B::AutoCast => Section::Voice,
            B::DecideEnabled | B::DecideVision | B::DecideEmotion | B::DecideScreenGate => {
                Section::Decide
            }
            #[cfg(windows)]
            B::HotkeysEnabled => Section::Overview,
        }
    }
}

impl S {
    fn section(self) -> Section {
        match self {
            S::MatchScale => Section::Overlay,
            S::OcrConf => Section::TextOcr,
            S::DubVolume | S::DubSpeed => Section::Voice,
        }
    }
}

impl C {
    fn section(self) -> Section {
        match self {
            C::DefaultMode | C::SizeMode => Section::Overlay,
            C::OcrLanguage => Section::TextOcr,
            C::DubModel | C::Narrator => Section::Voice,
            C::DecideQuant => Section::Decide,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Form {
    text: BTreeMap<F, String>,
    flags: BTreeMap<B, bool>,
    sliders: BTreeMap<S, f32>,
    choices: BTreeMap<C, String>,
    /// "JP = EN" lines, as typed (mirrors the editor's content).
    pub glossary: String,
}

/// Problems by field: errors block Save, warnings don't.
#[derive(Debug, Clone, Default)]
pub struct Problems {
    pub errors: BTreeMap<F, String>,
    pub warnings: BTreeMap<F, String>,
}

impl Problems {
    pub fn error_sections(&self) -> BTreeSet<Section> {
        self.errors.keys().map(|f| f.section()).collect()
    }
}

impl Form {
    /// `api_base` is the secrets.toml value (not the environment's).
    pub fn from_config(c: &Config, api_base: &str) -> Self {
        let mut f = Form::default();
        let o = &c.overlay;
        let r = &c.render;
        let b = &c.behavior;
        let ocr = &c.ocr;
        let hex = |c: config::HexColor| String::from(c);
        for (k, v) in [
            (F::InitialOutput, o.initial_output.clone()),
            (F::InitialX, o.initial_x.to_string()),
            (F::InitialY, o.initial_y.to_string()),
            (F::InitialW, o.initial_width.to_string()),
            (F::InitialH, o.initial_height.to_string()),
            (F::BorderActive, hex(o.border_active)),
            (F::BorderFrame, hex(o.border_frame)),
            (F::BorderWidth, o.border_width.to_string()),
            (F::HitBorder, o.hit_border.to_string()),
            (F::ResizeEdge, o.resize_edge.to_string()),
            (F::TextSize, r.text_size.to_string()),
            (F::MinTextSize, r.min_text_size.to_string()),
            (F::MaxTextSize, r.max_text_size.to_string()),
            (F::TextColor, hex(r.text_color)),
            (F::BgColor, hex(r.background_color)),
            (F::BoxBorder, hex(r.border_color)),
            (F::Padding, r.padding.to_string()),
            (F::CornerRadius, r.corner_radius.to_string()),
            (F::MinBoxW, r.min_box_width.to_string()),
            (F::MinBoxH, r.min_box_height.to_string()),
            (F::AutoHide, b.auto_hide_secs.to_string()),
            (F::PollMs, b.poll_interval_ms.to_string()),
            (F::OcrDet, ocr.det_model_path.clone()),
            (F::OcrRec, ocr.rec_model_path.clone()),
            (F::OcrRecVertical, ocr.rec_vertical_model_path.clone()),
            (F::EnDet, ocr.en_det_model_path.clone()),
            (F::EnRec, ocr.en_rec_model_path.clone()),
            (F::EnDict, ocr.en_dict_path.clone()),
            (F::MtModel, c.translation.model_path.clone()),
            (F::MtMaxTokens, c.translation.max_tokens.to_string()),
            (F::AsrModel, c.audio.asr_model_path.clone()),
            (F::VadModel, c.audio.vad_model_path.clone()),
            (F::AudioSource, c.audio.source.clone()),
            (F::DecideModelDir, c.decide.model_dir.clone()),
            (F::DecideCacheDir, c.decide.cache_dir.clone()),
            (F::DecideMaxPixels, c.decide.max_image_pixels.to_string()),
            (F::DecideIdle, c.decide.idle_unload_secs.to_string()),
            (F::ApiBase, api_base.to_string()),
        ] {
            f.text.insert(k, v);
        }
        for (k, v) in [
            (B::FollowFocus, b.follow_focus),
            (B::DebugDump, b.debug_dump_capture),
            (B::AudioEnabled, c.audio.enabled),
            (B::DubInterrupt, c.dub.interrupt),
            (B::AutoCast, c.dub.auto_cast),
            (B::DecideEnabled, c.decide.enabled),
            (B::DecideVision, c.decide.vision),
            (B::DecideEmotion, c.decide.emotion),
            (B::DecideScreenGate, c.decide.screen_gate),
        ] {
            f.flags.insert(k, v);
        }
        for (k, v) in [
            (S::MatchScale, r.match_scale),
            (S::OcrConf, ocr.confidence_threshold),
            (S::DubVolume, c.dub.volume),
            (S::DubSpeed, c.dub.speed),
        ] {
            f.sliders.insert(k, v);
        }
        for (k, v) in [
            (C::DefaultMode, b.default_mode.clone()),
            (C::SizeMode, if r.size_mode == "fixed" { "fixed" } else { "match" }.to_string()),
            (C::OcrLanguage, ocr.language.clone()),
            (C::DubModel, c.dub.model_id.clone()),
            (C::Narrator, c.dub.narrator_voice_id.clone()),
            (C::DecideQuant, c.decide.quant.clone()),
        ] {
            f.choices.insert(k, v);
        }
        f.glossary = glossary_to_text(&c.glossary);
        #[cfg(windows)]
        {
            let mut keys = c.hotkeys.clone();
            for hk in Hk::ALL {
                f.text.insert(F::Hotkey(hk), std::mem::take(hk.slot(&mut keys)));
            }
            f.flags.insert(B::HotkeysEnabled, c.hotkeys.enabled);
        }
        f
    }

    pub fn text(&self, f: F) -> &str {
        self.text.get(&f).map_or("", String::as_str)
    }

    pub fn set_text(&mut self, f: F, v: String) {
        self.text.insert(f, v);
    }

    pub fn flag(&self, b: B) -> bool {
        self.flags.get(&b).copied().unwrap_or(false)
    }

    pub fn set_flag(&mut self, b: B, v: bool) {
        self.flags.insert(b, v);
    }

    pub fn slider(&self, s: S) -> f32 {
        self.sliders.get(&s).copied().unwrap_or(0.0)
    }

    pub fn set_slider(&mut self, s: S, v: f32) {
        self.sliders.insert(s, v);
    }

    pub fn choice(&self, c: C) -> &str {
        self.choices.get(&c).map_or("", String::as_str)
    }

    pub fn set_choice(&mut self, c: C, v: String) {
        self.choices.insert(c, v);
    }

    /// "ja" | "en" | "auto" (anything else counts as "ja", like the daemon).
    pub fn language(&self) -> &'static str {
        match self.choice(C::OcrLanguage) {
            "en" => "en",
            "auto" => "auto",
            _ => "ja",
        }
    }

    /// Sections whose values differ from `base`.
    pub fn dirty_sections(&self, base: &Form) -> BTreeSet<Section> {
        let mut out = BTreeSet::new();
        for (k, v) in &self.text {
            if base.text.get(k) != Some(v) {
                out.insert(k.section());
            }
        }
        for (k, v) in &self.flags {
            if base.flags.get(k) != Some(v) {
                out.insert(k.section());
            }
        }
        for (k, v) in &self.sliders {
            if base.sliders.get(k) != Some(v) {
                out.insert(k.section());
            }
        }
        for (k, v) in &self.choices {
            if base.choices.get(k) != Some(v) {
                out.insert(k.section());
            }
        }
        if self.glossary != base.glossary {
            out.insert(Section::Translation);
        }
        out
    }

    /// Everything that lives in config.toml differs from `base` (i.e. not
    /// just the API base, which is in secrets.toml).
    pub fn config_differs(&self, base: &Form) -> bool {
        let mut a = self.clone();
        a.set_text(F::ApiBase, base.text(F::ApiBase).to_string());
        a != *base
    }

    pub fn geometry_differs(&self, base: &Form) -> bool {
        self.text.iter().any(|(k, v)| k.is_geometry() && base.text.get(k) != Some(v))
    }

    /// Parse into a config (`base` supplies anything the form doesn't
    /// edit). The config is None when any field has an error.
    pub fn build(&self, base: &Config) -> (Option<Config>, Problems) {
        let mut p = Problems::default();
        let mut c = base.clone();
        let t = |f: F| self.text(f).trim();

        // [overlay]
        c.overlay.initial_output = t(F::InitialOutput).to_string();
        set(&mut p, F::InitialX, int::<i32>(t(F::InitialX)), &mut c.overlay.initial_x);
        set(&mut p, F::InitialY, int::<i32>(t(F::InitialY)), &mut c.overlay.initial_y);
        set(&mut p, F::InitialW, nonzero(t(F::InitialW)), &mut c.overlay.initial_width);
        set(&mut p, F::InitialH, nonzero(t(F::InitialH)), &mut c.overlay.initial_height);
        set(&mut p, F::BorderActive, color(t(F::BorderActive)), &mut c.overlay.border_active);
        set(&mut p, F::BorderFrame, color(t(F::BorderFrame)), &mut c.overlay.border_frame);
        set(&mut p, F::BorderWidth, non_negative(t(F::BorderWidth)), &mut c.overlay.border_width);
        set(&mut p, F::HitBorder, int::<u32>(t(F::HitBorder)), &mut c.overlay.hit_border);
        set(&mut p, F::ResizeEdge, int::<u32>(t(F::ResizeEdge)), &mut c.overlay.resize_edge);
        if !p.errors.contains_key(&F::HitBorder)
            && !p.errors.contains_key(&F::ResizeEdge)
            && c.overlay.resize_edge > c.overlay.hit_border
        {
            p.warnings.insert(
                F::ResizeEdge,
                format!(
                    "Wider than the grab ring ({} px): only {} px of it can be used",
                    c.overlay.hit_border, c.overlay.hit_border
                ),
            );
        }

        // [render] — a size ≤ 0 makes cosmic-text assert in the daemon.
        set(&mut p, F::TextSize, positive(t(F::TextSize)), &mut c.render.text_size);
        set(&mut p, F::MinTextSize, positive(t(F::MinTextSize)), &mut c.render.min_text_size);
        if !p.errors.contains_key(&F::TextSize)
            && !p.errors.contains_key(&F::MinTextSize)
            && c.render.min_text_size > c.render.text_size
        {
            p.errors.insert(
                F::MinTextSize,
                format!("Can't be larger than the text size ({})", c.render.text_size),
            );
        }
        c.render.size_mode = self.choice(C::SizeMode).to_string();
        c.render.match_scale = round2(self.slider(S::MatchScale).clamp(0.6, 1.2));
        set(&mut p, F::MaxTextSize, positive(t(F::MaxTextSize)), &mut c.render.max_text_size);
        if !p.errors.contains_key(&F::MaxTextSize)
            && !p.errors.contains_key(&F::MinTextSize)
            && c.render.min_text_size > c.render.max_text_size
        {
            p.errors.insert(
                F::MaxTextSize,
                format!("Can't be smaller than the smallest size ({})", c.render.min_text_size),
            );
        }
        set(&mut p, F::TextColor, color(t(F::TextColor)), &mut c.render.text_color);
        set(&mut p, F::BgColor, color(t(F::BgColor)), &mut c.render.background_color);
        set(&mut p, F::BoxBorder, color(t(F::BoxBorder)), &mut c.render.border_color);
        set(&mut p, F::Padding, int::<u16>(t(F::Padding)), &mut c.render.padding);
        set(&mut p, F::CornerRadius, non_negative(t(F::CornerRadius)), &mut c.render.corner_radius);
        set(&mut p, F::MinBoxW, int::<u32>(t(F::MinBoxW)), &mut c.render.min_box_width);
        set(&mut p, F::MinBoxH, int::<u32>(t(F::MinBoxH)), &mut c.render.min_box_height);

        // [behavior]
        c.behavior.default_mode = self.choice(C::DefaultMode).to_string();
        c.behavior.follow_focus = self.flag(B::FollowFocus);
        c.behavior.debug_dump_capture = self.flag(B::DebugDump);
        set(&mut p, F::AutoHide, int::<u32>(t(F::AutoHide)), &mut c.behavior.auto_hide_secs);
        set(&mut p, F::PollMs, int::<u32>(t(F::PollMs)), &mut c.behavior.poll_interval_ms);

        // [ocr]
        let lang = self.language();
        c.ocr.language = lang.to_string();
        c.ocr.confidence_threshold = round2(self.slider(S::OcrConf).clamp(0.0, 1.0));
        c.ocr.det_model_path = t(F::OcrDet).to_string();
        c.ocr.rec_model_path = t(F::OcrRec).to_string();
        c.ocr.rec_vertical_model_path = t(F::OcrRecVertical).to_string();
        c.ocr.en_det_model_path = t(F::EnDet).to_string();
        c.ocr.en_rec_model_path = t(F::EnRec).to_string();
        c.ocr.en_dict_path = t(F::EnDict).to_string();

        // [translation]
        c.translation.model_path = t(F::MtModel).to_string();
        set(&mut p, F::MtMaxTokens, nonzero(t(F::MtMaxTokens)), &mut c.translation.max_tokens);

        // [audio]
        c.audio.enabled = self.flag(B::AudioEnabled);
        c.audio.asr_model_path = t(F::AsrModel).to_string();
        c.audio.vad_model_path = t(F::VadModel).to_string();
        c.audio.source = t(F::AudioSource).to_string();

        // [dub]
        c.dub.model_id = self.choice(C::DubModel).trim().to_string();
        c.dub.volume = round2(self.slider(S::DubVolume).clamp(0.0, 1.5));
        c.dub.speed = round2(self.slider(S::DubSpeed).clamp(0.7, 1.2));
        c.dub.interrupt = self.flag(B::DubInterrupt);
        c.dub.auto_cast = self.flag(B::AutoCast);
        c.dub.narrator_voice_id = self.choice(C::Narrator).to_string();

        // [decide]
        c.decide.enabled = self.flag(B::DecideEnabled);
        c.decide.model_dir = t(F::DecideModelDir).to_string();
        c.decide.quant = self.choice(C::DecideQuant).trim().to_string();
        c.decide.vision = self.flag(B::DecideVision);
        set(&mut p, F::DecideMaxPixels, nonzero(t(F::DecideMaxPixels)), &mut c.decide.max_image_pixels);
        c.decide.cache_dir = t(F::DecideCacheDir).to_string();
        set(&mut p, F::DecideIdle, int::<u32>(t(F::DecideIdle)), &mut c.decide.idle_unload_secs);
        c.decide.emotion = self.flag(B::DecideEmotion);
        c.decide.screen_gate = self.flag(B::DecideScreenGate);
        if let Some(w) = decide_dir_warning(t(F::DecideModelDir), c.decide.enabled) {
            p.warnings.insert(F::DecideModelDir, w);
        }
        if let Some(w) = dir_warning(t(F::DecideCacheDir)) {
            p.warnings.insert(F::DecideCacheDir, w);
        }

        // [glossary]
        match parse_glossary(&self.glossary) {
            Ok(g) => c.glossary = g,
            Err(e) => {
                p.errors.insert(F::Glossary, e);
            }
        }

        // secrets.toml
        if let Err(e) = check_api_base(t(F::ApiBase)) {
            p.errors.insert(F::ApiBase, e);
        }

        #[cfg(windows)]
        self.build_hotkeys(&mut p, &mut c);

        // Model files: a missing file isn't fatal here (removable drive,
        // download still running) but the daemon would fail to load it.
        // "auto" may pick either language per game, so it needs both sets.
        let audio = c.audio.enabled;
        let (ja, en) = (lang != "en", lang != "ja");
        for (f, required, what) in [
            (F::OcrDet, ja, "Japanese OCR"),
            (F::OcrRec, ja, "Japanese OCR"),
            (F::OcrRecVertical, false, ""),
            (F::EnDet, en, "English OCR"),
            (F::EnRec, en, "English OCR"),
            (F::EnDict, en, "English OCR"),
            (F::MtModel, ja, "translation"),
            (F::AsrModel, audio, "audio subtitles"),
            (F::VadModel, false, ""),
        ] {
            if let Some(w) = path_warning(t(f), required, what) {
                p.warnings.insert(f, w);
            }
        }

        let ok = p.errors.is_empty();
        (ok.then_some(c), p)
    }

    /// `[hotkeys]`: each key must parse and none may be used twice. Checked
    /// even while switched off, so switching on later can't fail.
    #[cfg(windows)]
    fn build_hotkeys(&self, p: &mut Problems, c: &mut Config) {
        c.hotkeys.enabled = self.flag(B::HotkeysEnabled);
        let mut seen: Vec<(crate::hotkeys::Combo, Hk)> = Vec::new();
        for hk in Hk::ALL {
            let s = self.text(F::Hotkey(hk)).trim();
            *hk.slot(&mut c.hotkeys) = s.to_string();
            if s.is_empty() {
                continue;
            }
            match crate::hotkeys::parse(s) {
                Ok(combo) => match seen.iter().find(|(k, _)| *k == combo) {
                    Some((_, other)) => {
                        p.errors.insert(F::Hotkey(hk), format!("Already used for \"{}\"", other.label()));
                    }
                    None => seen.push((combo, hk)),
                },
                Err(e) => {
                    p.errors.insert(F::Hotkey(hk), e);
                }
            }
        }
    }
}

fn set<T>(p: &mut Problems, f: F, r: Result<T, String>, slot: &mut T) {
    match r {
        Ok(v) => *slot = v,
        Err(e) => {
            p.errors.insert(f, e);
        }
    }
}

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn int<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    if s.starts_with('-') && s[1..].bytes().all(|b| b.is_ascii_digit()) && s.len() > 1 {
        // Only reached as an error for unsigned fields (or overflow).
        return s.parse().map_err(|_| "Can't be negative".to_string());
    }
    s.parse().map_err(|_| "Enter a whole number".to_string())
}

fn nonzero(s: &str) -> Result<u32, String> {
    let v: u32 = int(s)?;
    if v > 0 { Ok(v) } else { Err("Must be more than 0".into()) }
}

fn float(s: &str) -> Result<f32, String> {
    match s.parse::<f32>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err("Enter a number".into()),
    }
}

fn positive(s: &str) -> Result<f32, String> {
    let v = float(s)?;
    if v > 0.0 { Ok(v) } else { Err("Must be more than 0".into()) }
}

fn non_negative(s: &str) -> Result<f32, String> {
    let v = float(s)?;
    if v >= 0.0 { Ok(v) } else { Err("Can't be negative".into()) }
}

pub fn color(s: &str) -> Result<config::HexColor, String> {
    config::HexColor::try_from(s.to_string()).map_err(|_| "Use #rrggbb or #rrggbbaa".to_string())
}

fn check_api_base(s: &str) -> Result<(), String> {
    if s.is_empty() {
        return Ok(());
    }
    if s.chars().any(char::is_whitespace) {
        return Err("No spaces allowed".into());
    }
    let Some(host) = s.strip_prefix("https://") else {
        return Err("Must start with https://".into());
    };
    if host.trim_end_matches('/').is_empty() {
        return Err("Missing host name".into());
    }
    Ok(())
}

fn path_warning(p: &str, required: bool, what: &str) -> Option<String> {
    if p.is_empty() {
        return required.then(|| format!("Needed for {what}"));
    }
    if p.starts_with('~') {
        return Some("Use a full path (~ isn't expanded)".into());
    }
    let path = Path::new(p);
    match std::fs::metadata(path) {
        Err(_) => Some("File not found".into()),
        Ok(m) if m.is_dir() => Some("This is a folder; pick the file inside it".into()),
        Ok(_) => None,
    }
}

/// The decision model's folder must hold the Hugging Face release files
/// the loader reads.
fn decide_dir_warning(p: &str, enabled: bool) -> Option<String> {
    if p.is_empty() {
        return enabled.then(|| "Needed for smart decisions".to_string());
    }
    if p.starts_with('~') {
        return Some("Use a full path (~ isn't expanded)".into());
    }
    let dir = Path::new(p);
    if !dir.is_dir() {
        return Some("Folder not found".into());
    }
    const FILES: [&str; 5] = [
        "config.json",
        "joint_head.safetensors",
        "joint_head_config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
    ];
    let missing: Vec<&str> = FILES.iter().copied().filter(|f| !dir.join(f).is_file()).collect();
    (!missing.is_empty()).then(|| format!("Not a complete clef-flash download (missing {})", missing.join(", ")))
}

/// Optional folder (created when needed): only a file in its place is wrong.
fn dir_warning(p: &str) -> Option<String> {
    if p.is_empty() {
        return None;
    }
    if p.starts_with('~') {
        return Some("Use a full path (~ isn't expanded)".into());
    }
    Path::new(p).is_file().then(|| "This is a file, not a folder".to_string())
}

/// One "JP = EN" per line, split at the first '='; blank lines and lines
/// starting with '#' are skipped. Errors name the line number only.
pub fn parse_glossary(s: &str) -> Result<BTreeMap<String, String>, String> {
    let mut glossary = BTreeMap::new();
    let mut first_seen: BTreeMap<String, usize> = BTreeMap::new();
    for (i, line) in s.lines().enumerate() {
        let n = i + 1;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((jp, en)) = line.split_once('=') else {
            return Err(format!("Line {n}: expected \"JP = EN\""));
        };
        let (jp, en) = (jp.trim(), en.trim());
        if jp.is_empty() || en.is_empty() {
            return Err(format!("Line {n}: both sides of '=' must be filled in"));
        }
        if let Some(prev) = first_seen.insert(jp.to_string(), n) {
            return Err(format!("Line {n}: same JP term as line {prev}"));
        }
        glossary.insert(jp.to_string(), en.to_string());
    }
    Ok(glossary)
}

pub fn glossary_to_text(glossary: &BTreeMap<String, String>) -> String {
    glossary.iter().map(|(jp, en)| format!("{jp} = {en}\n")).collect()
}
