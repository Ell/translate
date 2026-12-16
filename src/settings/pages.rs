// The settings pages, one per sidebar section, plus the field helpers they
// share (label/help on the left, control and its problem on the right).

use super::daemon::DaemonState;
use super::form::{self, B, C, F, S};
use super::ui::{self, Tone};
use super::{App, DownloadState, Message, Opt, Section, SecretText, route_download, field_name};
use crate::cast::CastEntry;
use crate::config;
use crate::dub::VoiceInfo;
use crate::model_download;
use iced::widget::{
    Space, button, checkbox, column, pick_list, progress_bar, row, slider, text,
    text_editor, text_input,
};
use iced::{Alignment, Element, Length};

/// ElevenLabs models offered (id, name, latency/quality note).
const DUB_MODELS: [(&str, &str, &str); 4] = [
    (
        "eleven_flash_v2_5",
        "Flash v2.5 — fastest",
        "Lowest latency (about 75 ms before audio starts). Best for live dubbing.",
    ),
    (
        "eleven_turbo_v2_5",
        "Turbo v2.5 — fast",
        "A little slower than Flash, with slightly richer delivery.",
    ),
    (
        "eleven_multilingual_v2",
        "Multilingual v2 — natural",
        "Slower; the most natural and consistent voices. Better suited to Manual mode.",
    ),
    (
        "eleven_v3",
        "v3 — most expressive",
        "The most expressive, but the slowest: lines start noticeably late.",
    ),
];

const DEFAULT_MODES: [(&str, &str); 3] = [
    ("frame_only", "Frame only (region shown, not translating)"),
    ("active", "Active (translating)"),
    ("hidden", "Hidden"),
];

type El<'a> = Element<'a, Message>;

/// Monospace reads larger than the UI font: one step smaller.
#[cfg(unix)]
const LABEL_MONO: f32 = ui::LABEL_SIZE - 1.0;

impl App {
    fn err(&self, f: F) -> Option<&String> {
        self.problems.errors.get(&f)
    }

    fn warn(&self, f: F) -> Option<&String> {
        self.problems.warnings.get(&f)
    }

    /// Windows has no dubbing or voice subtitles yet: those pages are shown
    /// greyed out, and `App::page` stops anything on them from reacting.
    pub(super) fn locked(&self) -> bool {
        cfg!(windows) && matches!(self.section, Section::Voice | Section::Cast | Section::Subtitles)
    }

    fn input(&self, f: F, placeholder: &str) -> iced::widget::TextInput<'_, Message> {
        text_input(placeholder, self.form.text(f))
            .on_input_maybe((!self.locked()).then_some(move |s| Message::Text(f, s)))
            .padding(ui::INPUT_PADDING)
            .size(ui::LABEL_SIZE)
    }

    fn text_field<'a>(&'a self, f: F, name: &'a str, help: Option<&'a str>, placeholder: &str) -> El<'a> {
        ui::field(name, help, self.input(f, placeholder), self.err(f), self.warn(f))
    }

    fn num_field<'a>(&'a self, f: F, name: &'a str, help: Option<&'a str>, unit: &'a str) -> El<'a> {
        let control = row![self.input(f, "0").width(ui::SHORT_INPUT), ui::help(unit)]
            .spacing(8)
            .align_y(Alignment::Center);
        ui::field(name, help, control, self.err(f), self.warn(f))
    }

    /// Two numbers in one row (X/Y, W×H).
    fn pair_field<'a>(
        &'a self,
        (a, b): (F, F),
        sep: &'a str,
        name: &'a str,
        help: Option<&'a str>,
        unit: &'a str,
    ) -> El<'a> {
        let control = row![
            self.input(a, "0").width(96),
            ui::help(sep),
            self.input(b, "0").width(96),
            ui::help(unit),
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        ui::field(name, help, control, self.err(a).or(self.err(b)), self.warn(a).or(self.warn(b)))
    }

    fn color_field<'a>(&'a self, f: F, name: &'a str, help: Option<&'a str>) -> El<'a> {
        let c = form::color(self.form.text(f).trim()).ok().map(config::HexColor::iced);
        let control = row![ui::swatch(c), self.input(f, "#rrggbbaa").width(ui::SHORT_INPUT)]
            .spacing(8)
            .align_y(Alignment::Center);
        ui::field(name, help, control, self.err(f), self.warn(f))
    }

    fn path_field<'a>(&'a self, f: F, name: &'a str, help: Option<&'a str>, placeholder: &str) -> El<'a> {
        let control = row![
            self.input(f, placeholder).width(Length::Fill),
            button(text("Browse…").size(ui::LABEL_SIZE))
                .style(button::secondary)
                .padding([6, 12])
                .on_press_maybe((!self.locked()).then_some(Message::Browse(f))),
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        ui::field(name, help, control, self.err(f), self.warn(f))
    }

    fn slider_field<'a>(
        &'a self,
        s: S,
        name: &'a str,
        help: Option<&'a str>,
        range: std::ops::RangeInclusive<f32>,
        step: f32,
        show: fn(f32) -> String,
    ) -> El<'a> {
        let v = self.form.slider(s);
        let control = row![
            slider(range, v, move |x| Message::Slide(s, x)).step(step).width(Length::Fill),
            text(show(v)).size(ui::LABEL_SIZE).width(Length::Fixed(64.0)).align_x(Alignment::End),
        ]
        .spacing(12)
        .align_y(Alignment::Center);
        ui::field(name, help, control, None, None)
    }

    fn flag<'a>(&'a self, b: B, name: &'a str, help: Option<&'a str>) -> El<'a> {
        let msg = move |v| Message::Flag(b, v);
        ui::switch(self.form.flag(b), name, help, (!self.locked()).then_some(msg))
    }

    fn choice_field<'a>(&'a self, c: C, name: &'a str, help: Option<&'a str>, opts: Vec<Opt>) -> El<'a> {
        let cur = self.form.choice(c).to_string();
        let selected = opts
            .iter()
            .find(|o| o.value == cur)
            .cloned()
            .unwrap_or_else(|| Opt::new(cur.clone(), cur.clone()));
        let control = pick_list(opts, Some(selected), move |o: Opt| Message::Choose(c, o.value))
            .text_size(ui::LABEL_SIZE)
            .padding(ui::INPUT_PADDING)
            .width(Length::Fill);
        ui::field(name, help, control, None, None)
    }

    /// Voices as pick-list entries; `empty` adds a first "" entry.
    fn voice_opts(&self, empty: Option<&str>) -> Vec<Opt> {
        let mut v: Vec<Opt> = empty.map(|l| Opt::new("", l)).into_iter().collect();
        v.extend(self.voices.list.iter().map(|vi| Opt::new(vi.id.clone(), voice_label(vi))));
        v
    }

    // ---------------------------------------------------------------------
    // Overview
    // ---------------------------------------------------------------------

    pub(super) fn page_overview(&self) -> El<'_> {
        let d = &self.daemon;
        let body: Vec<El<'_>> = match &d.state {
            DaemonState::Running => {
                let mode = match d.mode.as_deref() {
                    Some("active") => "Translating",
                    Some("peek") => "Peek (translations hidden)",
                    Some("frame_only") => "Frame only (not translating)",
                    Some("hidden") => "Hidden",
                    Some(m) => m,
                    None => "–",
                };
                let mode = if d.paused {
                    format!("{mode}; paused while the game window is unfocused")
                } else {
                    mode.to_string()
                };
                let dash = || "–".to_string();
                let mut rows = vec![
                    ui::kv("Overlay", mode),
                    ui::kv("Profile", d.profile.clone().unwrap_or_else(|| "none (config.toml)".into())),
                    ui::kv("Monitor", d.output.clone().unwrap_or_else(dash)),
                    ui::kv("Translation model", d.model.clone().unwrap_or_else(dash)),
                    ui::kv(
                        "OCR",
                        match d.ocr.as_deref() {
                            Some(dev) => format!("{dev}{}", if d.vertical { " + vertical" } else { "" }),
                            None => "not loaded".into(),
                        },
                    ),
                    ui::kv("Last frame", d.latency_ms.map_or_else(dash, |ms| format!("{ms} ms (OCR + translation)"))),
                    ui::kv("VRAM", d.vram_mib.map_or_else(dash, |m| format!("{:.1} GiB", m as f64 / 1024.0))),
                    ui::kv("Audio subtitles", if d.audio { "on" } else { "off" }.to_string()),
                ];
                if let Some(state) = decide_state(d.decide.as_deref()) {
                    rows.push(ui::kv("Smart decisions", state));
                }
                rows
            }
            DaemonState::Starting => vec![
                ui::label("Starting… the models are loading.").into(),
                ui::help("This takes a few seconds; details appear here when it's ready.").into(),
            ],
            DaemonState::Stopped => vec![
                ui::label("translate isn't running.").into(),
                ui::help(if cfg!(windows) {
                    // The hotkeys belong to the running translate, so they can't start it.
                    "Start it with `translate`. Settings you save here are used the next time it starts."
                } else {
                    "Start it with `translate` (or your keybind). Settings you save here are used \
                     the next time it starts."
                })
                .into(),
            ],
            DaemonState::Unknown => vec![ui::help("Checking…").into()],
            DaemonState::Error(e) => vec![
                ui::tone(format!("translate is running but didn't answer: {e}"), Tone::Bad).into(),
                ui::help(if cfg!(windows) {
                    "If this keeps happening, run `translate quit` and then `translate`."
                } else {
                    "If this keeps happening: `translate quit && translate`."
                })
                .into(),
            ],
        };
        #[cfg(unix)]
        let keys = self.shortcuts_card();
        #[cfg(windows)]
        let keys = self.hotkeys_card();
        column![
            ui::card("translate", Some("Live status; refreshes every few seconds."), body),
            self.dub_session_card(),
            keys,
        ]
        .spacing(ui::PAGE_SPACING)
        .into()
    }

    /// The user's Hyprland binds for translate (read-only).
    #[cfg(unix)]
    fn shortcuts_card(&self) -> El<'_> {
        // Keys column: as wide as the longest hint (monospace ≈ 0.6 em).
        let chars = self.shortcuts.iter().map(|e| e.hint().chars().count()).max().unwrap_or(0);
        let key_width = (chars as f32 * LABEL_MONO * 0.62 + 8.0).max(120.0);
        let mut body: Vec<El<'_>> = self
            .shortcuts
            .iter()
            .map(|e| {
                row![
                    text(e.hint()).size(LABEL_MONO).font(iced::Font::MONOSPACE).width(Length::Fixed(key_width)),
                    ui::label(e.what.as_str()),
                ]
                .spacing(12)
                .align_y(Alignment::Center)
                .into()
            })
            .collect();
        let source = match &self.shortcuts_file {
            Some(f) => {
                let name = f.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                if self.shortcuts.is_empty() {
                    format!("No bind in {name} runs translate yet.")
                } else {
                    format!("From your Hyprland config ({name}); change them there.")
                }
            }
            None => "No Hyprland config found (~/.config/hypr/hyprland.lua).".to_string(),
        };
        body.push(
            ui::help(format!(
                "{source} `translate keys` lists them and suggests binds for commands without a key."
            ))
            .into(),
        );
        ui::card("Shortcuts", Some("Your keyboard shortcuts for translate."), body)
    }

    /// `[hotkeys]`: the keys translate registers with Windows.
    #[cfg(windows)]
    fn hotkeys_card(&self) -> El<'_> {
        use form::Hk;
        let mut body: Vec<El<'_>> = vec![self.flag(
            B::HotkeysEnabled,
            "Use these hotkeys",
            Some("They work while another window has focus."),
        )];
        for hk in Hk::ALL {
            let help = match hk {
                Hk::Peek => Some("Hold the keys down. The translations hide until you let go."),
                Hk::Read | Hk::DubToggle => Some("For dubbing, which doesn't work on Windows yet."),
                _ => None,
            };
            let f = F::Hotkey(hk);
            body.push(ui::field(hk.label(), help, self.input(f, "no key").width(ui::SHORT_INPUT * 1.6), self.err(f), None));
        }
        body.push(ui::help("Write keys like Ctrl+Alt+T. An empty field means no key.").into());
        // The daemon registers the keys, so it is the one that knows which
        // were refused. `failed()` here covers a registration in this process.
        let mut failed = self.daemon.hotkeys_failed.clone();
        for k in crate::hotkeys::failed() {
            if !failed.contains(&k) {
                failed.push(k);
            }
        }
        if !failed.is_empty() {
            body.push(
                ui::tone(
                    format!(
                        "These keys don't work: {}. Another program has them, or they type a character on \
                         your keyboard layout.",
                        failed.join(", ")
                    ),
                    Tone::Warn,
                )
                .into(),
            );
        }
        ui::card("Hotkeys", Some("Your keyboard shortcuts for translate."), body)
    }

    fn dub_session_card(&self) -> El<'_> {
        let d = &self.daemon;
        let running = d.running();
        let mode = d.dub_mode();
        let seg = ui::segmented(
            vec![
                ("Off", Message::SetDubMode("off"), mode == "off"),
                ("Manual", Message::SetDubMode("manual"), mode == "manual"),
                ("Auto", Message::SetDubMode("auto"), mode == "auto"),
            ],
            running && !self.dub_busy && crate::dub::supported(),
        );
        let explain = match mode {
            "manual" => {
                "Manual: a line is spoken only when you ask (`translate read`, e.g. on a keybind). \
                 Each request sends that line's text to ElevenLabs."
            }
            "auto" => {
                "Auto: every new line is spoken as it appears. Dialogue text is sent to ElevenLabs \
                 line by line."
            }
            _ => "Off: nothing is spoken and nothing is sent anywhere.",
        };
        let mut body: Vec<El<'_>> = vec![seg, ui::help(explain).into()];
        if !crate::dub::supported() {
            body.push(ui::tone(crate::dub::UNSUPPORTED, Tone::Warn).into());
        } else if !running {
            body.push(ui::tone("Start translate to switch dubbing on.", Tone::Warn).into());
        } else if d.dub.is_none() {
            body.push(
                ui::tone("This running translate doesn't support dubbing (restart it after updating).", Tone::Warn)
                    .into(),
            );
        }
        if running && mode != "off" {
            let sent = d.dub_chars.map_or_else(|| "–".to_string(), |c| format!("{c} characters"));
            body.push(ui::kv("Sent this session", sent));
            if d.speaking {
                body.push(ui::tone("Speaking…", Tone::Info).into());
            }
        }
        // (The Voice page shows the key status right below.)
        if self.key.saved_hint.is_none()
            && !self.key.env_key
            && self.section != Section::Voice
            && crate::dub::supported()
        {
            body.push(
                row![
                    ui::tone("No ElevenLabs API key saved yet.", Tone::Warn),
                    ui::link("Add one in Voice / Dub →", Message::Nav(Section::Voice)),
                ]
                .spacing(10)
                .align_y(Alignment::Center)
                .into(),
            );
        }
        ui::card(
            "Dubbing for this session",
            Some(
                "Starts Off every time translate starts; this choice is never saved. While it's \
                 Manual or Auto, dialogue text goes to ElevenLabs (a cloud service) to be spoken.",
            ),
            body,
        )
    }

    // ---------------------------------------------------------------------
    // Overlay & Capture
    // ---------------------------------------------------------------------

    pub(super) fn page_overlay(&self) -> El<'_> {
        let modes = DEFAULT_MODES.iter().map(|(v, l)| Opt::new(*v, *l)).collect();
        let startup = ui::card(
            "Startup",
            Some("Where the overlay opens and what it does first."),
            vec![
                self.choice_field(C::DefaultMode, "Mode at start", None, modes),
                self.text_field(
                    F::InitialOutput,
                    "Monitor",
                    Some(if cfg!(windows) {
                        "Monitor name, e.g. DISPLAY1. Empty = the focused monitor."
                    } else {
                        "Connector name, e.g. DP-3. Empty = the focused monitor."
                    }),
                    "focused monitor",
                ),
                self.pair_field(
                    (F::InitialX, F::InitialY),
                    ",",
                    "Position",
                    Some("Top-left corner, relative to that monitor."),
                    "px",
                ),
                self.pair_field((F::InitialW, F::InitialH), "×", "Size", None, "px"),
                ui::help(
                    "`translate save-region` (also in the tray menu) stores the overlay's current \
                     spot here. If you leave these four alone, Save keeps whatever is on disk.",
                )
                .into(),
            ],
        );
        let matched = self.form.choice(C::SizeMode) != "fixed";
        let mut size_body = vec![
            ui::segmented(
                vec![
                    ("Match the game's text", Message::Choose(C::SizeMode, "match".into()), matched),
                    ("Fixed size", Message::Choose(C::SizeMode, "fixed".into()), !matched),
                ],
                true,
            ),
            ui::help(if matched {
                "Each translation starts about as big as the text it covers (name plates stay \
                 small, big titles big) and shrinks a little when the English runs long."
            } else {
                "Every translation starts at the size below and shrinks to fit its box."
            })
            .into(),
        ];
        if matched {
            size_body.extend([
                self.slider_field(
                    S::MatchScale,
                    "Scale",
                    Some("English size next to the game's: 1.00 = as tall as its lines."),
                    0.6..=1.2,
                    0.05,
                    |v| format!("{v:.2}×"),
                ),
                self.pair_field(
                    (F::MinTextSize, F::MaxTextSize),
                    "to",
                    "Size range",
                    Some("Matched text stays within this; long English shrinks down to the smallest."),
                    "px",
                ),
                self.num_field(
                    F::TextSize,
                    "Subtitle size",
                    Some("Spoken-line subtitles have no game text to match."),
                    "px",
                ),
            ]);
        } else {
            size_body.extend([
                self.num_field(F::TextSize, "Text size", None, "px"),
                self.num_field(
                    F::MinTextSize,
                    "Smallest text size",
                    Some("Text shrinks from the size above down to this to fit its box."),
                    "px",
                ),
            ]);
        }
        let size = ui::card("Text size", None, size_body);
        let boxes = ui::card(
            "Translation boxes",
            None,
            vec![
                self.color_field(F::TextColor, "Text color", None),
                self.color_field(
                    F::BgColor,
                    "Background",
                    Some("With #rrggbbaa, the last two digits are the opacity (00–ff)."),
                ),
                self.color_field(F::BoxBorder, "Outline", None),
                self.num_field(F::Padding, "Padding", None, "px"),
                self.num_field(F::CornerRadius, "Corner radius", None, "px"),
                self.pair_field(
                    (F::MinBoxW, F::MinBoxH),
                    "×",
                    "Minimum box size",
                    Some("Tiny OCR boxes grow to at least this, so short English stays readable."),
                    "px",
                ),
            ],
        );
        let frame = ui::card(
            "Frame",
            None,
            vec![
                self.color_field(F::BorderActive, "Frame color, translating", None),
                self.color_field(F::BorderFrame, "Frame color, frame only", None),
                self.num_field(F::BorderWidth, "Frame width", None, "px"),
                self.num_field(
                    F::HitBorder,
                    "Grab ring",
                    Some("How far around the frame the mouse can grab it to move or resize."),
                    "px",
                ),
                self.num_field(
                    F::ResizeEdge,
                    "Resize edge",
                    Some("The outer part of the grab ring that resizes instead of moving."),
                    "px",
                ),
            ],
        );
        let behavior = ui::card(
            "Behavior",
            None,
            vec![
                self.flag(
                    B::FollowFocus,
                    "Follow the game window's focus",
                    Some("Hide translations and pause while the game isn't the focused window; resume when it is."),
                ),
                self.num_field(
                    F::AutoHide,
                    "Auto-hide after",
                    Some("Hide the overlay this long after a translation appears. 0 = never."),
                    "s",
                ),
                self.num_field(
                    F::PollMs,
                    "Fallback poll interval",
                    Some(
                        "Only used when per-window capture isn't available: re-capture this often \
                         while translating. 0 = off.",
                    ),
                    "ms",
                ),
            ],
        );
        column![startup, size, boxes, frame, behavior].spacing(ui::PAGE_SPACING).into()
    }

    // ---------------------------------------------------------------------
    // Text & OCR
    // ---------------------------------------------------------------------

    pub(super) fn page_text_ocr(&self) -> El<'_> {
        let lang = self.form.language();
        let en = lang == "en";
        let mut lang_body = vec![
            ui::segmented(
                vec![
                    ("Japanese", Message::Choose(C::OcrLanguage, "ja".into()), lang == "ja"),
                    ("English", Message::Choose(C::OcrLanguage, "en".into()), en),
                    ("Auto (detect per game)", Message::Choose(C::OcrLanguage, "auto".into()), lang == "auto"),
                ],
                true,
            ),
            ui::help(match lang {
                "en" => {
                    "English games: English OCR reads the text and nothing is translated (the \
                     translation model isn't loaded). Use this to dub English games."
                }
                "auto" => {
                    "Decided per game from its first screens: Japanese games are translated, \
                     English ones are only read (for dubbing). Needs both OCR model sets below."
                }
                _ => "Japanese games: MeikiOCR reads the text and the local model translates it to English.",
            })
            .into(),
        ];
        if lang == "auto" && !self.form.flag(B::DecideEnabled) {
            lang_body.push(
                row![
                    ui::tone("Smart decisions is off, so games that look ambiguous can't be settled by the local model.", Tone::Warn),
                    ui::link("Smart decisions →", Message::Nav(Section::Decide)),
                ]
                .spacing(10)
                .align_y(Alignment::Center)
                .into(),
            );
        }
        let lang_card = ui::card("Game language", None, lang_body);
        let mut ja_body = vec![
            self.path_field(F::OcrDet, "Detector", None, "path to meiki_det.onnx"),
            self.path_field(F::OcrRec, "Recognizer", None, "path to meiki_rec.onnx"),
            self.path_field(
                F::OcrRecVertical,
                "Vertical recognizer",
                Some("Optional, for vertical (tategaki) text. Empty = vertical text goes through the recognizer above."),
                "optional",
            ),
        ];
        ja_body.push(ui::link("Download MeikiOCR in Models →", Message::Nav(Section::Models)));
        let ja = ui::card(
            "Japanese OCR (MeikiOCR)",
            Some(match lang {
                "en" => "Not used while the game language is English.",
                "auto" => "Reads Japanese games.",
                _ => "Reads Japanese game text.",
            }),
            ja_body,
        );
        let en_card = ui::card(
            "English OCR",
            Some(match lang {
                "en" => "Reads English game text.",
                "auto" => "Reads English games.",
                _ => "Not used while the game language is Japanese.",
            }),
            vec![
                self.path_field(F::EnDet, "Detector", None, "path to the detector model"),
                self.path_field(F::EnRec, "Recognizer", None, "path to the recognizer model"),
                self.path_field(
                    F::EnDict,
                    "Character list",
                    Some("Comes with the recognizer: a .txt dictionary or its inference.yml."),
                    "path to the character list",
                ),
                ui::link("Download English OCR in Models →", Message::Nav(Section::Models)),
            ],
        );
        let recog = ui::card(
            "Recognition",
            None,
            vec![self.slider_field(
                S::OcrConf,
                "Confidence threshold",
                Some(
                    "Text the OCR is less sure of than this is dropped. Lower it if lines go \
                     missing; raise it if junk boxes appear.",
                ),
                0.0..=1.0,
                0.01,
                |v| format!("{v:.2}"),
            )],
        );
        let page = column![lang_card].spacing(ui::PAGE_SPACING);
        match lang {
            "en" => page.push(en_card).push(recog).push(ja),
            "auto" => page.push(ja).push(en_card).push(recog),
            _ => page.push(ja).push(recog).push(en_card),
        }
        .into()
    }

    // ---------------------------------------------------------------------
    // Translation
    // ---------------------------------------------------------------------

    pub(super) fn page_translation(&self) -> El<'_> {
        let mut page = column![].spacing(ui::PAGE_SPACING);
        if self.form.language() == "en" {
            page = page.push(ui::banner(
                Tone::Info,
                row![
                    ui::label("The game language is English, so nothing is translated and the model isn't loaded."),
                    ui::link("Text & OCR →", Message::Nav(Section::TextOcr)),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            ));
        }
        let mut model = vec![self.path_field(
            F::MtModel,
            "Model file",
            Some("A GGUF file (Qwen3, shisa…). Changing it reloads the model when you save (a few seconds)."),
            "path to a .gguf file",
        )];
        if self.model_choices.len() > 1 {
            let cur = self.form.text(F::MtModel).trim();
            let selected = self.model_choices.iter().find(|o| o.value == cur).cloned();
            model.push(ui::field(
                "Models in this folder",
                Some("Quick switch between models you already have."),
                pick_list(self.model_choices.as_slice(), selected, Message::ModelPicked)
                    .placeholder("Pick another model…")
                    .text_size(ui::LABEL_SIZE)
                    .padding(ui::INPUT_PADDING)
                    .width(Length::Fill),
                None,
                None,
            ));
        }
        model.push(ui::link("Download a model in Models →", Message::Nav(Section::Models)));
        model.push(self.num_field(
            F::MtMaxTokens,
            "Max tokens",
            Some("Upper limit per request; the actual limit scales with the amount of Japanese. Rarely needs changing."),
            "tokens",
        ));
        page = page.push(ui::card("Model", Some("Runs locally on your GPU."), model));

        let status: El<'_> = match self.err(F::Glossary) {
            Some(e) => ui::tone(format!("✕ {e}"), Tone::Bad).into(),
            None => {
                let n = form::parse_glossary(&self.form.glossary).map_or(0, |g| g.len());
                ui::help(format!("{n} entr{}", if n == 1 { "y" } else { "ies" })).into()
            }
        };
        page = page.push(ui::card(
            "Glossary",
            Some(
                "Fixed translations for names and terms. Always used as written, and they win over \
                 names the translator picked up this session.",
            ),
            vec![
                ui::help(
                    "One per line, like  魔王 = Demon Lord.  Blank lines and lines starting with # \
                     are ignored (and not kept).",
                )
                .into(),
                // Above the editor so a problem is visible while typing.
                status,
                text_editor(&self.glossary)
                    .placeholder("晶也 = Akiya")
                    .on_action(Message::GlossaryEdit)
                    .size(ui::LABEL_SIZE)
                    .padding(8)
                    .height(Length::Fixed(220.0))
                    .into(),
            ],
        ));
        page.into()
    }

    // ---------------------------------------------------------------------
    // Voice / Dub
    // ---------------------------------------------------------------------

    pub(super) fn page_voice(&self) -> El<'_> {
        let privacy = ui::banner(
            Tone::Info,
            column![
                ui::strong("Dubbing uses ElevenLabs, a cloud service"),
                ui::help(
                    "Dialogue text leaves this computer only while dubbing is on for a session \
                     (below). Everything else on this page is a preference: changing it sends nothing.",
                ),
            ]
            .spacing(4),
        );

        // Account
        let k = &self.key;
        let state: El<'_> = if let Some(p) = &k.file_problem {
            ui::tone(format!("✕ {p}"), Tone::Bad).into()
        } else if k.env_key {
            ui::tone(
                match &k.saved_hint {
                    Some(h) => format!(
                        "Using ELEVENLABS_API_KEY from the environment; it overrides the saved key ({h})."
                    ),
                    None => "Using ELEVENLABS_API_KEY from the environment.".to_string(),
                },
                Tone::Info,
            )
            .into()
        } else if let Some(h) = &k.saved_hint {
            ui::tone(format!("✓ Key saved: {h}"), Tone::Good).into()
        } else {
            ui::tone("No key saved yet.", Tone::Warn).into()
        };
        let can_save_key = !k.input.trim().is_empty() && !k.busy;
        let key_input = row![
            text_input(
                if k.saved_hint.is_some() { "Paste a new key to replace it" } else { "Paste your API key" },
                &k.input,
            )
            .secure(true)
            .on_input_maybe((!self.locked()).then_some(|s| Message::KeyInput(SecretText(s))))
            .on_submit_maybe(can_save_key.then_some(Message::SaveKey))
            .padding(ui::INPUT_PADDING)
            .size(ui::LABEL_SIZE)
            .width(Length::Fill),
            button(text(if k.saved_hint.is_some() { "Replace key" } else { "Save key" }).size(ui::LABEL_SIZE))
                .style(button::primary)
                .padding([6, 14])
                .on_press_maybe(can_save_key.then_some(Message::SaveKey)),
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        let mut account = vec![
            state,
            ui::field(
                "API key",
                Some("Saved right away to secrets.toml (readable only by you) and never shown again."),
                key_input,
                None,
                None,
            ),
        ];
        if k.saved_hint.is_some() {
            let r: El<'_> = if k.confirm_clear {
                row![
                    ui::tone("Remove the saved key?", Tone::Warn),
                    button(text("Remove").size(ui::LABEL_SIZE))
                        .style(button::danger)
                        .padding([5, 12])
                        .on_press_maybe((!k.busy).then_some(Message::ConfirmClearKey(true))),
                    button(text("Cancel").size(ui::LABEL_SIZE))
                        .style(button::secondary)
                        .padding([5, 12])
                        .on_press(Message::ConfirmClearKey(false)),
                ]
                .spacing(8)
                .align_y(Alignment::Center)
                .into()
            } else {
                button(text("Remove saved key").size(ui::LABEL_SIZE))
                    .style(button::secondary)
                    .padding([5, 12])
                    .on_press_maybe((!k.busy).then_some(Message::ClearKey))
                    .into()
            };
            account.push(r);
        }
        account.push(self.text_field(
            F::ApiBase,
            "API host",
            Some(
                "Empty = https://api.elevenlabs.io. Data-residency accounts use a regional host, \
                 e.g. https://api.us.elevenlabs.io.",
            ),
            "https://api.elevenlabs.io",
        ));
        if k.env_base {
            account.push(ui::tone("ELEVENLABS_API_BASE in the environment overrides this.", Tone::Info).into());
        }
        let account = ui::card("ElevenLabs account", None, account);

        // Speech
        let cur_model = self.form.choice(C::DubModel).to_string();
        let mut models: Vec<Opt> = DUB_MODELS.iter().map(|(id, name, _)| Opt::new(*id, *name)).collect();
        if !models.iter().any(|o| o.value == cur_model) {
            models.push(Opt::new(cur_model.clone(), format!("Other: {cur_model}")));
        }
        let note = DUB_MODELS
            .iter()
            .find(|(id, ..)| *id == cur_model)
            .map_or("A model id not in this list (from config.toml).", |(.., n)| n);
        let speech = ui::card(
            "Speech",
            None,
            vec![
                self.choice_field(C::DubModel, "Model", Some(note), models),
                self.slider_field(S::DubVolume, "Volume", None, 0.0..=1.5, 0.05, |v| {
                    format!("{:.0} %", v * 100.0)
                }),
                self.slider_field(
                    S::DubSpeed,
                    "Speed",
                    Some("Speaking rate; 1.00× is the voice's natural pace."),
                    0.7..=1.2,
                    0.05,
                    |v| format!("{v:.2}×"),
                ),
                self.flag(
                    B::DubInterrupt,
                    "Interrupt for new lines",
                    Some("Cut the current line off when new text appears. Off = lines queue up and play in order."),
                ),
            ],
        );

        // Casting
        let narr_opts = self.voice_opts(Some("Automatic"));
        let narr = self.form.choice(C::Narrator).to_string();
        let narr_sel = selected_voice(&narr_opts, &narr);
        let source = if self.voices.from_daemon {
            format!("{} voices available.", self.voices.list.len())
        } else {
            match &self.voices.note {
                Some(n) => format!("{} built-in voices ({n}).", self.voices.list.len()),
                None => format!("{} built-in voices.", self.voices.list.len()),
            }
        };
        let casting = ui::card(
            "Casting",
            None,
            vec![
                ui::field(
                    "Narrator voice",
                    Some("For lines without a known speaker."),
                    pick_list(narr_opts, narr_sel, |o: Opt| Message::Choose(C::Narrator, o.value))
                        .text_size(ui::LABEL_SIZE)
                        .padding(ui::INPUT_PADDING)
                        .width(Length::Fill),
                    None,
                    None,
                ),
                self.flag(
                    B::AutoCast,
                    "Cast new characters automatically",
                    Some(
                        "When a new character speaks, the local translation model guesses their \
                         gender, age and tone from their lines and picks a fitting voice.",
                    ),
                ),
                row![
                    ui::help(source),
                    Space::new().width(Length::Fill),
                    button(text("Refresh voices").size(ui::HELP_SIZE + 1.0))
                        .style(button::secondary)
                        .padding([4, 10])
                        .on_press_maybe((!self.voices_inflight).then_some(Message::RefreshVoices)),
                ]
                .spacing(10)
                .align_y(Alignment::Center)
                .into(),
                ui::link("Per-game character voices →", Message::Nav(Section::Cast)),
            ],
        );

        column![privacy, self.dub_session_card(), account, speech, casting]
            .spacing(ui::PAGE_SPACING)
            .into()
    }

    // ---------------------------------------------------------------------
    // Character voices
    // ---------------------------------------------------------------------

    pub(super) fn page_cast(&self) -> El<'_> {
        let c = &self.cast;
        if c.games.is_empty() {
            return ui::card(
                "No casts yet",
                None,
                vec![
                    ui::help(
                        "A cast is made per game while dubbing is on (Manual or Auto): characters \
                         get a voice as they speak — automatically when \"Cast new characters \
                         automatically\" is on. Come back here to review and change them.",
                    )
                    .into(),
                    row![
                        button(text("Look again").size(ui::LABEL_SIZE))
                            .style(button::secondary)
                            .padding([5, 12])
                            .on_press(Message::Cast(super::cast_edit::CastMsg::Refresh)),
                        ui::link("Voice / Dub →", Message::Nav(Section::Voice)),
                    ]
                    .spacing(12)
                    .align_y(Alignment::Center)
                    .into(),
                ],
            );
        }
        use super::cast_edit::CastMsg as M;
        let cast = |m: M| Message::Cast(m);

        // Game
        let picker = pick_list(c.games.as_slice(), c.selected_choice(), |g| Message::Cast(M::Select(g)))
            .text_size(ui::LABEL_SIZE)
            .padding(ui::INPUT_PADDING)
            .width(Length::Fill);
        let mut game: Vec<El<'_>> = vec![
            row![
                picker,
                ui::tip(
                    button(text("Reload").size(ui::LABEL_SIZE))
                        .style(button::secondary)
                        .padding([6, 12])
                        .on_press(cast(M::Refresh)),
                    "Re-read the cast files (the daemon adds characters while dubbing).",
                ),
                button(text("Delete cast…").size(ui::LABEL_SIZE))
                    .style(button::danger)
                    .padding([6, 12])
                    .on_press(cast(M::DeleteCast)),
            ]
            .spacing(8)
            .align_y(Alignment::Center)
            .into(),
        ];
        if c.confirm_delete {
            game.push(ui::banner(
                Tone::Bad,
                row![
                    ui::label("Delete this game's whole cast? Characters get new voices the next time they speak.")
                        .width(Length::Fill),
                    button(text("Delete").size(ui::LABEL_SIZE))
                        .style(button::danger)
                        .padding([5, 12])
                        .on_press(cast(M::ConfirmDelete(true))),
                    button(text("Cancel").size(ui::LABEL_SIZE))
                        .style(button::secondary)
                        .padding([5, 12])
                        .on_press(cast(M::ConfirmDelete(false))),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            ));
        }
        if let Some(n) = &c.notice {
            game.push(ui::tone(n.as_str(), Tone::Info).into());
        }
        game.push(ui::field(
            "Display name",
            Some("Just a label for this list."),
            text_input("Game name", &c.edited.display_name)
                .on_input(|s| Message::Cast(M::DisplayName(s)))
                .padding(ui::INPUT_PADDING)
                .size(ui::LABEL_SIZE),
            None,
            None,
        ));
        let narr_opts = self.voice_opts(Some("Same as Voice / Dub"));
        let narr_sel = selected_voice(&narr_opts, &c.edited.narrator_voice_id);
        game.push(ui::field(
            "Narrator for this game",
            None,
            pick_list(narr_opts, narr_sel, |o: Opt| Message::Cast(M::Narrator(o.value)))
                .text_size(ui::LABEL_SIZE)
                .padding(ui::INPUT_PADDING)
                .width(Length::Fill),
            None,
            None,
        ));
        let game = ui::card("Game", None, game);

        // Characters
        let running = self.daemon.running();
        let can_preview = running && self.daemon.dub_on() && self.previewing.is_none();
        let preview_note = if !running {
            "Previews need translate running with dubbing on."
        } else if !self.daemon.dub_on() {
            "Previews need dubbing on for this session (Overview → Manual or Auto). Each one sends a short sample sentence to ElevenLabs."
        } else {
            "Each preview sends a short sample sentence to ElevenLabs."
        };
        let mut chars: Vec<El<'_>> = vec![ui::help(preview_note).into()];
        if c.edited.characters.is_empty() {
            chars.push(ui::help("No characters in this cast.").into());
        }
        let opts = self.voice_opts(None);
        for (name, entry) in &c.edited.characters {
            chars.push(self.character_row(name, entry, &opts, can_preview));
        }
        let removed = c.pending_removals();
        if removed > 0 {
            chars.push(
                ui::tone(
                    format!(
                        "{removed} character{} will be removed when you save.",
                        if removed == 1 { "" } else { "s" }
                    ),
                    Tone::Warn,
                )
                .into(),
            );
        }
        let chars = ui::card(
            "Characters",
            Some(
                "Picking a voice locks it. Locked characters keep their voice; unlocked ones were \
                 cast automatically (their voice may change once, early on, if their gender \
                 turns out otherwise). Characters are told apart by their name plate as the \
                 game shows it; a nickname and a later real name are merged automatically when \
                 the game makes it clear — or merge them here. Changes are written when you save.",
            ),
            chars,
        );
        column![game, chars].spacing(ui::PAGE_SPACING).into()
    }

    fn character_row<'a>(&'a self, name: &'a str, e: &'a CastEntry, opts: &[Opt], can_preview: bool) -> El<'a> {
        use super::cast_edit::CastMsg as M;
        let gender = match e.gender.trim() {
            "" | "unknown" => String::new(),
            g if e.gender_confidence > 0.0 => format!("{g} ({:.0}% sure)", e.gender_confidence * 100.0),
            g => g.to_string(),
        };
        let traits: Vec<&str> = [gender.as_str(), e.age.as_str(), e.tone.as_str()]
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .collect();
        let mut info = if traits.is_empty() { "traits unknown".to_string() } else { traits.join(" · ").replace('_', " ") };
        if e.lines_seen > 0 {
            info.push_str(&format!(" · {} line{}", e.lines_seen, if e.lines_seen == 1 { "" } else { "s" }));
        }
        // The name as translated, and the name plate as the game shows it
        // (the character's key) when they differ.
        let shown = e.name.trim();
        let title = if shown.is_empty() { name.to_string() } else { shown.to_string() };
        let plate = (!shown.is_empty() && shown != name).then(|| format!("「{name}」"));
        let selected = selected_voice(opts, &e.voice_id);
        let n1 = name.to_string();
        let n2 = name.to_string();
        let n3 = name.to_string();
        let n4 = name.to_string();
        let playing = self.previewing.as_deref() == Some(e.voice_id.as_str()) && !e.voice_id.is_empty();
        let play = button(text(if playing { "Playing…" } else { "Preview" }).size(ui::HELP_SIZE + 1.0))
            .style(button::secondary)
            .padding([5, 10])
            .on_press_maybe((can_preview && !e.voice_id.is_empty()).then(|| Message::Preview(e.voice_id.clone())));
        // Two lines (name, then controls) so the voice names fit at any width.
        let controls = row![
            pick_list(opts.to_vec(), selected, move |o: Opt| Message::Cast(M::Voice(n1.clone(), o.value)))
                .placeholder("Choose a voice")
                .text_size(13)
                .padding(5)
                .width(Length::Fill),
            ui::tip(
                checkbox(e.manual)
                    .label("Locked")
                    .text_size(13)
                    .on_toggle(move |b| Message::Cast(M::Manual(n2.clone(), b))),
                "Keep this voice: automatic casting won't change it.",
            ),
            play,
            ui::tip(
                button(text("Remove").size(ui::HELP_SIZE + 1.0))
                    .style(button::text)
                    .padding([5, 6])
                    .on_press(Message::Cast(M::Remove(n3))),
                "Forget this character (they're cast again if they speak).",
            ),
        ]
        .spacing(10)
        .align_y(Alignment::Center);
        let mut head = row![ui::strong(title)].spacing(10).align_y(Alignment::Center);
        if let Some(p) = plate {
            head = head.push(ui::help(p));
        }
        head = head.push(ui::help(info));
        // Same person under another name: merge / unmerge.
        let others: Vec<Opt> = self
            .cast
            .edited
            .characters
            .iter()
            .filter(|(k, _)| k.as_str() != name)
            .map(|(k, o)| {
                let label = if o.name.trim().is_empty() || o.name.trim() == k { k.clone() } else { format!("{} 「{k}」", o.name.trim()) };
                Opt::new(k.clone(), label)
            })
            .collect();
        let mut names = row![].spacing(8).align_y(Alignment::Center);
        let aliases = crate::cast::aliases_of(&self.cast.edited, name);
        if !aliases.is_empty() {
            names = names.push(ui::help("Also known as"));
            for alias in aliases {
                let a = alias.to_string();
                names = names.push(ui::label(alias));
                names = names.push(ui::tip(
                    button(text("Unmerge").size(ui::HELP_SIZE))
                        .style(button::text)
                        .padding([3, 4])
                        .on_press(Message::Cast(M::Unmerge(a))),
                    "Someone else after all: give this name its own voice.",
                ));
            }
        }
        if !others.is_empty() {
            names = names.push(Space::new().width(Length::Fill));
            names = names.push(ui::tip(
                pick_list(others, None::<Opt>, move |o: Opt| Message::Cast(M::MergeInto(n4.clone(), o.value)))
                    .placeholder("Merge into…")
                    .text_size(12)
                    .padding(4),
                "The same person as another character (a nickname, a code name, a misread plate): they'll share that character's voice.",
            ));
        }
        column![head, controls, names].spacing(6).into()
    }

    // ---------------------------------------------------------------------
    // Smart decisions
    // ---------------------------------------------------------------------

    pub(super) fn page_decide(&self) -> El<'_> {
        let on = self.form.flag(B::DecideEnabled);
        let local = ui::banner(
            Tone::Info,
            column![
                ui::strong("Runs only on this computer"),
                ui::help(
                    "Cloudflare's open-weight Clef-flash model, run on your GPU. Nothing is sent \
                     anywhere (unlike dubbing's speech, which ElevenLabs makes).",
                ),
            ]
            .spacing(4),
        );
        let mut model: Vec<El<'_>> = vec![self.flag(
            B::DecideEnabled,
            "Use the local decision model",
            Some(
                "Picks how dubbed lines are delivered, guesses speakers' gender, tells dialogue \
                 from menus, and settles the language of ambiguous games. Loaded only when \
                 needed: about 4.5 GB of VRAM (Q4), plus about 0.9 GB with vision.",
            ),
        )];
        if self.daemon.running()
            && let Some(state) = decide_state(self.daemon.decide.as_deref())
        {
            model.push(ui::kv("Right now", state));
        }
        let quants = vec![
            Opt::new("q4k", "Q4 — about 4.5 GB VRAM (recommended)"),
            Opt::new("q8_0", "Q8 — about 8 GB VRAM, slightly more accurate"),
        ];
        model.extend([
            self.path_field(
                F::DecideModelDir,
                "Model folder",
                Some("The Hugging Face Cloudflare/clef-flash download (holds config.json and joint_head.safetensors)."),
                "path to the clef-flash folder",
            ),
            self.choice_field(
                C::DecideQuant,
                "Precision",
                Some("The weights are compressed when loading; the first load takes about a minute, later ones use the cache."),
                quants,
            ),
            self.flag(
                B::DecideVision,
                "Look at the screen too",
                Some("The model also sees a small screenshot: better dialogue/menu and speaker calls. About +0.9 GB VRAM."),
            ),
            self.num_field(
                F::DecideMaxPixels,
                "Screenshot size limit",
                Some("Screenshots are shrunk to at most this many pixels (230400 = 640×360)."),
                "pixels",
            ),
            self.num_field(
                F::DecideIdle,
                "Unload after",
                Some("Frees the VRAM after this long unused. 0 = keep it loaded."),
                "s",
            ),
            self.path_field(
                F::DecideCacheDir,
                "Cache folder",
                Some("Where the compressed weights are kept so later loads are quick."),
                if cfg!(windows) { "default: %LOCALAPPDATA%\\translate\\cache\\clef" } else { "default: ~/.cache/translate/clef" },
            ),
        ]);
        let model = ui::card("Model", None, model);
        let uses = ui::card(
            "What it decides",
            Some(if on { "Each can be switched off on its own." } else { "Off while the model is switched off above." }),
            vec![
                self.flag(
                    B::DecideEmotion,
                    "Emotion for dubbed lines",
                    Some("Each dubbed line gets a fitting delivery (e.g. cheerful, angry, sad)."),
                ),
                self.flag(
                    B::DecideScreenGate,
                    "Only dub dialogue (Auto mode)",
                    Some("Auto dubbing skips screens the model sees as menus or other non-dialogue text."),
                ),
                ui::help(
                    "Speaker gender for casting and the language of ambiguous games (Text & OCR → \
                     Auto) are decided whenever the model is on.",
                )
                .into(),
            ],
        );
        column![local, model, uses].spacing(ui::PAGE_SPACING).into()
    }

    // ---------------------------------------------------------------------
    // Audio subtitles
    // ---------------------------------------------------------------------

    pub(super) fn page_subtitles(&self) -> El<'_> {
        ui::card(
            "Spoken lines",
            None,
            vec![
                self.flag(
                    B::AudioEnabled,
                    "Translate spoken lines",
                    Some(
                        "Listens to the game's audio, recognizes Japanese speech locally and shows \
                         the translation as subtitles. Uses extra VRAM for the speech model.",
                    ),
                ),
                self.path_field(F::AsrModel, "Speech model", Some("Japanese speech recognition (ASR)."), "path to the model"),
                self.path_field(
                    F::VadModel,
                    "Voice activity model",
                    Some("Optional. Empty = simple loudness-based detection."),
                    "optional",
                ),
                self.text_field(
                    F::AudioSource,
                    "Audio source",
                    Some(if cfg!(windows) {
                        "Part of an app name to record, e.g. the game's. Empty = everything you hear."
                    } else {
                        "Part of a PipeWire node or app name to record, e.g. the game's. Empty = everything you hear."
                    }),
                    "default output",
                ),
            ],
        )
    }

    // ---------------------------------------------------------------------
    // Models
    // ---------------------------------------------------------------------

    pub(super) fn page_models(&self) -> El<'_> {
        let presets = model_download::presets();
        let preset = presets.get(super::preset_index(&self.preset));
        let fills: Vec<&str> = preset
            .map(|p| p.files.iter().filter_map(|f| route_download(f.relative_path)).map(field_name).collect())
            .unwrap_or_default();
        let running = matches!(self.download, DownloadState::Running { .. });
        let mut body: Vec<El<'_>> = vec![ui::field(
            "Model",
            None,
            pick_list(super::preset_choices(), Some(self.preset.clone()), Message::PresetSelected)
                .text_size(ui::LABEL_SIZE)
                .padding(ui::INPUT_PADDING)
                .width(Length::Fill),
            None,
            None,
        )];
        if !fills.is_empty() {
            body.push(ui::help(format!("When finished, fills in: {}.", fills.join(", "))).into());
        }
        let multi = preset.is_some_and(|p| p.files.len() > 1);
        let dest: String = match &self.download_dest {
            Some(p) => p.display().to_string(),
            None => "not chosen yet".into(),
        };
        body.push(ui::field(
            if multi { "Save into folder" } else { "Save as" },
            None,
            row![
                text(dest).size(ui::HELP_SIZE + 1.0).width(Length::Fill),
                button(text("Choose…").size(ui::LABEL_SIZE))
                    .style(button::secondary)
                    .padding([6, 12])
                    .on_press_maybe((!running).then_some(Message::DownloadBrowse)),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
            None,
            None,
        ));
        body.push(
            row![
                button(text("Download").size(ui::LABEL_SIZE))
                    .style(button::primary)
                    .padding([7, 16])
                    .on_press_maybe((!running && self.download_dest.is_some()).then_some(Message::DownloadStart)),
                button(text("Cancel").size(ui::LABEL_SIZE))
                    .style(button::secondary)
                    .padding([7, 16])
                    .on_press_maybe(running.then_some(Message::DownloadCancel)),
            ]
            .spacing(8)
            .into(),
        );
        match &self.download {
            DownloadState::Running { bytes, total } => {
                let pct = match total {
                    Some(t) if *t > 0 => (*bytes as f32 / *t as f32).clamp(0.0, 1.0),
                    _ => 0.0,
                };
                body.push(progress_bar(0.0..=1.0, pct).girth(8).into());
                body.push(
                    ui::help(format!(
                        "{} of {} ({:.1} %)",
                        ui::humanize(*bytes),
                        total.map(ui::humanize).unwrap_or_else(|| "?".into()),
                        pct * 100.0
                    ))
                    .into(),
                );
            }
            DownloadState::PickingPath => body.push(ui::help("Choosing a location…").into()),
            DownloadState::Done(s) => body.push(ui::tone(format!("✓ {s}"), Tone::Good).into()),
            DownloadState::Failed(e) => body.push(ui::tone(format!("✕ {e}"), Tone::Bad).into()),
            DownloadState::Idle => {}
        }
        ui::card(
            "Download",
            Some(
                "Interrupted downloads resume, and files are checked against the server's \
                 checksum when it publishes one.",
            ),
            body,
        )
    }

    // ---------------------------------------------------------------------
    // Advanced
    // ---------------------------------------------------------------------

    pub(super) fn page_advanced(&self) -> El<'_> {
        let debug = ui::card(
            "Debugging",
            None,
            vec![self.flag(
                B::DebugDump,
                debug_dump_label(),
                Some("For troubleshooting OCR. The image shows game text, so leave this off normally."),
            )],
        );

        // Profiles
        let running = self.daemon.running();
        let active = self.daemon.profile.as_deref();
        let mut profiles: Vec<El<'_>> = Vec::new();
        if self.profiles.is_empty() {
            profiles.push(ui::help("No profiles yet.").into());
        }
        for name in &self.profiles {
            let mut r = row![ui::label(name.as_str())].spacing(10).align_y(Alignment::Center);
            if active == Some(name.as_str()) {
                r = r.push(ui::tone("active", Tone::Good));
            }
            r = r.push(Space::new().width(Length::Fill));
            r = r.push(
                button(text("Switch to").size(ui::HELP_SIZE + 1.0))
                    .style(button::secondary)
                    .padding([4, 10])
                    .on_press_maybe(running.then(|| Message::SwitchProfile(name.clone()))),
            );
            profiles.push(r.into());
        }
        if !running && !self.profiles.is_empty() {
            profiles.push(ui::help("Switching needs translate running.").into());
        }
        let exists = self.profiles.iter().any(|p| p == self.profile_name.trim());
        let can_save = !self.profile_name.trim().is_empty() && self.problems.errors.is_empty();
        profiles.push(ui::field(
            "Save as profile",
            Some("Uses the values on screen, unsaved ones included."),
            row![
                text_input("profile name", &self.profile_name)
                    .on_input(Message::ProfileName)
                    .on_submit_maybe(can_save.then_some(Message::SaveProfile))
                    .padding(ui::INPUT_PADDING)
                    .size(ui::LABEL_SIZE)
                    .width(Length::Fill),
                button(text(if exists { "Overwrite" } else { "Save" }).size(ui::LABEL_SIZE))
                    .style(if exists { button::danger } else { button::secondary })
                    .padding([6, 12])
                    .on_press_maybe(can_save.then_some(Message::SaveProfile)),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
            None,
            None,
        ));
        let profiles = ui::card(
            "Profiles",
            Some(
                "A profile is a complete settings file (e.g. one per game). Switching applies it to \
                 the running translate until the next reload or restart; Save here always writes \
                 config.toml.",
            ),
            profiles,
        );

        // Files
        let dir_of = |p: std::path::PathBuf| p.parent().map(|d| d.to_path_buf()).unwrap_or(p);
        let file_row = |name: &'static str, path: std::path::PathBuf, dir: std::path::PathBuf| -> El<'static> {
            row![
                column![ui::label(name), ui::help(path.display().to_string())].spacing(2).width(Length::Fill),
                button(text("Open folder").size(ui::HELP_SIZE + 1.0))
                    .style(button::secondary)
                    .padding([4, 10])
                    .on_press(Message::OpenFolder(dir)),
            ]
            .spacing(10)
            .align_y(Alignment::Center)
            .into()
        };
        let files = ui::card(
            "Files",
            None,
            vec![
                file_row("Settings", config::config_path(), dir_of(config::config_path())),
                file_row(
                    "API key (owner-only file)",
                    config::secrets_path(),
                    dir_of(config::secrets_path()),
                ),
                file_row("Character voices", config::casts_dir(), config::casts_dir()),
                file_row("Profiles", config::profiles_dir(), config::profiles_dir()),
                file_row("Log", crate::ipc::log_path(), dir_of(crate::ipc::log_path())),
            ],
        );

        let keys = ui::card(
            "Keyboard",
            None,
            vec![
                ui::kv("Ctrl+S", "Save".into()),
                ui::kv("Ctrl+PgUp / PgDn", "Previous / next section (also Ctrl+Tab)".into()),
                ui::kv("Alt+1 … Alt+9", "Jump to a section (outside text fields)".into()),
                ui::kv("Tab / Shift+Tab", "Next / previous field".into()),
                ui::kv("Esc", "Dismiss the message at the bottom".into()),
            ],
        );
        column![debug, profiles, files, keys].spacing(ui::PAGE_SPACING).into()
    }
}

/// The debug dump's file. The daemon writes it to `sys::runtime_dir()`.
/// The Linux wording is the old one, kept as it was.
#[cfg(unix)]
fn debug_dump_label() -> &'static str {
    "Save every capture to /tmp/translate-capture.png"
}

#[cfg(windows)]
fn debug_dump_label() -> &'static str {
    static LABEL: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| match crate::sys::runtime_dir() {
        Some(dir) => format!("Save every capture to {}", dir.join("translate-capture.png").display()),
        None => "Save every capture".to_string(),
    });
    LABEL.as_str()
}

/// The daemon's `decide` status word, for people.
fn decide_state(s: Option<&str>) -> Option<String> {
    Some(match s? {
        "off" => "not loaded".to_string(),
        "loading" => "loading…".to_string(),
        "loaded" => "loaded (using VRAM)".to_string(),
        other => other.to_string(),
    })
}

fn voice_label(v: &VoiceInfo) -> String {
    let traits: Vec<String> = [&v.gender, &v.age, &v.accent]
        .into_iter()
        .map(|s| s.trim().replace('_', " "))
        .filter(|s| !s.is_empty())
        .collect();
    let mut l = if v.name.trim().is_empty() { v.id.clone() } else { v.name.trim().to_string() };
    if !traits.is_empty() {
        l.push_str(&format!(" — {}", traits.join(", ")));
    }
    if !v.builtin {
        l.push_str(" (your account)");
    }
    l
}

/// The entry for `id` (an unknown id gets its own entry so it still shows).
fn selected_voice(opts: &[Opt], id: &str) -> Option<Opt> {
    opts.iter().find(|o| o.value == id).cloned().or_else(|| {
        (!id.is_empty()).then(|| {
            let short: String = id.chars().take(8).collect();
            Opt::new(id, format!("Unknown voice ({short}…)"))
        })
    })
}
