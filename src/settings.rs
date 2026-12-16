// Settings window: a standalone iced xdg_toplevel, separate process from
// the daemon. Values are edited as typed and validated live (problems show
// next to their field); Save writes config.toml atomically (plus
// secrets.toml / the edited game cast when those changed) off the UI
// thread, then nudges a running daemon to `reload`. Everything that needs
// the daemon (status, the session's dub mode, voice lists, previews) goes
// through IPC, so the daemon's session dub gate applies: this process
// never talks to ElevenLabs itself. The API key is never shown or logged.

mod cast_edit;
mod daemon;
mod form;
mod pages;
mod ui;

use crate::config::{self, Config};
use crate::model_download::{self, DownloadMsg};
use cast_edit::{CastEditor, CastMsg, CastSave};
use daemon::{DaemonStatus, Voices};
use form::{B, C, F, Form, Problems, S};
use iced::keyboard::{self, Key, key::Named};
use iced::widget::{
    Space, button, column, container, operation, row, rule, scrollable, text, text_editor,
};
use iced::{Alignment, Background, Border, Element, Length, Size, Subscription, Task, Theme};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Duration;
use ui::Tone;

pub fn run() -> Result<(), iced::Error> {
    iced::application(App::new, App::update, App::view)
        .title(App::title)
        .window(iced::window::Settings {
            size: Size::new(1000.0, 740.0),
            min_size: Some(Size::new(780.0, 520.0)),
            // Closing with unsaved changes asks first.
            exit_on_close_request: false,
            #[cfg(unix)]
            platform_specific: iced::window::settings::PlatformSpecific {
                application_id: "translate-settings".into(),
                ..Default::default()
            },
            ..Default::default()
        })
        .subscription(App::subscription)
        .run()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Section {
    Overview,
    Overlay,
    TextOcr,
    Translation,
    Voice,
    Cast,
    Decide,
    Subtitles,
    Models,
    Advanced,
}

impl Section {
    const ALL: [Section; 10] = [
        Section::Overview,
        Section::Overlay,
        Section::TextOcr,
        Section::Translation,
        Section::Voice,
        Section::Cast,
        Section::Decide,
        Section::Subtitles,
        Section::Models,
        Section::Advanced,
    ];

    fn title(self) -> &'static str {
        match self {
            Section::Overview => "Overview",
            Section::Overlay => "Overlay & Capture",
            Section::TextOcr => "Text & OCR",
            Section::Translation => "Translation",
            Section::Voice => "Voice / Dub",
            Section::Cast => "Character voices",
            Section::Decide => "Smart decisions",
            Section::Subtitles => "Audio subtitles",
            Section::Models => "Models",
            Section::Advanced => "Advanced",
        }
    }

    fn blurb(self) -> &'static str {
        match self {
            Section::Overview => "What translate is doing right now, and this session's dubbing.",
            Section::Overlay => "Where the overlay opens, how translations look, and how it behaves.",
            Section::TextOcr => "Which language the game is in and the models that read its text.",
            Section::Translation => "The local model that translates Japanese, and fixed renderings for names and terms.",
            Section::Voice => "Spoken dialogue with ElevenLabs voices (cloud). Preferences only; dubbing itself is switched on per session.",
            Section::Cast => "Which voice each character gets, per game.",
            Section::Decide => {
                "A local model that helps dubbing and language detection. It runs on your GPU; \
                 nothing leaves this computer."
            }
            Section::Subtitles => "Translate spoken lines from the game's audio (local speech recognition).",
            Section::Models => "Download model files. Finished downloads fill in the matching paths.",
            Section::Advanced => "Profiles, debugging and file locations.",
        }
    }

    fn index(self) -> usize {
        Section::ALL.iter().position(|s| *s == self).unwrap_or(0)
    }

    fn step(self, delta: isize) -> Section {
        let n = Section::ALL.len() as isize;
        Section::ALL[(self.index() as isize + delta).rem_euclid(n) as usize]
    }
}

/// Wrapper so a typed API key never shows up in a Debug dump.
#[derive(Clone)]
pub struct SecretText(String);

impl std::fmt::Debug for SecretText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecretText(<redacted>)")
    }
}

#[derive(Debug, Clone)]
pub enum Message {
    Nav(Section),
    Text(F, String),
    Flag(B, bool),
    Slide(S, f32),
    Choose(C, String),
    GlossaryEdit(text_editor::Action),
    Browse(F),
    Picked(F, Option<PathBuf>),
    ModelPicked(Opt),
    // Daemon
    PollStatus,
    StatusLoaded(DaemonStatus),
    SetDubMode(&'static str),
    DubModeSet(Result<String, String>),
    RefreshVoices,
    VoicesLoaded(Voices),
    Preview(String),
    PreviewDone(Result<(), String>),
    // API key (secrets.toml)
    KeyInput(SecretText),
    SaveKey,
    ClearKey,
    ConfirmClearKey(bool),
    KeySaved(Result<&'static str, String>),
    // Casts
    Cast(CastMsg),
    CastDeleted(Result<String, String>),
    // Model downloads
    PresetSelected(Opt),
    DownloadBrowse,
    DownloadPathPicked(Option<PathBuf>),
    DownloadStart,
    DownloadCancel,
    DownloadEvent(DownloadMsg),
    // Profiles / files
    SwitchProfile(String),
    ProfileSwitched(Result<String, String>),
    ProfileName(String),
    SaveProfile,
    ProfileSaved(Result<String, String>),
    OpenFolder(PathBuf),
    // Whole window
    Save,
    Saved(Box<SaveOutcome>),
    Revert,
    Key(keyboard::Event),
    CloseRequested,
    CloseChoice(CloseChoice),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseChoice {
    SaveAndClose,
    Discard,
    KeepEditing,
}

/// A pick-list entry: config value + what the user sees.
#[derive(Debug, Clone)]
pub struct Opt {
    pub value: String,
    pub label: String,
}

impl PartialEq for Opt {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl std::fmt::Display for Opt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label)
    }
}

impl Opt {
    fn new(value: impl Into<String>, label: impl Into<String>) -> Self {
        Self { value: value.into(), label: label.into() }
    }
}

#[derive(Debug, Clone, Default)]
enum DownloadState {
    #[default]
    Idle,
    PickingPath,
    Running { bytes: u64, total: Option<u64> },
    Done(String),
    Failed(String),
}

/// Overlay geometry as written to disk.
#[derive(Debug, Clone)]
pub struct Geometry {
    output: String,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
}

impl Geometry {
    fn of(c: &Config) -> Self {
        let o = &c.overlay;
        Self {
            output: o.initial_output.clone(),
            x: o.initial_x,
            y: o.initial_y,
            w: o.initial_width,
            h: o.initial_height,
        }
    }
}

/// What Save writes, captured on the UI thread.
struct SaveJob {
    cfg: Option<Config>,
    geometry_edited: bool,
    api_base: Option<String>,
    cast: Option<CastSave>,
}

/// Per-file results of a save.
#[derive(Debug, Clone, Default)]
pub struct SaveOutcome {
    config: Option<Result<Geometry, String>>,
    secrets: Option<Result<(), String>>,
    cast: Option<Result<(String, crate::cast::CastFile), String>>,
    /// Some when something was written: Ok(true) = daemon reloaded.
    reload: Option<Result<bool, String>>,
}

/// The form state a save started from, to set the new baseline.
struct SaveSnapshot {
    form: Form,
    cast: Option<CastSave>,
}

/// API key status (never the key itself). No Debug: `input` may hold a
/// key being typed.
#[derive(Default)]
struct KeyState {
    /// "••••1a2b" when a key is saved in secrets.toml.
    saved_hint: Option<String>,
    /// ELEVENLABS_API_KEY is set in this environment (it overrides the file).
    env_key: bool,
    env_base: bool,
    /// secrets.toml exists but couldn't be read.
    file_problem: Option<String>,
    input: String,
    confirm_clear: bool,
    busy: bool,
}

const PAGE_ID: &str = "settings-page";

struct App {
    section: Section,
    /// Config as loaded / last saved: supplies everything the form doesn't edit.
    base_cfg: Config,
    form: Form,
    /// The form as loaded / last saved, for "unsaved changes".
    baseline: Form,
    glossary: text_editor::Content,
    problems: Problems,
    /// config.toml existed but couldn't be parsed: the window shows
    /// defaults, and saving would replace the user's file.
    load_warning: Option<String>,
    key: KeyState,
    daemon: DaemonStatus,
    status_inflight: bool,
    dub_busy: bool,
    voices: Voices,
    voices_inflight: bool,
    /// The daemon's voice list was asked for at least once.
    voices_asked: bool,
    /// Voice being previewed right now.
    previewing: Option<String>,
    cast: CastEditor,
    /// *.gguf files next to the configured model.
    model_choices: Vec<Opt>,
    model_dir: Option<PathBuf>,
    preset: Opt,
    download_dest: Option<PathBuf>,
    download: DownloadState,
    profiles: Vec<String>,
    profile_name: String,
    saving: Option<SaveSnapshot>,
    close_after_save: bool,
    confirm_close: bool,
    /// Last action's result, shown in the footer.
    notice: Option<(Tone, String)>,
    /// The user's Hyprland binds for translate (Overview), and their file.
    #[cfg(unix)]
    shortcuts: Vec<crate::shortcuts::Entry>,
    #[cfg(unix)]
    shortcuts_file: Option<PathBuf>,
}

impl App {
    fn new() -> (Self, Task<Message>) {
        model_download::init_channel();
        let (cfg, warning) = config::load_with_status();
        let presets = preset_choices();
        let mut app = App {
            section: Section::Overview,
            base_cfg: Config::default(),
            form: Form::default(),
            baseline: Form::default(),
            glossary: text_editor::Content::new(),
            problems: Problems::default(),
            load_warning: None,
            key: KeyState::default(),
            daemon: DaemonStatus::default(),
            status_inflight: true,
            dub_busy: false,
            voices: Voices { list: crate::dub::builtin_voices(), from_daemon: false, note: None },
            voices_inflight: false,
            voices_asked: false,
            previewing: None,
            cast: CastEditor::load(None),
            model_choices: Vec::new(),
            model_dir: None,
            preset: presets.into_iter().next().unwrap_or_else(|| Opt::new("0", "")),
            download_dest: None,
            download: DownloadState::Idle,
            profiles: config::list_profiles(),
            profile_name: String::new(),
            saving: None,
            close_after_save: false,
            confirm_close: false,
            notice: None,
            #[cfg(unix)]
            shortcuts: crate::shortcuts::entries(),
            #[cfg(unix)]
            shortcuts_file: crate::shortcuts::config_file(),
        };
        app.load_from(cfg, warning);
        let status = Task::perform(daemon::fetch_status(), Message::StatusLoaded);
        // Started from a hotkey or the tray, the window would open behind
        // the game.
        #[cfg(windows)]
        let status = Task::batch([
            status,
            iced::window::latest().then(|id| match id {
                Some(id) => iced::window::raw_id::<Message>(id).then(|hwnd| {
                    crate::sys::ask_foreground(hwnd);
                    Task::none()
                }),
                None => Task::none(),
            }),
        ]);
        (app, status)
    }

    /// (Re)initialize everything editable from `cfg` + secrets.toml.
    fn load_from(&mut self, cfg: Config, warning: Option<String>) {
        let secrets = read_secrets_file();
        self.key = KeyState {
            saved_hint: secrets
                .as_ref()
                .ok()
                .filter(|s| !s.elevenlabs_api_key.trim().is_empty())
                .map(|s| key_hint(s.elevenlabs_api_key.trim())),
            env_key: env_set("ELEVENLABS_API_KEY"),
            env_base: env_set("ELEVENLABS_API_BASE"),
            file_problem: secrets.as_ref().err().cloned(),
            ..KeyState::default()
        };
        let base = secrets.map(|s| s.elevenlabs_api_base).unwrap_or_default();
        self.form = Form::from_config(&cfg, &base);
        self.baseline = self.form.clone();
        self.glossary = text_editor::Content::with_text(&self.form.glossary);
        self.base_cfg = cfg;
        self.load_warning = warning;
        self.model_dir = None;
        self.refresh_model_choices();
        self.validate();
    }

    fn title(&self) -> String {
        if self.dirty_sections().is_empty() {
            "Translate Settings".to_string()
        } else {
            "Translate Settings • unsaved".to_string()
        }
    }

    fn subscription(&self) -> Subscription<Message> {
        Subscription::batch([
            Subscription::run(download_subscription),
            iced::time::every(Duration::from_secs(3)).map(|_| Message::PollStatus),
            keyboard::listen().map(Message::Key),
            iced::window::close_requests().map(|_| Message::CloseRequested),
        ])
    }

    fn validate(&mut self) {
        self.problems = self.form.build(&self.base_cfg).1;
    }

    fn dirty_sections(&self) -> BTreeSet<Section> {
        let mut s = self.form.dirty_sections(&self.baseline);
        if self.cast.is_dirty() {
            s.insert(Section::Cast);
        }
        s
    }

    fn is_dirty(&self) -> bool {
        !self.dirty_sections().is_empty()
    }

    fn go(&mut self, s: Section) -> Task<Message> {
        if self.section == s {
            return Task::none();
        }
        self.section = s;
        // The daemon adds characters while dubbing: show the current files
        // (unless there are edits to keep).
        if s == Section::Cast && !self.cast.is_dirty() {
            let keep = self.cast.selected.clone();
            self.cast = CastEditor::load(keep.as_deref());
        }
        operation::snap_to(PAGE_ID, operation::RelativeOffset::START)
    }

    fn note(&mut self, tone: Tone, msg: impl Into<String>) {
        self.notice = Some((tone, msg.into()));
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Nav(s) => return self.go(s),
            Message::Text(f, v) => {
                self.notice = None;
                self.form.set_text(f, v);
                if f == F::MtModel {
                    self.refresh_model_choices();
                }
                self.validate();
            }
            Message::Flag(b, v) => {
                self.notice = None;
                self.form.set_flag(b, v);
                self.validate();
            }
            Message::Slide(s, v) => {
                self.notice = None;
                self.form.set_slider(s, v);
                self.validate();
            }
            Message::Choose(c, v) => {
                self.notice = None;
                self.form.set_choice(c, v);
                self.validate();
            }
            Message::GlossaryEdit(action) => {
                let edit = action.is_edit();
                self.glossary.perform(action);
                if edit {
                    self.notice = None;
                    self.form.glossary = self.glossary.text();
                    self.validate();
                }
            }
            Message::Browse(f) => {
                let folder = matches!(f, F::DecideModelDir | F::DecideCacheDir);
                let cur = Path::new(self.form.text(f));
                let start = if folder { Some(cur) } else { cur.parent() }.map(Path::to_path_buf);
                return Task::perform(
                    async move {
                        let mut d = rfd::AsyncFileDialog::new()
                            .set_title(if folder { "Choose folder" } else { "Choose model file" });
                        if let Some(dir) = start.filter(|d| d.is_dir()) {
                            d = d.set_directory(dir);
                        }
                        let picked = if folder { d.pick_folder().await } else { d.pick_file().await };
                        picked.map(|h| h.path().to_path_buf())
                    },
                    move |p| Message::Picked(f, p),
                );
            }
            Message::Picked(f, picked) => {
                if let Some(p) = picked {
                    return self.update(Message::Text(f, p.to_string_lossy().into_owned()));
                }
            }
            Message::ModelPicked(o) => return self.update(Message::Text(F::MtModel, o.value)),

            Message::PollStatus => {
                // Cheap: re-parsed only when the Hyprland config changed.
                #[cfg(unix)]
                {
                    self.shortcuts = crate::shortcuts::entries();
                    self.shortcuts_file = crate::shortcuts::config_file();
                }
                if !self.status_inflight {
                    self.status_inflight = true;
                    return Task::perform(daemon::fetch_status(), Message::StatusLoaded);
                }
            }
            Message::StatusLoaded(st) => {
                self.status_inflight = false;
                let was_running = self.daemon.running();
                let was_dub = self.daemon.dub_mode().to_string();
                self.daemon = st;
                // Voices: the daemon's list once it's up (it may know
                // account voices after dubbing went on), else built-ins.
                let changed = was_running != self.daemon.running()
                    || (self.daemon.running() && was_dub != self.daemon.dub_mode());
                if (changed || !self.voices_asked) && !self.voices_inflight {
                    self.voices_inflight = true;
                    self.voices_asked = true;
                    return Task::perform(
                        daemon::fetch_voices(self.daemon.running()),
                        Message::VoicesLoaded,
                    );
                }
            }
            Message::SetDubMode(mode) => {
                if !crate::dub::supported() {
                    self.note(Tone::Warn, crate::dub::UNSUPPORTED);
                    return Task::none();
                }
                if !self.daemon.running() {
                    self.note(Tone::Warn, "Start translate first: dubbing is set per running session.");
                    return Task::none();
                }
                self.dub_busy = true;
                return Task::perform(daemon::set_dub_mode(mode), Message::DubModeSet);
            }
            Message::DubModeSet(r) => {
                self.dub_busy = false;
                match r {
                    Ok(m) => {
                        self.daemon.dub = Some(m.clone());
                        let msg = match m.as_str() {
                            "off" => "Dubbing is off: nothing is sent to ElevenLabs.".to_string(),
                            m => format!("Dubbing set to {m} for this session."),
                        };
                        self.note(Tone::Good, msg);
                    }
                    Err(e) => self.note(Tone::Bad, format!("Couldn't change dubbing: {e}")),
                }
                self.status_inflight = true;
                return Task::perform(daemon::fetch_status(), Message::StatusLoaded);
            }
            Message::RefreshVoices => {
                if !self.voices_inflight {
                    self.voices_inflight = true;
                    return Task::perform(
                        daemon::fetch_voices(self.daemon.running()),
                        Message::VoicesLoaded,
                    );
                }
            }
            Message::VoicesLoaded(v) => {
                self.voices_inflight = false;
                self.voices = v;
            }
            Message::Preview(id) => {
                if !self.daemon.running() || !self.daemon.dub_on() {
                    self.note(Tone::Warn, "Previews need dubbing on (Manual or Auto) in a running session.");
                    return Task::none();
                }
                if self.previewing.is_some() {
                    return Task::none();
                }
                self.previewing = Some(id.clone());
                return Task::perform(daemon::preview(id), Message::PreviewDone);
            }
            Message::PreviewDone(r) => {
                self.previewing = None;
                match r {
                    Ok(()) => self.note(Tone::Good, "Preview played."),
                    Err(e) => self.note(Tone::Bad, format!("Preview failed: {e}")),
                }
            }

            Message::KeyInput(SecretText(s)) => {
                self.key.input = s;
                self.key.confirm_clear = false;
            }
            Message::SaveKey => {
                // Cleared right away, whatever happens next.
                let typed = std::mem::take(&mut self.key.input);
                let key = typed.trim().to_string();
                if key.is_empty() {
                    self.note(Tone::Warn, "Paste your ElevenLabs API key first.");
                    return Task::none();
                }
                if key.chars().any(|c| c.is_whitespace() || c.is_control()) {
                    self.note(Tone::Bad, "That doesn't look like an API key (it contains spaces). Nothing was saved.");
                    return Task::none();
                }
                self.key.busy = true;
                // The daemon reads secrets.toml per request: no reload needed.
                return Task::perform(
                    daemon::off_thread(move || {
                        write_secrets(|s| s.elevenlabs_api_key = key)?;
                        Ok("saved")
                    }),
                    |r| Message::KeySaved(r.unwrap_or_else(|| Err("internal error (worker thread)".into()))),
                );
            }
            Message::ClearKey => self.key.confirm_clear = true,
            Message::ConfirmClearKey(yes) => {
                self.key.confirm_clear = false;
                if yes {
                    self.key.busy = true;
                    return Task::perform(
                        daemon::off_thread(move || {
                            write_secrets(|s| s.elevenlabs_api_key.clear())?;
                            Ok("removed")
                        }),
                        |r| Message::KeySaved(r.unwrap_or_else(|| Err("internal error (worker thread)".into()))),
                    );
                }
            }
            Message::KeySaved(r) => {
                self.key.busy = false;
                match r {
                    Ok(what) => {
                        let secrets = read_secrets_file();
                        self.key.saved_hint = secrets
                            .as_ref()
                            .ok()
                            .filter(|s| !s.elevenlabs_api_key.trim().is_empty())
                            .map(|s| key_hint(s.elevenlabs_api_key.trim()));
                        self.key.file_problem = secrets.err();
                        self.note(Tone::Good, format!("API key {what} (secrets.toml, readable only by you)."));
                    }
                    Err(e) => self.note(Tone::Bad, format!("API key not saved: {e}")),
                }
            }

            Message::Cast(m) => {
                self.notice = None;
                if self.cast.update(m) {
                    let Some(key) = self.cast.selected.clone() else {
                        return Task::none();
                    };
                    return Task::perform(
                        daemon::off_thread(move || cast_edit::delete(&key).map(|()| key)),
                        |r| Message::CastDeleted(r.unwrap_or_else(|| Err("internal error (worker thread)".into()))),
                    );
                }
            }
            Message::CastDeleted(r) => match r {
                Ok(_) => {
                    self.cast = CastEditor::load(None);
                    self.note(Tone::Good, "Cast deleted.");
                }
                Err(e) => self.note(Tone::Bad, e),
            },

            Message::PresetSelected(o) => self.preset = o,
            Message::DownloadBrowse => {
                let presets = model_download::presets();
                let preset = presets.get(preset_index(&self.preset));
                let multi = preset.is_some_and(|p| p.files.len() > 1);
                let default_name = preset.and_then(|p| p.files.first()).map(|f| f.relative_path.to_string());
                self.download = DownloadState::PickingPath;
                return Task::perform(
                    async move {
                        if multi {
                            rfd::AsyncFileDialog::new()
                                .set_title("Choose a folder for the model files")
                                .pick_folder()
                                .await
                                .map(|h| h.path().to_path_buf())
                        } else {
                            let mut d = rfd::AsyncFileDialog::new().set_title("Save model file as");
                            if let Some(n) = default_name {
                                d = d.set_file_name(&n);
                            }
                            d.save_file().await.map(|h| h.path().to_path_buf())
                        }
                    },
                    Message::DownloadPathPicked,
                );
            }
            Message::DownloadPathPicked(p) => {
                if p.is_some() {
                    self.download_dest = p;
                }
                self.download = DownloadState::Idle;
            }
            Message::DownloadStart => {
                let Some(dest) = self.download_dest.clone() else {
                    self.note(Tone::Warn, "Choose where to save it first.");
                    return Task::none();
                };
                let presets = model_download::presets();
                let Some(preset) = presets.get(preset_index(&self.preset)) else {
                    return Task::none();
                };
                let multi = preset.files.len() > 1;
                let items: Vec<(String, PathBuf)> = preset
                    .files
                    .iter()
                    .map(|f| {
                        let path = if multi { dest.join(f.relative_path) } else { dest.clone() };
                        (f.url.to_string(), path)
                    })
                    .collect();
                self.download = DownloadState::Running { bytes: 0, total: Some(preset.approx_size) };
                model_download::start_bundle(items);
            }
            Message::DownloadCancel => {
                model_download::cancel();
                self.note(Tone::Info, "Cancelling… the partial file is kept so the download can resume.");
            }
            Message::DownloadEvent(ev) => match ev {
                DownloadMsg::Progress { bytes, total } => {
                    self.download = DownloadState::Running { bytes, total };
                }
                DownloadMsg::Done(paths) => {
                    let mut applied = Vec::new();
                    for p in &paths {
                        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                        if let Some(f) = route_download(name) {
                            self.form.set_text(f, p.to_string_lossy().into_owned());
                            applied.push(field_name(f));
                        }
                    }
                    self.refresh_model_choices();
                    self.validate();
                    let n = paths.len();
                    let files = format!("{n} file{}", if n == 1 { "" } else { "s" });
                    let summary = if applied.is_empty() {
                        format!("Downloaded {files}.")
                    } else {
                        format!("Downloaded {files} and filled in: {}. Save to use them.", applied.join(", "))
                    };
                    self.note(Tone::Good, summary.clone());
                    self.download = DownloadState::Done(summary);
                }
                DownloadMsg::Error(e) => {
                    self.note(Tone::Bad, format!("Download failed: {e}"));
                    self.download = DownloadState::Failed(e);
                }
            },

            Message::SwitchProfile(name) => {
                if !self.daemon.running() {
                    self.note(Tone::Warn, "Start translate first: profiles switch the running daemon.");
                    return Task::none();
                }
                return Task::perform(daemon::switch_profile(name), Message::ProfileSwitched);
            }
            Message::ProfileSwitched(r) => {
                match r {
                    Ok(n) => self.note(Tone::Good, format!("Switched the running daemon to profile \"{n}\".")),
                    Err(e) => self.note(Tone::Bad, format!("Couldn't switch profile: {e}")),
                }
                self.status_inflight = true;
                return Task::perform(daemon::fetch_status(), Message::StatusLoaded);
            }
            Message::ProfileName(s) => self.profile_name = s,
            Message::SaveProfile => {
                let name = self.profile_name.trim().to_string();
                if let Err(e) = check_profile_name(&name) {
                    self.note(Tone::Bad, e);
                    return Task::none();
                }
                let (Some(cfg), _) = self.form.build(&self.base_cfg) else {
                    self.note(Tone::Bad, "Fix the highlighted fields first.");
                    return Task::none();
                };
                return Task::perform(
                    daemon::off_thread(move || write_profile(&name, &cfg).map(|()| name)),
                    |r| Message::ProfileSaved(r.unwrap_or_else(|| Err("internal error (worker thread)".into()))),
                );
            }
            Message::ProfileSaved(r) => match r {
                Ok(n) => {
                    self.profiles = config::list_profiles();
                    self.profile_name.clear();
                    self.note(Tone::Good, format!("Saved these settings as profile \"{n}\"."));
                }
                Err(e) => self.note(Tone::Bad, format!("Profile not saved: {e}")),
            },
            Message::OpenFolder(dir) => {
                let _ = std::fs::create_dir_all(&dir);
                if let Err(e) = crate::sys::open_path(&dir) {
                    self.note(Tone::Bad, format!("Couldn't open the folder: {e}"));
                }
            }

            Message::Save => return self.save(),
            Message::Saved(outcome) => return self.saved(*outcome),
            Message::Revert => {
                if self.saving.is_some() {
                    return Task::none();
                }
                let (cfg, warning) = config::load_with_status();
                self.load_from(cfg, warning);
                let keep = self.cast.selected.clone();
                self.cast = CastEditor::load(keep.as_deref());
                self.profiles = config::list_profiles();
                self.confirm_close = false;
                self.note(Tone::Info, "Reverted to what's saved on disk.");
            }
            Message::Key(ev) => return self.key_event(ev),
            Message::CloseRequested => {
                let downloading = matches!(self.download, DownloadState::Running { .. });
                if self.is_dirty() || downloading {
                    self.confirm_close = true;
                } else {
                    return iced::exit();
                }
            }
            Message::CloseChoice(c) => {
                self.confirm_close = false;
                match c {
                    CloseChoice::Discard => return iced::exit(),
                    CloseChoice::KeepEditing => {}
                    CloseChoice::SaveAndClose => {
                        if !self.is_dirty() {
                            return iced::exit();
                        }
                        self.close_after_save = true;
                        let t = self.save();
                        if self.saving.is_none() {
                            // Validation stopped it: stay open.
                            self.close_after_save = false;
                        }
                        return t;
                    }
                }
            }
        }
        Task::none()
    }

    fn key_event(&mut self, ev: keyboard::Event) -> Task<Message> {
        let keyboard::Event::KeyPressed { key, modifiers, .. } = ev else {
            return Task::none();
        };
        let ctrl = modifiers.command();
        match key.as_ref() {
            Key::Character("s") if ctrl => return self.update(Message::Save),
            Key::Named(Named::Tab) if ctrl => {
                let s = self.section.step(if modifiers.shift() { -1 } else { 1 });
                return self.go(s);
            }
            Key::Named(Named::PageDown) if ctrl => return self.go(self.section.step(1)),
            Key::Named(Named::PageUp) if ctrl => return self.go(self.section.step(-1)),
            Key::Named(Named::Tab) => {
                return if modifiers.shift() {
                    operation::focus_previous()
                } else {
                    operation::focus_next()
                };
            }
            Key::Character(c) if modifiers.alt() => {
                if let Some(d) = c.parse::<usize>().ok().filter(|d| (1..=Section::ALL.len()).contains(d)) {
                    return self.go(Section::ALL[d - 1]);
                }
            }
            Key::Named(Named::Escape) => {
                if self.confirm_close {
                    self.confirm_close = false;
                } else {
                    self.notice = None;
                }
            }
            _ => {}
        }
        Task::none()
    }

    fn save(&mut self) -> Task<Message> {
        if self.saving.is_some() {
            return Task::none();
        }
        let (cfg, problems) = self.form.build(&self.base_cfg);
        self.problems = problems;
        let Some(cfg) = cfg else {
            let first = self.problems.errors.keys().map(|f| f.section()).min();
            let n = self.problems.errors.len();
            self.note(
                Tone::Bad,
                format!("Not saved: {n} field{} need{} fixing.", if n == 1 { "" } else { "s" }, if n == 1 { "s" } else { "" }),
            );
            return first.map_or(Task::none(), |s| self.go(s));
        };
        // A config.toml that didn't parse is replaced even without edits.
        let config_dirty = self.form.config_differs(&self.baseline) || self.load_warning.is_some();
        let api_base = (self.form.text(F::ApiBase) != self.baseline.text(F::ApiBase))
            .then(|| self.form.text(F::ApiBase).trim().to_string());
        let cast = self.cast.pending_save();
        if !config_dirty && api_base.is_none() && cast.is_none() {
            self.note(Tone::Info, "Nothing to save.");
            return Task::none();
        }
        let job = SaveJob {
            geometry_edited: self.form.geometry_differs(&self.baseline),
            cfg: config_dirty.then_some(cfg),
            api_base,
            cast: cast.clone(),
        };
        self.saving = Some(SaveSnapshot { form: self.form.clone(), cast });
        self.notice = None;
        Task::perform(
            async move { daemon::off_thread(move || save_blocking(job)).await.unwrap_or_default() },
            |o| Message::Saved(Box::new(o)),
        )
    }

    fn saved(&mut self, out: SaveOutcome) -> Task<Message> {
        let Some(snap) = self.saving.take() else {
            return Task::none();
        };
        let mut errors = Vec::new();
        let mut base = self.baseline.clone();
        let mut wrote = false;
        if let Some(r) = out.config {
            match r {
                Ok(g) => {
                    wrote = true;
                    // Everything config.toml holds is now the snapshot,
                    // with the geometry actually written (possibly the
                    // daemon's newer one from disk).
                    let api = base.text(F::ApiBase).to_string();
                    base = snap.form.clone();
                    base.set_text(F::ApiBase, api);
                    for (f, v) in [
                        (F::InitialOutput, g.output.clone()),
                        (F::InitialX, g.x.to_string()),
                        (F::InitialY, g.y.to_string()),
                        (F::InitialW, g.w.to_string()),
                        (F::InitialH, g.h.to_string()),
                    ] {
                        // Untouched since the save started: show what's on disk.
                        if self.form.text(f) == snap.form.text(f) {
                            self.form.set_text(f, v.clone());
                        }
                        base.set_text(f, v);
                    }
                    if let (Some(c), _) = base.build(&self.base_cfg) {
                        self.base_cfg = c;
                    }
                    self.load_warning = None;
                }
                Err(e) => errors.push(format!("config.toml: {e}")),
            }
        }
        if let Some(r) = out.secrets {
            match r {
                Ok(()) => {
                    wrote = true;
                    base.set_text(F::ApiBase, snap.form.text(F::ApiBase).to_string());
                }
                Err(e) => errors.push(format!("secrets.toml: {e}")),
            }
        }
        if let Some(r) = out.cast {
            match r {
                Ok((key, file)) => {
                    wrote = true;
                    if let Some(c) = &snap.cast {
                        self.cast.saved(&key, &c.edited, file);
                    }
                }
                Err(e) => errors.push(format!("cast: {e}")),
            }
        }
        self.baseline = base;
        self.validate();

        let applied = match out.reload {
            Some(Ok(true)) => " and applied",
            Some(Ok(false)) => " (translate isn't running: used when it next starts)",
            Some(Err(_)) => " but the running daemon didn't take the reload",
            None => "",
        };
        if errors.is_empty() {
            self.note(Tone::Good, format!("Saved{applied}."));
            if self.close_after_save {
                return iced::exit();
            }
        } else {
            self.close_after_save = false;
            let lead = if wrote { "Partly saved" } else { "Not saved" };
            self.note(Tone::Bad, format!("{lead}: {}", errors.join("; ")));
        }
        Task::none()
    }

    /// Re-list *.gguf next to the configured model when its folder changes.
    fn refresh_model_choices(&mut self) {
        let dir = Path::new(self.form.text(F::MtModel).trim())
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .map(Path::to_path_buf);
        if dir == self.model_dir && !self.model_choices.is_empty() {
            return;
        }
        self.model_choices = dir.as_deref().map(scan_models).unwrap_or_default();
        self.model_dir = dir;
    }

    fn view(&self) -> Element<'_, Message> {
        let header = column![
            text(self.section.title()).size(ui::TITLE_SIZE).font(ui::BOLD),
            ui::help(self.section.blurb()).size(13.0),
        ]
        .spacing(4);
        let mut content = column![header].spacing(ui::PAGE_SPACING);
        if let Some(w) = &self.load_warning {
            let body = if self.section == Section::Overview {
                column![
                    ui::strong("config.toml couldn't be read"),
                    ui::help(w.as_str()),
                    ui::help("You're looking at defaults. Saving replaces config.toml with what you see here."),
                ]
            } else {
                column![ui::help("config.toml couldn't be read, so these are defaults (details in Overview).")]
            };
            content = content.push(ui::banner(Tone::Warn, body.spacing(4)));
        }
        content = content.push(self.page());
        let page = scrollable(
            container(container(content).max_width(860))
                .center_x(Length::Fill)
                .padding(iced::Padding { top: 22.0, bottom: 28.0, left: 28.0, right: 28.0 }),
        )
        .id(PAGE_ID)
        .height(Length::Fill);

        let main = column![page, self.footer()].width(Length::Fill);
        row![self.sidebar(), rule::vertical(1), main].into()
    }

    fn page(&self) -> Element<'_, Message> {
        let page = self.page_of_section();
        if !self.locked() {
            return page;
        }
        let what = match self.section {
            Section::Subtitles => "Voice subtitles aren't supported on Windows yet.",
            _ => crate::dub::UNSUPPORTED,
        };
        let page = column![ui::banner(Tone::Warn, ui::label(what)), page].spacing(ui::PAGE_SPACING);
        // Shown, but nothing on it reacts: every message becomes "stay here".
        let here = self.section;
        Element::from(page).map(move |_| Message::Nav(here))
    }

    fn page_of_section(&self) -> Element<'_, Message> {
        match self.section {
            Section::Overview => self.page_overview(),
            Section::Overlay => self.page_overlay(),
            Section::TextOcr => self.page_text_ocr(),
            Section::Translation => self.page_translation(),
            Section::Voice => self.page_voice(),
            Section::Cast => self.page_cast(),
            Section::Decide => self.page_decide(),
            Section::Subtitles => self.page_subtitles(),
            Section::Models => self.page_models(),
            Section::Advanced => self.page_advanced(),
        }
    }

    fn sidebar(&self) -> Element<'_, Message> {
        let dirty = self.dirty_sections();
        let errs = self.problems.error_sections();
        let mut nav = column![].spacing(2);
        for s in Section::ALL {
            let marker = if errs.contains(&s) {
                Some(Tone::Bad)
            } else if dirty.contains(&s) {
                Some(Tone::Info)
            } else {
                None
            };
            nav = nav.push(ui::nav_item(s.title(), s == self.section, marker, s == Section::Cast, Message::Nav(s)));
        }
        let (dot, state) = match &self.daemon.state {
            daemon::DaemonState::Running => (Tone::Good, "Running".to_string()),
            daemon::DaemonState::Starting => (Tone::Info, "Starting…".to_string()),
            daemon::DaemonState::Stopped => (Tone::Warn, "Not running".to_string()),
            daemon::DaemonState::Unknown => (Tone::Info, "Checking…".to_string()),
            daemon::DaemonState::Error(_) => (Tone::Bad, "Not answering".to_string()),
        };
        let mut chip = column![row![ui::tone("●", dot).size(10.0), text(state).size(ui::HELP_SIZE + 1.0)]
            .spacing(6)
            .align_y(Alignment::Center)]
        .spacing(2);
        if self.daemon.running() {
            let dub = match self.daemon.dub_mode() {
                "manual" => "Dubbing: Manual",
                "auto" => "Dubbing: Auto",
                _ => "Dubbing: Off",
            };
            chip = chip.push(ui::help(dub));
        }
        let head = column![text("translate").size(18).font(ui::BOLD), ui::help("Settings")].spacing(0);
        let body = column![
            container(head).padding(iced::Padding { top: 4.0, bottom: 14.0, left: 12.0, right: 0.0 }),
            nav,
            Space::new().height(Length::Fill),
            container(chip).padding(iced::Padding { top: 0.0, bottom: 4.0, left: 12.0, right: 0.0 }),
        ];
        container(body)
            .width(Length::Fixed(214.0))
            .height(Length::Fill)
            .padding(10)
            .style(|theme: &Theme| container::Style {
                background: Some(Background::Color(theme.extended_palette().background.weakest.color)),
                ..container::Style::default()
            })
            .into()
    }

    fn footer(&self) -> Element<'_, Message> {
        let bar_style = |theme: &Theme| {
            let p = theme.extended_palette();
            container::Style {
                background: Some(Background::Color(p.background.weakest.color)),
                border: Border { color: p.background.weak.color, width: 1.0, radius: 0.0.into() },
                ..container::Style::default()
            }
        };
        if self.confirm_close {
            let downloading = matches!(self.download, DownloadState::Running { .. });
            let what = match (self.is_dirty(), downloading) {
                (true, true) => "You have unsaved changes, and a download is running (it resumes next time).",
                (true, false) => "You have unsaved changes.",
                _ => "A download is still running. Closing stops it; it resumes next time.",
            };
            let mut r = row![ui::strong(what), Space::new().width(Length::Fill)]
                .spacing(10)
                .align_y(Alignment::Center);
            r = r.push(
                button(text("Keep editing").size(ui::LABEL_SIZE))
                    .style(button::secondary)
                    .on_press(Message::CloseChoice(CloseChoice::KeepEditing)),
            );
            r = r.push(
                button(text(if self.is_dirty() { "Discard and close" } else { "Close" }).size(ui::LABEL_SIZE))
                    .style(button::danger)
                    .on_press(Message::CloseChoice(CloseChoice::Discard)),
            );
            if self.is_dirty() {
                let ok = self.problems.errors.is_empty();
                r = r.push(
                    button(text("Save and close").size(ui::LABEL_SIZE))
                        .style(button::primary)
                        .on_press_maybe(ok.then_some(Message::CloseChoice(CloseChoice::SaveAndClose))),
                );
            }
            return container(r).padding([12, 20]).width(Length::Fill).style(bar_style).into();
        }

        let dirty = self.dirty_sections();
        let n_err = self.problems.errors.len();
        let state: Element<'_, Message> = if self.saving.is_some() {
            ui::tone("Saving…", Tone::Info).into()
        } else if n_err > 0 {
            ui::tone(
                format!("{n_err} field{} to fix before saving", if n_err == 1 { "" } else { "s" }),
                Tone::Bad,
            )
            .into()
        } else if !dirty.is_empty() {
            let names: Vec<&str> = dirty.iter().map(|s| s.title()).collect();
            ui::tone(format!("● Unsaved changes: {}", names.join(", ")), Tone::Info).into()
        } else if self.load_warning.is_some() {
            ui::tone("config.toml is invalid: Save replaces it with these values", Tone::Warn).into()
        } else {
            ui::help("No unsaved changes").size(13.0).into()
        };
        let mut left = column![state].spacing(3);
        if let Some((t, msg)) = &self.notice {
            left = left.push(ui::tone(msg.as_str(), *t));
        }
        let can_save =
            (!dirty.is_empty() || self.load_warning.is_some()) && n_err == 0 && self.saving.is_none();
        let revert = ui::tip(
            button(text("Revert").size(ui::LABEL_SIZE))
                .style(button::secondary)
                .padding([8, 16])
                .on_press_maybe((!dirty.is_empty() && self.saving.is_none()).then_some(Message::Revert)),
            "Discard unsaved changes and reload what's on disk.",
        );
        let save = ui::tip(
            button(text("Save").size(ui::LABEL_SIZE).font(ui::BOLD))
                .style(button::primary)
                .padding([8, 22])
                .on_press_maybe(can_save.then_some(Message::Save)),
            "Write the settings and apply them to the running daemon (Ctrl+S).",
        );
        let r = row![left.width(Length::Fill), revert, save].spacing(10).align_y(Alignment::Center);
        container(r).padding([12, 20]).width(Length::Fill).style(bar_style).into()
    }
}

/// Writes in order config → secrets → cast, then one `reload` if anything
/// was written. Runs on a worker thread.
fn save_blocking(job: SaveJob) -> SaveOutcome {
    let mut out = SaveOutcome::default();
    if let Some(mut cfg) = job.cfg {
        // Geometry untouched in this window: the on-disk values win (the
        // daemon's save-region may have updated them since we loaded).
        if !job.geometry_edited
            && let Some(o) = config::load_saved_overlay()
        {
            cfg.overlay.initial_output = o.initial_output;
            (cfg.overlay.initial_x, cfg.overlay.initial_y) = (o.initial_x, o.initial_y);
            (cfg.overlay.initial_width, cfg.overlay.initial_height) = (o.initial_width, o.initial_height);
        }
        out.config = Some(config::save(&cfg).map(|()| Geometry::of(&cfg)).map_err(|e| format!("{e:#}")));
    }
    if let Some(base) = job.api_base {
        out.secrets = Some(write_secrets(|s| s.elevenlabs_api_base = base));
    }
    if let Some(c) = &job.cast {
        out.cast = Some(
            cast_edit::save_merged(c)
                .map(|f| (c.key.clone(), f))
                .map_err(|e| format!("{e:#}")),
        );
    }
    let wrote = out.config.as_ref().is_some_and(Result::is_ok)
        || out.secrets.as_ref().is_some_and(Result::is_ok)
        || out.cast.as_ref().is_some_and(Result::is_ok);
    if wrote {
        out.reload = Some(daemon::reload_blocking());
    }
    out
}

fn env_set(var: &str) -> bool {
    std::env::var(var).is_ok_and(|v| !v.trim().is_empty())
}

/// secrets.toml as stored (without environment overrides, so saving never
/// copies an env key into the file). Missing = empty. Errors never quote
/// the file (it holds the key).
fn read_secrets_file() -> Result<config::Secrets, String> {
    let path = config::secrets_path();
    match std::fs::read_to_string(&path) {
        Ok(body) => toml::from_str(&body)
            .map_err(|_| format!("{} isn't valid TOML; fix or delete it", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(config::Secrets::default()),
        Err(e) => Err(format!("can't read {}: {}", path.display(), e.kind())),
    }
}

/// Read-modify-write secrets.toml (atomic, 0600).
fn write_secrets(edit: impl FnOnce(&mut config::Secrets)) -> Result<(), String> {
    let mut s = read_secrets_file()?;
    edit(&mut s);
    config::save_secrets(&s).map_err(|e| format!("{e:#}"))
}

/// "••••1a2b" (the last four only for keys long enough to stay secret).
fn key_hint(key: &str) -> String {
    let n = key.chars().count();
    if n >= 16 {
        let last: String = key.chars().skip(n - 4).collect();
        format!("••••{last}")
    } else {
        "••••".to_string()
    }
}

fn check_profile_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("Type a profile name first.".into());
    }
    if name.len() > 64
        || name.starts_with('.')
        || !name.chars().all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.' | ' '))
    {
        return Err("Profile names may use letters, digits, spaces, '-', '_' and '.'.".into());
    }
    Ok(())
}

/// Write profiles/NAME.toml atomically (tmp + fsync + rename).
fn write_profile(name: &str, cfg: &Config) -> Result<(), String> {
    use std::io::Write;
    let dir = config::profiles_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let path = config::profile_path(name);
    let body = toml::to_string_pretty(cfg).map_err(|e| e.to_string())?;
    let tmp = dir.join(format!(".{name}.toml.tmp.{}", std::process::id()));
    let res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(body.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, &path)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res.map_err(|e| format!("write {}: {e}", path.display()))
}

fn preset_choices() -> Vec<Opt> {
    model_download::presets()
        .iter()
        .enumerate()
        .map(|(i, p)| Opt::new(i.to_string(), p.label))
        .collect()
}

fn preset_index(o: &Opt) -> usize {
    o.value.parse().unwrap_or(0)
}

/// *.gguf files in `dir`, labelled with their download preset when known.
fn scan_models(dir: &Path) -> Vec<Opt> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<Opt> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
        .filter(|p| p.is_file())
        .map(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
            let preset = model_download::presets()
                .iter()
                .find(|pr| pr.files.iter().any(|f| f.relative_path == name));
            let size = std::fs::metadata(&p).map(|m| ui::humanize(m.len())).unwrap_or_default();
            let label = match preset {
                Some(pr) => format!("{name}  ({size}) — {}", pr.label.split("  (").next().unwrap_or(pr.label).trim()),
                None => format!("{name}  ({size})"),
            };
            Opt::new(p.to_string_lossy(), label)
        })
        .collect();
    out.sort_by(|a, b| a.label.cmp(&b.label));
    out
}

/// Which field a downloaded file fills in, by file name.
fn route_download(name: &str) -> Option<F> {
    let n = name.to_ascii_lowercase();
    // English OCR files (PaddleOCR): an "en"/"english"/"ppocr" hint in the
    // name, then det / rec / character list.
    let english = n.starts_with("en_")
        || n.starts_with("en-")
        || ["english", "ppocr", "pp-ocr", "pp_ocr", "paddle"].iter().any(|h| n.contains(h));
    let dict = n.contains("dict")
        || n.contains("keys")
        || [".txt", ".yml", ".yaml"].iter().any(|e| n.ends_with(e));
    Some(match n.as_str() {
        _ if n.ends_with(".gguf") => F::MtModel,
        "meiki_det.onnx" => F::OcrDet,
        "meiki_rec.onnx" => F::OcrRec,
        "meiki_rec_vertical.onnx" => F::OcrRecVertical,
        _ if english && dict => F::EnDict,
        _ if english && n.contains("det") => F::EnDet,
        _ if english && n.contains("rec") => F::EnRec,
        _ => return None,
    })
}

fn field_name(f: F) -> &'static str {
    match f {
        F::MtModel => "translation model",
        F::OcrDet => "Japanese detector",
        F::OcrRec => "Japanese recognizer",
        F::OcrRecVertical => "vertical recognizer",
        F::EnDet => "English detector",
        F::EnRec => "English recognizer",
        F::EnDict => "English dictionary",
        _ => "path",
    }
}

fn download_subscription() -> impl futures::Stream<Item = Message> {
    use futures::StreamExt;
    match model_download::take_receiver() {
        Some(rx) => rx.map(Message::DownloadEvent).left_stream(),
        None => futures::stream::empty().right_stream(),
    }
}
