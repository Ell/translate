// Layer-shell overlay. Drag/resize, visibility modes, input region,
// IPC handling, and the capture/OCR/translate pipeline.
//
// The overlay is one layer surface, created by us (iced_layershell daemon
// pattern) on a named output. A layer surface can't change output, so when
// a region lands on another monitor the overlay opens a new surface there
// and retires the old one once the new one is up.
//
// On X11 it is one override-redirect window instead (plain iced daemon):
// no window manager involvement, never focused, moved anywhere. It is
// opaque, so its shape is cut down to what is drawn (frame border, boxes,
// subtitle), which works with or without a compositing manager.
//
// Pipeline (Active mode only): a per-region capture worker streams the
// game window, gates on pixel stability and runs OCR on stable frames.
// Recognized text goes to one long-lived MT thread through a latest-wins
// slot; newer text cancels a stale translation. Everything is tagged with
// a pipeline generation, bumped whenever the region or mode changes, so
// results from a superseded worker are dropped instead of rendered.
// Spoken-line subtitles (audio → ASR) share the MT thread at a lower
// priority than screen text and render bottom-center.
//
// Dubbing (cloud TTS, off every session): each final screen render offers
// its dialogue line (speaker + English) to a dub thread, which picks the
// character's voice from the game's cast and speaks it in Auto mode; in
// Manual mode `read` speaks the shown line. A cast observer thread works
// out who speaks each line (identity.rs: name plates, renames, gender
// evidence) and keeps the cast up to date. English games (`ocr.language
// = "en"`) skip translation: the source text is what gets read.
//
// English is auto-fit: it starts at the size of the game's own text
// (render.size_mode = "match"; "fixed": render.text_size), shrinks to fit
// its box, and a box that overflows even so grows (downward, else upward
// into free space). Name plates stay one line, widened to fit.

use crate::dub::{self, DubMode};
use crate::platform::{self, Output};
use crate::{audio, autoregion, cast, config, decide, identity, ipc, ocr, textsel, translate, tray};
use arc_swap::ArcSwap;
use futures::channel::mpsc::{UnboundedSender, unbounded};
use iced::event::Status;
use iced::mouse::{self, Button as MouseButton, Interaction};
use iced::widget::text::Wrapping;
use iced::widget::{Space, Stack, column, container, mouse_area, row, text};
use iced::window::Id as WindowId;
use iced::{Background, Border, Color, Element, Event, Length, Padding, Point, Subscription, Task, Theme};
use iced_layershell::actions::ActionCallback;
use iced_layershell::daemon;
use iced_layershell::reexport::{Anchor, KeyboardInteractivity, Layer, NewLayerShellSettings, OutputOption};
use iced_layershell::settings::{LayerShellSettings, StartMode};
use iced_layershell::to_layer_message;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::{Duration, Instant};

const MIN_W: i32 = 160;
const MIN_H: i32 = 100;
const NAMESPACE: &str = "translate-overlay";

/// Global logical rect: x, y, w, h.
type Rect = (i32, i32, u32, u32);

/// The overlay surface is an X11 window rather than a layer surface.
fn on_x11() -> bool {
    platform::get().name() == "x11"
}

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = config::load();
    dub::configure(&cfg.dub);
    autoregion::set_source_language(&cfg.ocr.language);
    install_config(cfg);
    // Load OCR + MT now so the first capture doesn't pay for it.
    preload_backends(false);
    start_mt_thread();
    start_dub_thread();
    start_decide_janitor();
    if on_x11() {
        // No initial window: App opens its own.
        iced::daemon(App::new, App::update, App::view)
            .title(|_: &App, _| NAMESPACE.to_string())
            .style(App::style)
            .subscription(App::subscription)
            .run()?;
        return Ok(());
    }
    daemon(App::new, App::namespace, App::update, App::view)
        .style(App::style)
        .subscription(App::subscription)
        .layer_settings(LayerShellSettings {
            // No initial surface: App opens its own on the right output.
            start_mode: StartMode::Background,
            anchor: Anchor::Top | Anchor::Left,
            layer: Layer::Overlay,
            keyboard_interactivity: KeyboardInteractivity::None,
            ..Default::default()
        })
        .run()?;
    Ok(())
}

/// Live config. ArcSwap so readers are lock-free; `translate reload`
/// atomically swaps. Only live-tunable fields take effect on reload.
static CONFIG: OnceLock<ArcSwap<config::Config>> = OnceLock::new();

fn install_config(cfg: config::Config) {
    let _ = CONFIG.set(ArcSwap::from_pointee(cfg));
}

fn cfg() -> Arc<config::Config> {
    CONFIG.get().expect("config not installed").load_full()
}

fn replace_config(new_cfg: config::Config) {
    if let Some(slot) = CONFIG.get() {
        slot.store(Arc::new(new_cfg));
    }
}

/// English game: OCR'd English is read as is (no translation, no boxes).
/// `ocr.language = "auto"`: as decided for the captured game.
fn is_en(c: &config::Config) -> bool {
    effective_language(c) == "en"
}

/// "ja" or "en": the configured language, or for "auto" the one decided
/// for the captured game ("ja" until decided). Never "auto".
fn effective_language(c: &config::Config) -> &'static str {
    match c.ocr.language.as_str() {
        "en" => "en",
        "auto" => captured_game().and_then(|g| decided_language(&g)).unwrap_or("ja"),
        _ => "ja",
    }
}

/// `c` for one concrete language ("auto" never reaches ocr::build).
fn ocr_config(c: &config::Ocr, language: &str) -> config::Ocr {
    let mut c = c.clone();
    c.language = language.to_string();
    c
}

/// Lock, recovering from poison: a panicked worker must not take the
/// rest of the pipeline down with it.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayMode {
    /// border off, empty input region — full passthrough
    Hidden,
    /// border on, no translations, border-only input
    FrameOnly,
    /// border on, translations rendered, border-only input
    Active,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DragKind {
    Move,
    ResizeN,
    ResizeS,
    ResizeE,
    ResizeW,
    ResizeNE,
    ResizeNW,
    ResizeSE,
    ResizeSW,
}

#[derive(Debug, Clone, Copy)]
struct DragState {
    kind: DragKind,
    /// Surface-local press point. Axes whose drag moves the surface
    /// origin keep the cursor pinned here; the others resize from the
    /// press-time size.
    grab: Point,
    press_w: i32,
    press_h: i32,
    /// X11: the pointer in screen px and the margins at the press. The
    /// window moves asynchronously there, so window-local positions lag
    /// behind it; the drag is measured against the screen instead.
    press_screen: Option<((i32, i32), (i32, i32))>,
    /// Geometry changed at least once; the pipeline is paused until release.
    moved: bool,
}

/// The text a selection is in: a screen box (by index) or the subtitle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelTarget {
    Box(usize),
    Subtitle,
}

/// A stretch of shown text picked with the pointer (`select-text`).
#[derive(Debug, Clone, Copy)]
struct Selection {
    target: SelTarget,
    /// Hash of the text it was made in: gone once that text changes.
    text_hash: u64,
    /// Where the press was and where the pointer is now.
    anchor: textsel::Pos,
    head: textsel::Pos,
    /// The button is still down.
    dragging: bool,
}

/// Presses this close together, in time and px, are one multi-click.
const MULTI_CLICK: Duration = Duration::from_millis(400);
const MULTI_CLICK_SLOP: f32 = 4.0;

/// What to do with a fresh monitor list (see `lookup_outputs`).
#[derive(Debug, Clone, Copy)]
enum AfterOutputs {
    /// Open the first surface: on the hinted region's output, else the
    /// focused one.
    Startup(Option<Rect>),
    SetRegion(Rect),
    /// The compositor closed our surface (output unplugged): reopen.
    Reopen,
    /// Monitors were added/removed: reopen if ours is gone.
    Check,
}

struct App {
    mode: OverlayMode,
    last_visible_mode: OverlayMode, // restore target when un-hiding
    /// Our layer surface (None until the first one is opened).
    surface: Option<WindowId>,
    /// Previous surface, removed once `surface` has opened.
    retiring: Option<WindowId>,
    /// Boxes are off the screen for a moment so a shot of the composited
    /// screen doesn't show them (see `capture_screen`).
    blank: bool,
    /// X11: the X id of `surface` (None until it has opened) and the shape
    /// last applied to it.
    xid: Option<u32>,
    x11_shape: Option<X11Shape>,
    /// Output `surface` is on; margins are relative to its origin.
    output: Option<Output>,
    outputs: Vec<Output>,
    /// A surface has been opened before (startup is done).
    opened_once: bool,
    margin_top: i32,
    margin_left: i32,
    width: i32,
    height: i32,
    cursor: Point,
    drag: Option<DragState>,
    boxes: Vec<RenderBox>,
    /// Screen job `boxes` belong to, and its boxes whose text left the
    /// screen (None = all), kept out of its later updates.
    boxes_job: u64,
    hidden: Option<(u64, Option<Vec<usize>>)>,
    /// Spoken-line subtitle, drawn bottom-center; replaced by the next one.
    subtitle: Option<Subtitle>,
    /// Overlay size + config the `placed` geometry was computed for.
    laid_out_for: Option<(i32, i32, usize)>,
    /// Auto-fit results, so streaming partials re-measure only new text.
    fit_cache: HashMap<FitKey, Fit>,
    /// Translations hidden (source visible) while the pipeline keeps running.
    peek: bool,
    /// `select-text`: the boxes take the pointer, to select text in them.
    select: bool,
    selection: Option<Selection>,
    /// The last press on a box: when, where, on what, and its click count.
    last_press: Option<(Instant, Point, SelTarget, u8)>,
    /// Wayland: the box rects last put in the input region, and whether
    /// one was sent during the update in progress (see `update`).
    input_boxes: std::cell::RefCell<Vec<(i32, i32, i32, i32)>>,
    region_sent: std::cell::Cell<bool>,
    /// follow_focus: the captured window lost focus. Drawn like Hidden with
    /// the worker stopped; focusing it again resumes.
    paused: bool,
    /// Subtitle pipeline config last requested (None = off).
    audio_want: Option<AudioSig>,
    /// Text hash of the final translation in `boxes` (None while a partial
    /// or nothing is shown). Seeds the next pipeline's dedupe, so coming
    /// back to Active over unchanged text skips the LLM.
    shown_text: Option<u64>,
    auto_hide_secs: Option<u32>,
    render_seq: u64, // bumps per render update; stale auto-hide timers ignored
    current_profile: Option<String>,
}

#[to_layer_message(multi)]
#[derive(Debug, Clone)]
enum Message {
    /// Unhandled pointer/window event from one of our surfaces.
    IcedEvent(WindowId, Event),
    StartDrag(DragKind),
    /// `select-text`: the pointer moved over this box (position inside
    /// it), or was pressed on it.
    SelectMove(SelTarget, Point),
    SelectPress(SelTarget),
    Ipc(ipc::Request),
    Translated(RenderUpdate),
    Hide(Hide),
    Subtitle(SubtitleUpdate),
    SubtitleExpired(u64),
    AutoHideTimerFired(u64),
    PollTick,
    /// Monitor list (None if the lookup failed) and what to do with it.
    Outputs(Option<Vec<Output>>, AfterOutputs),
    SurfaceOpened(WindowId),
    SurfaceClosed(WindowId),
    /// The platform reported a monitor added/removed (or the slow poll ticked).
    MonitorsChanged,
    /// Monitors holding our layer surface(s), per the platform, checked after
    /// surface `WindowId` opened.
    LandedOn(WindowId, Option<Vec<String>>),
    /// follow_focus: whether the captured window is the focused one.
    GameFocus(bool),
    /// `auto` run `seq` finished: the region to translate (None = failed).
    AutoRegion(u64, Option<Rect>),
    /// Take the boxes off the screen (true) or put them back.
    Blank(bool),
    /// X11: the X id of window `WindowId`.
    XWindow(WindowId, u64),
    /// X11: time to put the overlay back on top of the stack.
    Raise,
}

impl App {
    fn new() -> (Self, Task<Message>) {
        init_render_channel();
        let c = cfg();
        let mode = parse_mode(&c.behavior.default_mode);
        tray::start(mode);
        let auto_hide_secs = (c.behavior.auto_hide_secs > 0).then_some(c.behavior.auto_hide_secs);
        let app = App {
            mode,
            last_visible_mode: if matches!(mode, OverlayMode::Hidden) {
                OverlayMode::Active
            } else {
                mode
            },
            surface: None,
            retiring: None,
            blank: false,
            xid: None,
            x11_shape: None,
            output: None,
            outputs: Vec::new(),
            opened_once: false,
            margin_top: c.overlay.initial_y,
            margin_left: c.overlay.initial_x,
            width: c.overlay.initial_width as i32,
            height: c.overlay.initial_height as i32,
            cursor: Point::ORIGIN,
            drag: None,
            boxes: Vec::new(),
            boxes_job: 0,
            hidden: None,
            subtitle: None,
            laid_out_for: None,
            fit_cache: HashMap::new(),
            peek: false,
            select: false,
            selection: None,
            last_press: None,
            input_boxes: std::cell::RefCell::new(Vec::new()),
            region_sent: std::cell::Cell::new(false),
            paused: false,
            audio_want: None,
            shown_text: None,
            auto_hide_secs,
            render_seq: 0,
            current_profile: None,
        };
        // Set by the CLI when it autostarts us for set-region/select, so the
        // first surface opens on the region's monitor.
        let hint = ipc::start_region_hint();
        let open = lookup_outputs(AfterOutputs::Startup(hint));
        let mut app = app;
        app.sync_side_tasks();
        (app, open)
    }

    fn namespace() -> String {
        String::from(NAMESPACE)
    }

    fn subscription(&self) -> Subscription<Message> {
        let poll_ms = cfg().behavior.poll_interval_ms;
        let mut subs: Vec<Subscription<Message>> = vec![
            iced::event::listen_with(|event, status, id| {
                (matches!(status, Status::Ignored) && matches!(event, Event::Mouse(_)))
                    .then_some(Message::IcedEvent(id, event))
            }),
            iced::window::open_events().map(Message::SurfaceOpened),
            iced::window::close_events().map(Message::SurfaceClosed),
            Subscription::run(ipc_subscription),
            Subscription::run(render_updates_subscription),
            Subscription::run(platform_events),
        ];
        if poll_ms > 0 && self.mode == OverlayMode::Active && !self.paused {
            subs.push(
                iced::time::every(Duration::from_millis(poll_ms as u64)).map(|_| Message::PollTick),
            );
        }
        // Nothing keeps an override-redirect window above one that gets
        // raised (a game taking focus), so it re-raises itself while shown.
        if self.xid.is_some() && self.mode != OverlayMode::Hidden && !self.paused {
            subs.push(iced::time::every(X11_RAISE_EVERY).map(|_| Message::Raise));
        }
        Subscription::batch(subs)
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        let mut task = self.handle(message);
        self.relayout();
        self.prune_selection();
        self.sync_x11_shape();
        // Wayland: boxes are part of the input region while their text is
        // selectable, so it follows the layout. Never the case with
        // `select-text` off, where the region is set as it always was.
        let sent = self.region_sent.take();
        if !on_x11() && self.selectable_rects() != *self.input_boxes.borrow() {
            let region = self.input_region();
            self.region_sent.set(false);
            // After a region `handle` sent in this update, which was made
            // from the boxes as they were before the layout.
            task = if sent { task.chain(region) } else { Task::batch([task, region]) };
        }
        let drawn = self.mode == OverlayMode::Active
            && !(self.paused || self.peek || self.blank)
            && (self.subtitle.is_some() || self.boxes.iter().any(|b| b.placed.is_some()));
        BOXES_DRAWN.store(drawn, Ordering::Release);
        SELECTING.store(drawn && self.select, Ordering::Release);
        task
    }

    fn handle(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::StartDrag(kind) => {
                let press_screen = if on_x11() {
                    platform::x11::pointer().map(|p| (p, (self.margin_left, self.margin_top)))
                } else {
                    None
                };
                self.drag = Some(DragState {
                    kind,
                    grab: self.cursor,
                    press_w: self.width,
                    press_h: self.height,
                    press_screen,
                    moved: false,
                });
                Task::none()
            }
            Message::SelectMove(target, at) => {
                // The box reports the pointer itself, ahead of its press:
                // window events (`IcedEvent`) arrive after widget messages,
                // so `cursor` could still be where the pointer was before.
                let placed = match target {
                    SelTarget::Box(i) => self.boxes.get(i).and_then(|b| b.placed),
                    SelTarget::Subtitle => self.subtitle.as_ref().and_then(|s| s.placed),
                };
                if let Some(p) = placed {
                    self.cursor = Point::new(p.left + at.x, p.top + at.y);
                }
                Task::none()
            }
            Message::SelectPress(target) => {
                self.on_select_press(target);
                Task::none()
            }
            // Only the live surface; a retiring one is about to go away.
            Message::IcedEvent(id, Event::Mouse(e)) if Some(id) == self.surface => self.on_mouse(e),
            Message::IcedEvent(..) => Task::none(),
            Message::Ipc(req) => self.on_ipc(req),
            Message::Translated(update) => self.on_render_update(update),
            Message::Hide(hide) => {
                self.on_hide(hide);
                Task::none()
            }
            Message::Subtitle(update) => self.on_subtitle(update),
            Message::SubtitleExpired(seq) => {
                if self.subtitle.as_ref().is_some_and(|s| s.seq == seq) {
                    self.subtitle = None;
                }
                Task::none()
            }
            Message::GameFocus(focused) => {
                if !cfg().behavior.follow_focus {
                    Task::none()
                } else if focused {
                    self.resume()
                } else {
                    self.pause()
                }
            }
            Message::AutoRegion(seq, region) => {
                if seq != AUTO_SEQ.load(Ordering::Acquire) {
                    return Task::none(); // superseded by a newer auto / set-region / mode change
                }
                match region {
                    Some((x, y, w, h)) if w > 0 && h > 0 => self.on_ipc(ipc::Request {
                        cmd: ipc::IpcCommand::SetRegion(x, y, w, h),
                        reply: None,
                    }),
                    // Detection failed: carry on with the old region.
                    _ => self.pipeline_if_active(),
                }
            }
            Message::PollTick => {
                // Legacy fallback for compositors lacking
                // ext-image-copy-capture. A live realtime worker is already
                // doing change-driven captures; mid-drag the region is moving.
                if self.mode == OverlayMode::Active
                    && !self.paused
                    && self.surface.is_some()
                    && self.drag.is_none()
                    && !is_worker_running()
                {
                    spawn_capture(current_gen(), self.global_rect());
                }
                Task::none()
            }
            Message::AutoHideTimerFired(seq) => {
                if seq == self.render_seq
                    && matches!(self.mode, OverlayMode::Active | OverlayMode::FrameOnly)
                {
                    eprintln!("translate: auto-hide fired");
                    self.set_mode(OverlayMode::Hidden)
                } else {
                    Task::none()
                }
            }
            Message::Outputs(outputs, then) => self.on_outputs(outputs, then),
            Message::SurfaceOpened(id) if Some(id) == self.surface && on_x11() => {
                iced::window::raw_id::<Message>(id).map(move |raw| Message::XWindow(id, raw))
            }
            Message::XWindow(id, raw) => {
                if Some(id) == self.surface {
                    // `update` applies the shape next.
                    self.xid = Some(raw as u32);
                    self.x11_shape = None;
                }
                Task::none()
            }
            Message::Blank(on) => {
                self.blank = on;
                Task::none()
            }
            Message::Raise => {
                if let Some(xid) = self.xid {
                    platform::x11::raise(xid);
                }
                Task::none()
            }
            Message::SurfaceOpened(id) if Some(id) == self.surface => {
                let retire = match self.retiring.take() {
                    Some(old) => close_surface(old),
                    None => Task::none(),
                };
                // OutputName can miss (monitor list out of step with the
                // compositor): check where the surface actually went.
                let verify = Task::perform(
                    off_thread(|| {
                        // Let the retired surface go first.
                        std::thread::sleep(Duration::from_millis(300));
                        query_layer_outputs()
                    }),
                    move |outputs| Message::LandedOn(id, outputs.flatten()),
                );
                Task::batch([retire, verify])
            }
            Message::SurfaceOpened(_) => Task::none(),
            Message::SurfaceClosed(id) => {
                if self.retiring == Some(id) {
                    self.retiring = None;
                }
                if Some(id) != self.surface {
                    return Task::none();
                }
                // Not ours to close: the compositor dropped it (output gone).
                eprintln!("translate: overlay surface closed by compositor; reopening");
                self.drop_surface();
                lookup_outputs(AfterOutputs::Reopen)
            }
            Message::MonitorsChanged => lookup_outputs(AfterOutputs::Check),
            Message::LandedOn(id, monitors) => self.on_landed(id, monitors),
            _ => Task::none(),
        }
    }

    fn on_render_update(&mut self, update: RenderUpdate) -> Task<Message> {
        // Tagged with an older generation: the pipeline that produced it
        // was stopped (region/mode changed since). Drop it.
        if update.generation != current_gen() || self.mode != OverlayMode::Active {
            return Task::none();
        }
        if let Some((job, slots)) = &self.hidden {
            if update.job < *job || (update.job == *job && slots.is_none()) {
                return Task::none(); // its text already left the screen
            }
        }
        let mut boxes = update.boxes;
        match &self.hidden {
            Some((job, Some(slots))) if *job == update.job => boxes.retain(|b| !slots.contains(&b.slot)),
            _ => self.hidden = None,
        }
        self.boxes_job = update.job;
        if !update.done {
            // A line not translated yet that's still on screen keeps its
            // English. Only text carries over: boxes always come from this
            // update, never from an earlier screen.
            for b in boxes.iter_mut().filter(|b| b.text == b.source) {
                if let Some(old) = self.boxes.iter().find(|o| o.source == b.source && o.text != o.source) {
                    b.text.clone_from(&old.text);
                }
            }
        }
        self.boxes = boxes;
        self.render_seq = self.render_seq.wrapping_add(1);
        if !update.done {
            self.shown_text = None;
            return Task::none();
        }
        self.shown_text = Some(update.text_hash);
        // Counts only: OCR text and translations are never logged.
        if !is_en(&cfg()) {
            let what = if cfg().translation.enabled { "translated" } else { "source (translation off)" };
            eprintln!("translate: {} {what} boxes", self.boxes.len());
        }
        let Some(secs) = self.auto_hide_secs else {
            return Task::none();
        };
        let seq = self.render_seq;
        Task::perform(
            async move {
                tokio::time::sleep(Duration::from_secs(secs as u64)).await;
            },
            move |_| Message::AutoHideTimerFired(seq),
        )
    }

    /// Drop boxes whose source text left the screen. Clearing the last one
    /// also stops the dub: no line spoken over an empty screen.
    fn on_hide(&mut self, hide: Hide) {
        if hide.generation != current_gen() || hide.job < self.boxes_job {
            return;
        }
        let had = !self.boxes.is_empty();
        match hide.slots {
            None => {
                self.boxes.clear();
                self.hidden = Some((hide.job, None));
            }
            Some(slots) => {
                if hide.job == self.boxes_job {
                    self.boxes.retain(|b| !slots.contains(&b.slot));
                }
                let mut all = match self.hidden.take() {
                    Some((job, Some(s))) if job == hide.job => s,
                    _ => Vec::new(),
                };
                all.extend(slots);
                self.hidden = Some((hide.job, Some(all)));
            }
        }
        if self.boxes.is_empty() {
            self.shown_text = None;
            if had {
                dub_stop();
            }
        }
    }

    /// A finished (or streaming) subtitle. Shown only in Active mode; the
    /// final one hides after max(4 s, 60 ms per character).
    fn on_subtitle(&mut self, update: SubtitleUpdate) -> Task<Message> {
        if self.mode != OverlayMode::Active || self.paused {
            return Task::none();
        }
        if self.subtitle.as_ref().is_some_and(|s| s.seq > update.seq) {
            return Task::none(); // a newer line is already up
        }
        let chars = update.text.chars().count() as u64;
        let seq = update.seq;
        self.subtitle = Some(Subtitle {
            seq,
            text: update.text,
            source: update.source,
            placed: None,
        });
        if !update.done {
            return Task::none();
        }
        let hold = Duration::from_millis((chars * SUBTITLE_MS_PER_CHAR).max(SUBTITLE_MIN_MS));
        Task::perform(
            async move {
                tokio::time::sleep(hold).await;
            },
            move |_| Message::SubtitleExpired(seq),
        )
    }

    fn on_ipc(&mut self, req: ipc::Request) -> Task<Message> {
        use ipc::IpcCommand::*;
        // Self-heal: idempotent re-assert of the tray every nudge.
        tray::start(self.mode);
        let ipc::Request { cmd, reply } = req;
        match cmd {
            Toggle => {
                let next = if self.mode == OverlayMode::Hidden {
                    self.last_visible_mode
                } else {
                    OverlayMode::Hidden
                };
                self.set_mode(next)
            }
            Show if self.mode == OverlayMode::Active => {
                if self.paused {
                    return self.resume();
                }
                // Already Active: revive a worker that fell back.
                if is_worker_running() { Task::none() } else { self.start_pipeline() }
            }
            Show => self.set_mode(OverlayMode::Active),
            Hide => self.set_mode(OverlayMode::Hidden),
            Frame => self.set_mode(OverlayMode::FrameOnly),
            Clear => {
                self.boxes.clear();
                self.shown_text = None;
                dub_stop();
                // Never un-hides; Active drops to frame-only.
                if self.mode == OverlayMode::Active {
                    self.set_mode(OverlayMode::FrameOnly)
                } else {
                    Task::none()
                }
            }
            Capture => {
                // Explicit capture always re-translates.
                self.shown_text = None;
                if self.mode != OverlayMode::Active {
                    return self.set_mode(OverlayMode::Active);
                }
                let unpause = self.unpause();
                let worker_alive = is_worker_running();
                // Fresh session: its first frame is immediate.
                let restart = self.start_pipeline();
                if !worker_alive && self.surface.is_some() {
                    // Stream capture unavailable: don't wait for a
                    // PollTick that may never come.
                    spawn_capture(current_gen(), self.global_rect());
                }
                Task::batch([unpause, restart])
            }
            Forget => {
                forget_session();
                Task::none()
            }
            Reload => {
                let new = config::load();
                eprintln!(
                    "translate: config reloaded from {}",
                    config::config_path().display()
                );
                let applied = self.apply_new_config(new);
                Task::batch([applied, self.input_region()])
            }
            EnsureTray => {
                tray::restart(self.mode, self.current_profile.clone(), self.peek);
                tray::set_select(self.select);
                Task::none()
            }
            SetRegion(gx, gy, gw, gh) => {
                // A manual region wins over a running auto-detect.
                AUTO_SEQ.fetch_add(1, Ordering::AcqRel);
                // Stop rendering the old region now; the new geometry is
                // applied once we know which monitor it's on.
                self.boxes.clear();
                self.shown_text = None;
                dub_stop();
                // A drag in progress is about the old geometry.
                self.drag = None;
                // The new region may be another window: start unpaused.
                let unpause = self.unpause();
                if self.mode == OverlayMode::Active {
                    stop_worker(None);
                }
                Task::batch([unpause, lookup_outputs(AfterOutputs::SetRegion((gx, gy, gw, gh)))])
            }
            Auto => self.start_auto(),
            Peek(want) => {
                let on = want.unwrap_or(!self.peek);
                if on != self.peek {
                    self.peek = on;
                    tray::set_peek(on);
                }
                Task::none()
            }
            SelectText(want) => {
                let on = want.unwrap_or(!self.select);
                if on && self.mode != OverlayMode::Active {
                    if let Some(reply) = reply {
                        reply.err("no translations shown");
                    }
                    return Task::none();
                }
                self.set_select(on);
                Task::none()
            }
            Translation(want) => {
                let mut new = (*cfg()).clone();
                let on = want.unwrap_or(!new.translation.enabled);
                if on == new.translation.enabled {
                    return Task::none();
                }
                eprintln!("translate: translation {}", if on { "on" } else { "off (OCR only)" });
                new.translation.enabled = on;
                self.apply_new_config(new)
            }
            CopySource => {
                if let Some(reply) = reply {
                    self.copy_shown(true, reply);
                }
                Task::none()
            }
            CopyTranslation => {
                if let Some(reply) = reply {
                    self.copy_shown(false, reply);
                }
                Task::none()
            }
            Status => {
                if let Some(reply) = reply {
                    reply.ok(&self.status_json());
                }
                Task::none()
            }
            Dub(None) => {
                if let Some(reply) = reply {
                    reply.ok(ipc::dub_mode_name(dub::mode()));
                }
                Task::none()
            }
            Dub(Some(mode)) => {
                self.set_dub_mode(mode);
                Task::none()
            }
            Read => {
                if let Some(reply) = reply {
                    self.read_shown(reply);
                }
                Task::none()
            }
            DubVoices => {
                if let Some(reply) = reply {
                    // The voice list is local unless dub is on (dub.rs gates it).
                    on_helper("translate-dub-voices", move || {
                        match serde_json::to_string(&dub::voices()) {
                            Ok(json) => reply.ok(&json),
                            Err(e) => reply.err(&format!("voice list: {e}")),
                        }
                    });
                }
                Task::none()
            }
            DubPreview(voice_id) => {
                let Some(reply) = reply else {
                    return Task::none();
                };
                if dub::mode() == DubMode::Off {
                    reply.err(DUB_OFF);
                    return Task::none();
                }
                // Network: never on the UI thread. Gated again inside dub.
                on_helper("translate-dub-preview", move || match dub::preview(&voice_id) {
                    Ok(()) => reply.ok(""),
                    Err(e) => reply.err(&format!("{e:#}")),
                });
                Task::none()
            }
            SaveRegion => {
                let (x, y) = (self.margin_left, self.margin_top);
                let (w, h) = (self.width as u32, self.height as u32);
                // x/y are relative to this monitor.
                let output = self.output.as_ref().map_or("", |o| o.name.as_str());
                // Patches only [overlay] in the on-disk file, so a live
                // profile (or defaults after a parse error) isn't written over it.
                match config::save_overlay_rect(output, x, y, w, h) {
                    Ok(()) => eprintln!(
                        "translate: saved region {w}x{h} at ({x},{y}) on output {} to {}",
                        if output.is_empty() { "(unknown)" } else { output },
                        config::config_path().display()
                    ),
                    Err(e) => eprintln!("translate: save-region failed: {e:#}"),
                }
                Task::none()
            }
            Profile(name) => match config::load_profile(&name) {
                Ok(new) => {
                    eprintln!(
                        "translate: switched to profile {:?} ({})",
                        name,
                        config::profile_path(&name).display()
                    );
                    let applied = self.apply_new_config(new);
                    // Names and context belong to the previous game.
                    dub_stop();
                    forget_session();
                    self.current_profile = Some(name.clone());
                    tray::set_profile(Some(name));
                    Task::batch([applied, self.input_region()])
                }
                Err(e) => {
                    eprintln!("translate: profile load failed: {e:#}");
                    Task::none()
                }
            },
            Quit => {
                // Process exit skips destructors: stop the audio capture
                // and dub playback explicitly so no child outlives us.
                dub_stop();
                if self.audio_want.is_some() {
                    stop_audio_for_exit();
                }
                std::process::exit(0)
            }
        }
    }

    /// Returns the tasks for side effects (resuming when follow_focus was
    /// turned off while paused).
    fn apply_new_config(&mut self, new: config::Config) -> Task<Message> {
        let auto = (new.behavior.auto_hide_secs > 0).then_some(new.behavior.auto_hide_secs);
        self.auto_hide_secs = auto;
        let follow_focus = new.behavior.follow_focus;
        // Either one changes what the boxes hold: start the screen over.
        let language_changed = new.ocr.language != cfg().ocr.language
            || new.translation.enabled != cfg().translation.enabled;
        dub::configure(&new.dub);
        autoregion::set_source_language(&new.ocr.language);
        replace_config(new);
        // The settings window may have edited the casts: re-read on use.
        CASTS_STALE.store(true, Ordering::Release);
        if language_changed {
            // Boxes of the other language's pipeline don't apply any more.
            self.boxes.clear();
            self.shown_text = None;
            dub_stop();
        }
        // Rebuilds only backends whose config changed; retries failed loads.
        // The MT backend gets the (possibly new) glossary there too.
        preload_backends(true);
        // Starts / stops / restarts subtitles for the new [audio].
        self.sync_side_tasks();
        let restart = if language_changed { self.pipeline_if_active() } else { Task::none() };
        let resume = if follow_focus { Task::none() } else { self.resume() };
        Task::batch([restart, resume])
    }

    /// follow_focus: the captured window lost focus. Hide everything and
    /// stop the worker; the boxes are kept for an instant redisplay.
    fn pause(&mut self) -> Task<Message> {
        if self.paused || self.mode != OverlayMode::Active {
            return Task::none();
        }
        eprintln!("translate: game window unfocused; pausing");
        self.paused = true;
        self.drag = None;
        dub_stop();
        stop_worker(self.seed());
        self.sync_side_tasks();
        self.input_region()
    }

    /// Undo `pause` and restart the worker (its first frame matches the
    /// kept boxes, so nothing is retranslated).
    fn resume(&mut self) -> Task<Message> {
        if !self.paused {
            return Task::none();
        }
        eprintln!("translate: resuming");
        let region = self.unpause();
        Task::batch([region, self.pipeline_if_active()])
    }

    /// Clear `paused` without starting anything (the caller does).
    fn unpause(&mut self) -> Task<Message> {
        if !std::mem::take(&mut self.paused) {
            return Task::none();
        }
        self.sync_side_tasks();
        self.input_region()
    }

    /// What follows the mode: focus watching (Active), subtitles (Active;
    /// utterances dropped while paused). Starts/stops the audio pipeline
    /// (off the UI thread) when the wanted state changed.
    fn sync_side_tasks(&mut self) {
        let active = self.mode == OverlayMode::Active;
        WATCH_FOCUS.store(active, Ordering::Release);
        let accept = active && !self.paused;
        if SUBTITLES_ON.swap(accept, Ordering::AcqRel) && !accept {
            drop_subtitle_jobs();
        }
        if !active {
            self.subtitle = None;
        }
        let c = cfg();
        // Japanese ASR: nothing to subtitle in an English game.
        let want = (active && c.audio.enabled && !is_en(&c)).then(|| c.audio.clone());
        let sig = want.as_ref().map(AudioSig::of);
        if sig != self.audio_want {
            self.audio_want = sig;
            set_audio(want);
        }
    }

    /// `auto`: detect the focused window's dialogue box on a helper thread,
    /// then set-region to it (the whole window if nothing was found).
    fn start_auto(&mut self) -> Task<Message> {
        let seq = AUTO_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
        // Like set-region: the old region's boxes and worker go now, which
        // also leaves the GPU to the detector.
        self.boxes.clear();
        self.shown_text = None;
        dub_stop();
        self.drag = None;
        let unpause = self.unpause();
        if self.mode == OverlayMode::Active {
            stop_worker(None);
        }
        eprintln!(
            "translate: auto: watching the focused window for up to {}s",
            AUTO_BUDGET.as_secs()
        );
        let detect = Task::perform(off_thread(move || detect_region(seq)), move |region| {
            Message::AutoRegion(seq, region.flatten())
        });
        Task::batch([unpause, detect])
    }

    /// copy-jp / copy-en: the shown boxes in reading order, then the
    /// subtitle, one per line, to the clipboard on a helper thread.
    /// The text goes through stdin only and is never logged.
    fn copy_shown(&self, source: bool, reply: ipc::Reply) {
        let mut lines: Vec<String> = Vec::new();
        if self.mode == OverlayMode::Active {
            let pick = |src: &str, en: &str| {
                if source { src.trim().to_string() } else { en.trim().to_string() }
            };
            lines.extend(self.boxes.iter().map(|b| pick(&b.source, &b.text)));
            lines.extend(self.subtitle.iter().map(|s| pick(&s.source, &s.text)));
            // English games draw no boxes: copy-jp gives the source read.
            if source && self.boxes.is_empty() && is_en(&cfg()) {
                lines.extend(self.shown_line().map(|l| l.all));
            }
            lines.retain(|l| !l.is_empty());
        }
        if lines.is_empty() {
            reply.err("nothing shown");
            return;
        }
        let n = lines.len();
        let body = lines.join("\n");
        let spawned = std::thread::Builder::new()
            .name("translate-copy".into())
            .spawn(move || match copy_sensitive(&body) {
                Ok(()) => {
                    eprintln!("translate: copied {n} lines to the clipboard");
                    reply.ok("");
                }
                Err(e) => {
                    eprintln!("translate: copy failed: {e}");
                    reply.err(&e);
                }
            });
        if let Err(e) = spawned {
            eprintln!("translate: spawn copy failed: {e}");
        }
    }

    /// `dub off|manual|auto`. The mode lives in dub.rs for this session
    /// only. Off stops playback and drops queued lines; switching to Auto
    /// reads the line on screen right away.
    fn set_dub_mode(&mut self, mode: DubMode) {
        let old = dub::mode();
        if mode == old {
            return;
        }
        if mode == DubMode::Off {
            dub_stop();
        }
        dub::set_mode(mode);
        tray::set_dub(mode);
        if mode == DubMode::Off {
            *lock(&DUB_GAME) = None;
        } else if old == DubMode::Off {
            // Consent is for the app being captured now (or the next one).
            *lock(&DUB_GAME) = lock(&CAPTURED).as_ref().map(|c| c.game.clone());
        }
        eprintln!("translate: dub {}", ipc::dub_mode_name(mode));
        if mode == DubMode::Off {
            dub_forget();
        } else if mode == DubMode::Auto {
            if let Some(mut line) = self.shown_line().filter(|l| !l.text.is_empty()) {
                // Still on screen, maybe from before a pause/resume.
                line.generation = current_gen();
                offer_dub_line(line);
            }
        }
        // English games load the LLM only to cast voices (dub on + auto_cast).
        if is_en(&cfg()) {
            preload_backends(false);
        }
        // Emotion / screen checks shouldn't wait for the first line. (Off:
        // the idle thread unloads it unless a language check needs it.)
        if mode != DubMode::Off {
            prewarm_decider();
        }
    }

    /// The line behind what's on screen, if the pipeline offered one for
    /// the text shown now (Active, not paused).
    fn shown_line(&self) -> Option<ScreenLine> {
        if self.mode != OverlayMode::Active || self.paused {
            return None;
        }
        let shown = self.shown_text?;
        lock(&DUB).last.clone().filter(|l| l.text_hash == shown)
    }

    /// `read`: speak the shown dialogue (everything shown if there's no
    /// dialogue, e.g. a menu) once, via the dub thread. Answered when the
    /// speech request has gone through or failed. Never autostarts: the
    /// CLI only gets here with a daemon up.
    fn read_shown(&self, reply: ipc::Reply) {
        if dub::mode() == DubMode::Off {
            reply.err(DUB_OFF);
            return;
        }
        let Some(mut line) = self.shown_line() else {
            reply.err("nothing shown");
            return;
        };
        if line.text.is_empty() {
            line.text = line.all.clone();
        }
        if line.text.trim().is_empty() {
            reply.err("nothing to read");
            return;
        }
        queue_dub(DubJob::Read { line, reply });
    }

    /// `status --json`: state for scripts and a waybar custom module
    /// (`text` / `tooltip` / `class`). No OCR text or translations.
    fn status_json(&self) -> String {
        let c = cfg();
        let paused = self.paused && self.mode == OverlayMode::Active;
        let mode = match self.mode {
            OverlayMode::Hidden => "hidden",
            OverlayMode::FrameOnly => "frame_only",
            OverlayMode::Active if self.peek => "peek",
            OverlayMode::Active => "active",
        };
        // Waybar label is plain "TL" (symbols render oversized in a CJK
        // bar font); the mode is the CSS class for styling.
        let class = if paused { "paused" } else { mode };
        let model = std::path::Path::new(&c.translation.model_path)
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_string);
        let ocr = ocr_device();
        let vertical = !c.ocr.rec_vertical_model_path.is_empty()
            && std::path::Path::new(&c.ocr.rec_vertical_model_path).exists();
        let latency = Some(LAST_LATENCY_MS.load(Ordering::Relaxed)).filter(|&ms| ms > 0);
        let vram = vram_mib();
        let audio = AUDIO_RUNNING.load(Ordering::Acquire);
        let output = self.output.as_ref().map(|o| o.name.clone());
        let dub_mode = dub::mode();
        let speaking = dub::is_speaking();
        let dub_chars = dub::chars_sent();

        let describe = match mode {
            _ if paused => "paused (game window unfocused)",
            "peek" => "peek (translations hidden)",
            "frame_only" => "frame only",
            m => m,
        };
        let mut tooltip = format!("translate: {describe}");
        if let Some(p) = &self.current_profile {
            tooltip.push_str(&format!("\nprofile: {p}"));
        }
        tooltip.push_str(&format!("\nmodel: {}", model.as_deref().unwrap_or("-")));
        tooltip.push_str(&format!(
            "\nOCR: {}{}",
            ocr.unwrap_or("not loaded"),
            if vertical { " + vertical" } else { "" }
        ));
        if let Some(ms) = latency {
            tooltip.push_str(&format!("\nlast frame: {ms} ms"));
        }
        if let Some(mib) = vram {
            tooltip.push_str(&format!("\nVRAM: {:.1} GiB", mib as f64 / 1024.0));
        }
        if audio {
            tooltip.push_str("\nsubtitles: on");
        }
        if is_en(&c) {
            tooltip.push_str("\nsource: English (no translation)");
        } else if !c.translation.enabled {
            tooltip.push_str("\ntranslation: off (OCR only)");
        }
        if dub_mode != DubMode::Off {
            tooltip.push_str(&format!(
                "\ndub: {}{} ({dub_chars} chars this session)",
                ipc::dub_mode_name(dub_mode),
                if speaking { ", speaking" } else { "" }
            ));
        }
        if decide_status() != "off" {
            tooltip.push_str(&format!("\ndecision model: {}", decide_status()));
        }
        // Plain text (no tags: not every host renders markup); only &, <, >
        // are escaped in case waybar parses it. Then the user's Hyprland
        // shortcuts and the module's clicks (keys and verbs only).
        let tooltip = crate::shortcuts::markup_escape(&format!(
            "{tooltip}\n\n{}",
            crate::shortcuts::waybar_section()
        ));
        // Dubbing on (cloud TTS) shows in the label: "TL dub".
        let dub_mark = if dub_mode == DubMode::Off { "" } else { " dub" };
        serde_json::json!({
            "running": true,
            "mode": mode,
            "paused": paused,
            "output": output,
            "profile": self.current_profile,
            "model": model,
            "translation": c.translation.enabled,
            "select_text": self.select,
            "ocr": ocr,
            "vertical": vertical,
            "last_latency_ms": latency,
            "vram_mib": vram,
            "audio": audio,
            "dub": ipc::dub_mode_name(dub_mode),
            "speaking": speaking,
            "dub_chars": dub_chars,
            "decide": decide_status(),
            "text": format!("TL{dub_mark}"),
            "tooltip": tooltip,
            "class": class,
        })
        .to_string()
    }

    /// Global rect of the overlay. Without a known output (lookup failed),
    /// assume one at the origin.
    fn global_rect(&self) -> Rect {
        let (ox, oy) = self.output.as_ref().map_or((0, 0), |o| (o.x, o.y));
        (
            ox + self.margin_left,
            oy + self.margin_top,
            self.width as u32,
            self.height as u32,
        )
    }

    /// Dedupe seed for a new pipeline: the text whose translation is up
    /// (English games draw no boxes: the text that was read).
    fn seed(&self) -> Option<u64> {
        if self.boxes.is_empty() && !is_en(&cfg()) { None } else { self.shown_text }
    }

    /// (Re)start the realtime worker on the current rect under a fresh
    /// generation. Before the first surface exists, startup does it.
    fn start_pipeline(&mut self) -> Task<Message> {
        // Paused: `resume` restarts it.
        if self.surface.is_some() && !self.paused {
            start_worker(self.global_rect(), self.seed());
        }
        Task::none()
    }

    fn on_outputs(&mut self, outputs: Option<Vec<Output>>, then: AfterOutputs) -> Task<Message> {
        let fresh = outputs.is_some();
        if let Some(list) = outputs {
            self.outputs = list;
        }
        match then {
            AfterOutputs::Startup(hint) => {
                if self.surface.is_some() {
                    // A set-region got here first and opened it.
                    return Task::none();
                }
                let open = match hint {
                    // Open right where the pending set-region will put us.
                    Some(region) => self.place_global(region),
                    None => {
                        let output = self.configured_output();
                        self.open_surface(output)
                    }
                };
                Task::batch([open, self.pipeline_if_active()])
            }
            AfterOutputs::SetRegion(region) => {
                let place = self.place_global(region);
                let (gx, gy, gw, gh) = region;
                eprintln!(
                    "translate: set-region {gw}x{gh} at ({gx},{gy}) → output {} margin=({},{})",
                    self.output.as_ref().map_or("?", |o| o.name.as_str()),
                    self.margin_top,
                    self.margin_left
                );
                // window_for_region looks at clients, not layers, so the
                // worker doesn't need our new geometry committed first.
                let pipeline = if self.mode == OverlayMode::Active {
                    self.start_pipeline()
                } else {
                    self.set_mode(OverlayMode::Active)
                };
                Task::batch([place, pipeline])
            }
            AfterOutputs::Reopen => self.reopen(),
            AfterOutputs::Check => {
                if !fresh {
                    return Task::none(); // lookup failed: don't act on a stale list
                }
                // A layer surface dies with its output, and the compositor's
                // close doesn't always reach us (iced_layershell drops it
                // when the output goes first): notice the monitor is gone.
                // (An X11 window isn't tied to a monitor.)
                let gone = !on_x11()
                    && self.surface.is_some()
                    && self
                        .output
                        .as_ref()
                        .is_some_and(|cur| !self.outputs.iter().any(|o| o.name == cur.name));
                let mut tasks = Vec::new();
                if let Some(old) = self.surface.filter(|_| gone) {
                    eprintln!("translate: overlay's output disconnected; reopening");
                    // Normally already destroyed (then a no-op); if the
                    // monitor only blinked, don't leave it orphaned.
                    tasks.push(close_surface(old));
                    self.drop_surface();
                }
                // Also covers "no outputs earlier, one now".
                if self.surface.is_none() && self.opened_once {
                    tasks.push(self.reopen());
                }
                Task::batch(tasks)
            }
        }
    }

    /// Forget a surface the compositor already destroyed.
    fn drop_surface(&mut self) {
        self.surface = None;
        self.xid = None;
        self.drag = None;
        if self.mode == OverlayMode::Active {
            stop_worker(self.seed());
        }
    }

    /// Open a surface again after ours was lost: same spot if its monitor
    /// is still there, else the configured position.
    fn reopen(&mut self) -> Task<Message> {
        if self.surface.is_some() {
            return Task::none();
        }
        if self.outputs.is_empty() {
            // Nothing to open on; a monitor-added event reopens.
            eprintln!("translate: no outputs; overlay closed until one appears");
            return Task::none();
        }
        let same = self
            .output
            .as_ref()
            .and_then(|cur| self.outputs.iter().find(|o| o.name == cur.name).cloned());
        let output = match same {
            Some(o) => Some(o),
            None => {
                let c = cfg();
                self.margin_left = c.overlay.initial_x;
                self.margin_top = c.overlay.initial_y;
                self.configured_output()
            }
        };
        let open = self.open_surface(output);
        Task::batch([open, self.pipeline_if_active()])
    }

    /// After `id` opened: if the platform shows our surface on a monitor other
    /// than the one we asked for (or we didn't know), follow reality so
    /// the capture region matches what's on screen.
    fn on_landed(&mut self, id: WindowId, monitors: Option<Vec<String>>) -> Task<Message> {
        let Some(monitors) = monitors else {
            return Task::none();
        };
        if Some(id) != self.surface {
            return Task::none(); // moved again since
        }
        let wanted = self.output.as_ref().map(|o| o.name.as_str());
        if wanted.is_some_and(|w| monitors.iter().any(|m| m == w)) {
            return Task::none();
        }
        // Only act on an unambiguous answer.
        let [actual] = monitors.as_slice() else {
            return Task::none();
        };
        let Some(actual) = self.outputs.iter().find(|o| o.name == *actual).cloned() else {
            return Task::none();
        };
        eprintln!(
            "translate: overlay landed on output {} (asked for {}); following it",
            actual.name,
            wanted.unwrap_or("any")
        );
        self.output = Some(actual);
        if self.mode == OverlayMode::Active && self.drag.is_none() {
            self.start_pipeline()
        } else {
            Task::none()
        }
    }

    fn pipeline_if_active(&mut self) -> Task<Message> {
        if self.mode == OverlayMode::Active {
            self.start_pipeline()
        } else {
            Task::none()
        }
    }

    /// The monitor the configured initial_x/initial_y belong to
    /// (`overlay.initial_output`), else the focused one.
    fn configured_output(&self) -> Option<Output> {
        let name = &cfg().overlay.initial_output;
        self.outputs
            .iter()
            .find(|o| !name.is_empty() && o.name == *name)
            .cloned()
            .or_else(|| self.focused_output())
    }

    fn focused_output(&self) -> Option<Output> {
        self.outputs
            .iter()
            .find(|o| o.focused)
            .or_else(|| self.outputs.first())
            .cloned()
    }

    /// Put the overlay at global rect `g`: same surface if `g` is on its
    /// output, else a new surface on `g`'s output.
    fn place_global(&mut self, g: Rect) -> Task<Message> {
        let target = output_for(&self.outputs, g).or_else(|| self.output.clone());
        let (ox, oy) = target.as_ref().map_or((0, 0), |o| (o.x, o.y));
        self.margin_left = g.0 - ox;
        self.margin_top = g.1 - oy;
        self.width = g.2 as i32;
        self.height = g.3 as i32;
        let same_output = target.as_ref().map(|o| &o.name) == self.output.as_ref().map(|o| &o.name);
        match self.surface {
            // One X11 window goes anywhere; margins are from `target` now.
            Some(id) if on_x11() => {
                self.output = target;
                self.move_resize(id, true, true)
            }
            Some(id) if same_output => self.move_resize(id, true, true),
            _ => self.open_surface(target),
        }
    }

    /// Apply the current size and/or position to surface `id`.
    fn move_resize(&self, id: WindowId, size: bool, position: bool) -> Task<Message> {
        let mut tasks: Vec<Task<Message>> = Vec::new();
        if on_x11() {
            let (gx, gy, gw, gh) = self.global_rect();
            if size {
                tasks.push(iced::window::resize(id, iced::Size::new(gw as f32, gh as f32)));
            }
            if position {
                tasks.push(iced::window::move_to(id, Point::new(gx as f32, gy as f32)));
            }
            return Task::batch(tasks);
        }
        if size {
            tasks.push(Task::done(Message::SizeChange {
                id,
                size: (self.width as u32, self.height as u32),
            }));
            tasks.push(self.input_region());
        }
        if position {
            tasks.push(Task::done(Message::MarginChange {
                id,
                margin: (self.margin_top, 0, 0, self.margin_left),
            }));
        }
        Task::batch(tasks)
    }

    /// Open our layer surface on `output` with the current geometry. Any
    /// previous surface goes click-through now and is removed once the new
    /// one has opened (removing first would tear the renderer down).
    fn open_surface(&mut self, output: Option<Output>) -> Task<Message> {
        // Its release would go to the old surface and be filtered out.
        self.drag = None;
        self.opened_once = true;
        if on_x11() {
            return self.open_x11_window(output);
        }
        let mut tasks = Vec::new();
        if let Some(old) = self.surface.take() {
            if let Some(stale) = self.retiring.replace(old) {
                tasks.push(close_surface(stale));
            }
            tasks.push(Task::done(Message::SetInputRegion {
                id: old,
                callback: ActionCallback::new(|_| {}),
            }));
        }
        let name = output.as_ref().map_or("(compositor's choice)", |o| o.name.as_str());
        eprintln!("translate: overlay surface on output {name}");
        let settings = NewLayerShellSettings {
            size: Some((self.width as u32, self.height as u32)),
            layer: Layer::Overlay,
            anchor: Anchor::Top | Anchor::Left,
            // Ignore bars' exclusive zones: margins are from the output edge.
            exclusive_zone: Some(-1),
            margin: Some((self.margin_top, 0, 0, self.margin_left)),
            // Never take keyboard focus from the game.
            keyboard_interactivity: KeyboardInteractivity::None,
            output_option: output
                .as_ref()
                .map_or(OutputOption::None, |o| OutputOption::OutputName(o.name.clone())),
            events_transparent: false,
            namespace: Some(NAMESPACE.to_string()),
        };
        let id = WindowId::unique();
        self.surface = Some(id);
        self.output = output;
        tasks.push(Task::done(Message::NewLayerShell { settings, id }));
        // Queued by iced_layershell until the surface exists.
        tasks.push(self.input_region());
        Task::batch(tasks)
    }

    /// X11: an override-redirect window at the overlay's global rect. The
    /// window manager never sees it, so it has no decorations, takes no
    /// focus and stays where it is put, on every desktop.
    fn open_x11_window(&mut self, output: Option<Output>) -> Task<Message> {
        let mut tasks = Vec::new();
        if let Some(old) = self.surface.take() {
            tasks.push(close_surface(old));
        }
        self.output = output;
        let (gx, gy, gw, gh) = self.global_rect();
        // The shape (sync_x11_shape) is what keeps the game visible, so no
        // compositing is needed. Where something does composite, the
        // window is also see-through, for the boxes' own alpha.
        let compositing = platform::x11::compositing();
        eprintln!("translate: overlay window {gw}x{gh} at ({gx},{gy}), compositing: {compositing:?}");
        let (id, open) = iced::window::open(iced::window::Settings {
            size: iced::Size::new(gw as f32, gh as f32),
            position: iced::window::Position::Specific(Point::new(gx as f32, gy as f32)),
            decorations: false,
            transparent: compositing != platform::x11::Compositing::None,
            level: iced::window::Level::AlwaysOnTop,
            exit_on_close_request: false,
            platform_specific: iced::window::settings::PlatformSpecific {
                application_id: NAMESPACE.to_string(),
                override_redirect: true,
            },
            ..Default::default()
        });
        self.surface = Some(id);
        self.xid = None;
        self.x11_shape = None;
        tasks.push(open.discard());
        Task::batch(tasks)
    }

    /// X11: cut the window down to what is drawn and make only the frame
    /// take clicks. Runs after every update; a no-op unless it changed.
    fn sync_x11_shape(&mut self) {
        let Some(xid) = self.xid else { return };
        let shape = self.wanted_x11_shape();
        if self.x11_shape.as_ref() == Some(&shape) {
            return;
        }
        platform::x11::set_shape(xid, &shape.visible, &shape.input);
        platform::x11::raise(xid);
        self.x11_shape = Some(shape);
    }

    fn wanted_x11_shape(&self) -> X11Shape {
        if self.mode == OverlayMode::Hidden || self.paused {
            return X11Shape::default(); // nothing drawn, click-through everywhere
        }
        let boxes = self.mode == OverlayMode::Active && !self.peek && !self.blank;
        let placed = self.boxes.iter().filter_map(|b| b.placed);
        let subtitle = self.subtitle.as_ref().and_then(|s| s.placed);
        let drawn = placed.chain(subtitle).filter(|_| boxes).map(|p| (p.left, p.top, p.width, p.shown_height));
        x11_shape(self.width, self.height, cfg().overlay.border_width, drawn, self.select)
    }

    fn input_region(&self) -> Task<Message> {
        if on_x11() {
            return Task::none(); // part of the window shape (sync_x11_shape)
        }
        // Paused is drawn like Hidden: click-through everywhere.
        let mode = if self.paused { OverlayMode::Hidden } else { self.mode };
        match self.surface {
            Some(id) => {
                let boxes = self.selectable_rects();
                self.input_boxes.replace(boxes.clone());
                self.region_sent.set(true);
                Task::done(input_region_msg(id, mode, self.width, self.height, boxes))
            }
            None => Task::none(),
        }
    }

    /// The drawn boxes whose text the pointer can select right now, as
    /// whole-px rects (x, y, w, h) inside the overlay: all of them with
    /// `select-text` on, none otherwise.
    fn selectable_rects(&self) -> Vec<(i32, i32, i32, i32)> {
        let shown = self.mode == OverlayMode::Active && !(self.paused || self.peek || self.blank);
        if !(self.select && shown) {
            return Vec::new();
        }
        let placed = self.boxes.iter().filter_map(|b| b.placed);
        let subtitle = self.subtitle.as_ref().and_then(|s| s.placed);
        placed
            .chain(subtitle)
            .filter_map(|p| clip_rect((p.left, p.top, p.width, p.shown_height), self.width, self.height))
            .collect()
    }

    /// `select-text` on or off. Off also drops the selection.
    fn set_select(&mut self, on: bool) {
        if on == self.select {
            return;
        }
        self.select = on;
        self.selection = None;
        self.last_press = None;
        tray::set_select(on);
    }

    /// The text of `target` as drawn, and where its text area starts.
    fn sel_layout(&self, target: SelTarget) -> Option<(&str, iced_graphics::text::Paragraph, Point)> {
        let (content, p, centered) = match target {
            SelTarget::Box(i) => {
                let b = self.boxes.get(i)?;
                (b.text.as_str(), b.placed?, false)
            }
            SelTarget::Subtitle => {
                let s = self.subtitle.as_ref()?;
                (s.text.as_str(), s.placed?, true)
            }
        };
        let pad = cfg().render.padding as f32;
        let para = textsel::layout(content, p.size.max(1.0), p.width - 2.0 * pad, centered);
        Some((content, para, Point::new(p.left + pad, p.top + pad)))
    }

    /// Where the pointer is in `target`'s text.
    fn sel_pos(&self, target: SelTarget) -> Option<textsel::Pos> {
        let (_, para, origin) = self.sel_layout(target)?;
        textsel::hit(&para, self.cursor.x - origin.x, self.cursor.y - origin.y)
    }

    /// A press on a selectable box: one click starts a drag selection, a
    /// second one takes the word, a third the whole box.
    fn on_select_press(&mut self, target: SelTarget) {
        if !self.select {
            return;
        }
        let Some((content, para, origin)) = self.sel_layout(target) else { return };
        let Some(at) = textsel::hit(&para, self.cursor.x - origin.x, self.cursor.y - origin.y) else {
            return;
        };
        let now = Instant::now();
        let clicks = match self.last_press {
            Some((when, at, on, n))
                if on == target
                    && now.duration_since(when) < MULTI_CLICK
                    && (at.x - self.cursor.x).abs() <= MULTI_CLICK_SLOP
                    && (at.y - self.cursor.y).abs() <= MULTI_CLICK_SLOP =>
            {
                n % 3 + 1
            }
            _ => 1,
        };
        let (anchor, head) = match clicks {
            2 => textsel::word(&para, at),
            3 => textsel::all(&para),
            _ => (at, at),
        };
        let text_hash = xxhash_rust::xxh3::xxh3_64(content.as_bytes());
        self.last_press = Some((now, self.cursor, target, clicks));
        self.selection = Some(Selection { target, text_hash, anchor, head, dragging: clicks == 1 });
        if clicks > 1 {
            self.copy_selection();
        }
    }

    /// Drop a selection whose text changed or went away.
    fn prune_selection(&mut self) {
        let Some(sel) = self.selection else { return };
        let current = match sel.target {
            SelTarget::Box(i) => self.boxes.get(i).map(|b| b.text.as_str()),
            SelTarget::Subtitle => self.subtitle.as_ref().map(|s| s.text.as_str()),
        };
        let same = current.is_some_and(|t| xxhash_rust::xxh3::xxh3_64(t.as_bytes()) == sel.text_hash);
        if !(self.select && same) {
            self.selection = None;
        }
    }

    /// Highlight rects of the selection, in overlay px.
    fn selection_rects(&self) -> Vec<(f32, f32, f32, f32)> {
        let Some(sel) = self.selection else { return Vec::new() };
        let Some((_, para, origin)) = self.sel_layout(sel.target) else { return Vec::new() };
        textsel::rects(&para, sel.anchor, sel.head)
            .into_iter()
            .map(|(x, y, w, h)| (origin.x + x, origin.y + y, w, h))
            .collect()
    }

    /// Put the selected text on the clipboard (marked sensitive, like
    /// copy-en). Never logged: only that something was copied.
    fn copy_selection(&self) {
        let Some(sel) = self.selection else { return };
        let Some((_, para, _)) = self.sel_layout(sel.target) else { return };
        let body = textsel::text(&para, sel.anchor, sel.head);
        if body.trim().is_empty() {
            return;
        }
        let spawned = std::thread::Builder::new()
            .name("translate-copy".into())
            .spawn(move || match copy_sensitive(&body) {
                Ok(()) => eprintln!("translate: copied a selection to the clipboard"),
                Err(e) => eprintln!("translate: copy failed: {e}"),
            });
        if let Err(e) = spawned {
            eprintln!("translate: spawn copy failed: {e}");
        }
    }

    /// Only Active runs capture/OCR/MT: entering it starts the pipeline,
    /// leaving it stops the worker and cancels in-flight translation.
    fn set_mode(&mut self, mode: OverlayMode) -> Task<Message> {
        if mode == self.mode {
            return Task::none();
        }
        // An explicit mode change cancels a running auto-detect and ends
        // peek and a follow-focus pause.
        AUTO_SEQ.fetch_add(1, Ordering::AcqRel);
        if std::mem::take(&mut self.peek) {
            tray::set_peek(false);
        }
        self.set_select(false);
        self.paused = false;
        let was_active = self.mode == OverlayMode::Active;
        if matches!(mode, OverlayMode::Active | OverlayMode::FrameOnly) {
            self.last_visible_mode = mode;
        }
        self.mode = mode;
        tray::set_mode(mode);
        self.sync_side_tasks();
        let region = self.input_region();
        if was_active {
            dub_stop();
            stop_worker(self.seed());
            region
        } else if mode == OverlayMode::Active {
            Task::batch([region, self.start_pipeline()])
        } else {
            region
        }
    }

    fn on_mouse(&mut self, event: mouse::Event) -> Task<Message> {
        match event {
            mouse::Event::CursorMoved { position } => {
                self.cursor = position;
                if self.drag.is_some() {
                    return self.apply_drag();
                }
                if let Some(sel) = self.selection.filter(|s| s.dragging) {
                    if let Some(head) = self.sel_pos(sel.target) {
                        self.selection = Some(Selection { head, ..sel });
                    }
                }
                Task::none()
            }
            mouse::Event::ButtonReleased(MouseButton::Left) => {
                // A drag selection ends here: copy it, or forget a plain click.
                if let Some(sel) = self.selection.filter(|s| s.dragging) {
                    if sel.anchor == sel.head {
                        self.selection = None;
                    } else {
                        self.selection = Some(Selection { dragging: false, ..sel });
                        self.copy_selection();
                    }
                }
                match self.drag.take() {
                    Some(d) if d.moved => self.finish_drag(),
                    _ => Task::none(),
                }
            }
            _ => Task::none(),
        }
    }

    /// Moved/resized: follow the region to another monitor if its center
    /// crossed over, and restart the pipeline on the new region.
    fn finish_drag(&mut self) -> Task<Message> {
        let g = self.global_rect();
        let crossed = output_for(&self.outputs, g).is_some_and(|target| {
            self.output.as_ref().is_some_and(|cur| cur.name != target.name)
        });
        let place = if crossed { self.place_global(g) } else { Task::none() };
        Task::batch([place, self.pipeline_if_active()])
    }

    fn apply_drag(&mut self) -> Task<Message> {
        let (Some(drag), Some(id)) = (self.drag, self.surface) else {
            return Task::none();
        };

        // The cursor is surface-local. On an axis where the drag moves the
        // surface origin (Move, W, N edges) the surface follows the cursor,
        // so the offset from the fixed grab point is what's left to move.
        // On the other axes the origin stays put and the edge tracks the
        // cursor from the press-time size. (Re-basing on the last cursor
        // each step double-counts the surface move: the frame trails.)
        let (moves_l, moves_r, moves_t, moves_b) = drag.kind.moving_edges();

        let mut left = self.margin_left;
        let mut top = self.margin_top;
        let mut right = self.margin_left + self.width;
        let mut bottom = self.margin_top + self.height;

        if on_x11() {
            // Absolute: each moving edge is its press-time position plus
            // how far the pointer has travelled on screen since.
            let (Some(((px, py), (press_left, press_top))), Some((cx, cy))) =
                (drag.press_screen, platform::x11::pointer())
            else {
                return Task::none();
            };
            let (dx, dy) = (cx - px, cy - py);
            if moves_l {
                left = press_left + dx;
            }
            if moves_r {
                right = press_left + drag.press_w + dx;
            }
            if moves_t {
                top = press_top + dy;
            }
            if moves_b {
                bottom = press_top + drag.press_h + dy;
            }
        } else {
            let dx = (self.cursor.x - drag.grab.x).round() as i32;
            let dy = (self.cursor.y - drag.grab.y).round() as i32;
            if moves_l {
                left += dx;
                if moves_r {
                    right += dx;
                }
            } else if moves_r {
                right = left + drag.press_w + dx;
            }
            if moves_t {
                top += dy;
                if moves_b {
                    bottom += dy;
                }
            } else if moves_b {
                bottom = top + drag.press_h + dy;
            }
        }

        if right - left < MIN_W {
            if moves_l && !moves_r {
                left = right - MIN_W;
            } else if moves_r && !moves_l {
                right = left + MIN_W;
            }
        }
        if bottom - top < MIN_H {
            if moves_t && !moves_b {
                top = bottom - MIN_H;
            } else if moves_b && !moves_t {
                bottom = top + MIN_H;
            }
        }

        let new_w = right - left;
        let new_h = bottom - top;
        let size_changed = new_w != self.width || new_h != self.height;
        let margin_changed = top != self.margin_top || left != self.margin_left;
        if !size_changed && !margin_changed {
            return Task::none();
        }

        self.margin_top = top;
        self.margin_left = left;
        self.width = new_w;
        self.height = new_h;

        if !drag.moved {
            // Translations are positioned for the old region: drop them and
            // pause the pipeline until the button is released.
            if let Some(d) = self.drag.as_mut() {
                d.moved = true;
            }
            self.boxes.clear();
            self.shown_text = None;
            dub_stop();
            if self.mode == OverlayMode::Active {
                stop_worker(None);
            }
        }

        self.move_resize(id, size_changed, margin_changed)
    }

    fn view(&self, id: WindowId) -> Element<'_, Message> {
        if Some(id) != self.surface {
            return empty_view(); // retiring surface
        }
        match self.mode {
            OverlayMode::Hidden => empty_view(),
            _ if self.paused => empty_view(),
            OverlayMode::FrameOnly | OverlayMode::Active => self.framed_view(),
        }
    }

    fn framed_view(&self) -> Element<'_, Message> {
        let frame = self.frame_layer();
        // Peek: the frame only, so the source text shows.
        if self.mode != OverlayMode::Active || self.peek || self.blank {
            return frame;
        }
        let subtitle = self.subtitle.as_ref().and_then(|s| Some((s, s.placed?)));
        if self.boxes.is_empty() && subtitle.is_none() {
            return frame;
        }
        let mut stack = Stack::new()
            .width(Length::Fill)
            .height(Length::Fill)
            .push(frame);
        for (i, b) in self.boxes.iter().enumerate() {
            if let Some(p) = b.placed {
                let select = self.select.then_some(SelTarget::Box(i));
                stack = stack.push(translation_box(&b.text, p, false, select));
            }
        }
        if let Some((s, p)) = subtitle {
            let select = self.select.then_some(SelTarget::Subtitle);
            stack = stack.push(translation_box(&s.text, p, true, select));
        }
        // Over the text, see-through. Plain containers: presses still
        // reach the box underneath.
        for rect in self.selection_rects() {
            stack = stack.push(selection_highlight(rect));
        }
        stack.into()
    }

    /// Fit (and place) any box or subtitle not laid out yet; everything
    /// when the overlay size or the config changed. Runs after each update,
    /// so `view` only reads the result.
    fn relayout(&mut self) {
        let config = cfg();
        let key = (self.width, self.height, Arc::as_ptr(&config) as usize);
        let stale = self.laid_out_for != Some(key);
        self.laid_out_for = Some(key);
        let r = &config.render;
        if stale || self.boxes.iter().any(|b| b.placed.is_none()) {
            let view = (self.width as f32, self.height as f32);
            let placed = place_boxes(&self.boxes, r, view, &mut self.fit_cache);
            for (b, p) in self.boxes.iter_mut().zip(placed) {
                b.placed = Some(p);
            }
        }
        if let Some(sub) = self.subtitle.as_mut().filter(|s| stale || s.placed.is_none()) {
            let view = (self.width as f32, self.height as f32);
            let border = config.overlay.border_width;
            sub.placed = Some(place_subtitle(&sub.text, r, view, border, &mut self.fit_cache));
        }
    }

    fn frame_layer(&self) -> Element<'_, Message> {
        let c = cfg();
        let edge = Length::Fixed(c.overlay.resize_edge as f32);
        let fill = Length::Fill;
        // X11: only the border takes clicks (the window is shaped down to
        // it), so the middle isn't there to grab: the top edge moves.
        let (top_kind, top_cursor) = if on_x11() {
            (DragKind::Move, Interaction::Grab)
        } else {
            (DragKind::ResizeN, Interaction::ResizingVertically)
        };
        let layout = column![
            row![
                zone(edge, fill, DragKind::ResizeNW, Interaction::ResizingDiagonallyDown),
                zone(fill, fill, top_kind, top_cursor),
                zone(edge, fill, DragKind::ResizeNE, Interaction::ResizingDiagonallyUp),
            ]
            .height(edge),
            row![
                zone(edge, fill, DragKind::ResizeW, Interaction::ResizingHorizontally),
                zone(fill, fill, DragKind::Move, Interaction::Grab),
                zone(edge, fill, DragKind::ResizeE, Interaction::ResizingHorizontally),
            ]
            .height(fill),
            row![
                zone(edge, fill, DragKind::ResizeSW, Interaction::ResizingDiagonallyUp),
                zone(fill, fill, DragKind::ResizeS, Interaction::ResizingVertically),
                zone(edge, fill, DragKind::ResizeSE, Interaction::ResizingDiagonallyDown),
            ]
            .height(edge),
        ];

        let border_color = match self.mode {
            // Peek: a faded active border, so it's clear translations are
            // only hidden, not stopped.
            OverlayMode::Active if self.peek => {
                let mut color = c.overlay.border_active.iced();
                color.a *= 0.4;
                color
            }
            OverlayMode::Active => c.overlay.border_active.iced(),
            OverlayMode::FrameOnly => c.overlay.border_frame.iced(),
            OverlayMode::Hidden => unreachable!(),
        };
        let border_width = c.overlay.border_width;

        container(layout)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(move |_: &Theme| container::Style {
                background: None,
                border: Border {
                    color: border_color,
                    width: border_width,
                    radius: 0.0.into(),
                },
                ..Default::default()
            })
            .into()
    }

    fn style(&self, _theme: &Theme) -> iced::theme::Style {
        iced::theme::Style {
            background_color: Color::TRANSPARENT,
            text_color: Color::WHITE,
        }
    }
}

impl DragKind {
    fn moving_edges(self) -> (bool, bool, bool, bool) {
        use DragKind::*;
        match self {
            Move => (true, true, true, true),
            ResizeN => (false, false, true, false),
            ResizeS => (false, false, false, true),
            ResizeE => (false, true, false, false),
            ResizeW => (true, false, false, false),
            ResizeNE => (false, true, true, false),
            ResizeNW => (true, false, true, false),
            ResizeSE => (false, true, false, true),
            ResizeSW => (true, false, false, true),
        }
    }
}

fn zone(
    w: Length,
    h: Length,
    kind: DragKind,
    interaction: Interaction,
) -> Element<'static, Message> {
    mouse_area(Space::new().width(w).height(h))
        .interaction(interaction)
        .on_press(Message::StartDrag(kind))
        .into()
}

/// A translation (or subtitle) box at its placed geometry, in
/// overlay-logical px. With `select` its text can be selected: it takes
/// the pointer, and its border is the frame's, to show that it does.
fn translation_box(content: &str, p: Placed, centered: bool, select: Option<SelTarget>) -> Element<'static, Message> {
    let c = cfg();
    let r = &c.render;
    let text_color = r.text_color.iced();
    let bg = r.background_color.iced();
    let (box_border, border_width) = match select {
        Some(_) => (c.overlay.border_active.iced(), 2.0),
        None => (r.border_color.iced(), 1.0),
    };
    let radius = r.corner_radius;
    // A zero size trips a cosmic-text assert on the UI thread.
    let mut label = text(content.to_string())
        .size(p.size.max(1.0))
        .color(text_color)
        // Same wrapping as `measure_text`, so the fit holds.
        .wrapping(Wrapping::WordOrGlyph);
    if centered {
        label = label.width(Length::Fill).center();
    }
    let body = container(label)
        .padding(r.padding)
        .width(Length::Fixed(p.width))
        .height(p.height.map_or(Length::Shrink, Length::Fixed))
        .style(move |_: &Theme| container::Style {
            background: Some(Background::Color(bg)),
            border: Border {
                color: box_border,
                width: border_width,
                radius: radius.into(),
            },
            text_color: Some(text_color),
            ..Default::default()
        });
    let body: Element<'static, Message> = match select {
        Some(target) => mouse_area(body)
            .interaction(Interaction::Text)
            .on_move(move |at| Message::SelectMove(target, at))
            .on_press(Message::SelectPress(target))
            .into(),
        None => body.into(),
    };

    container(body)
        .padding(Padding {
            top: p.top,
            left: p.left,
            right: 0.0,
            bottom: 0.0,
        })
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}

/// One row of a text selection, drawn over the text.
fn selection_highlight((x, y, w, h): (f32, f32, f32, f32)) -> Element<'static, Message> {
    const TINT: Color = Color { r: 0.30, g: 0.55, b: 1.0, a: 0.45 };
    let bar = container(Space::new().width(Length::Fixed(w)).height(Length::Fixed(h)))
        .style(|_: &Theme| container::Style { background: Some(Background::Color(TINT)), ..Default::default() });
    container(bar)
        .padding(Padding { top: y.max(0.0), left: x.max(0.0), right: 0.0, bottom: 0.0 })
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}

// ---------------------------------------------------------------------------
// Auto-fit layout
// ---------------------------------------------------------------------------

/// Where a box is drawn and at what text size (overlay-logical px).
#[derive(Debug, Clone, Copy)]
struct Placed {
    left: f32,
    top: f32,
    width: f32,
    /// None: as tall as the text needs.
    height: Option<f32>,
    /// Height it takes on screen (for a None `height`: the fitted text).
    shown_height: f32,
    size: f32,
}

/// (text hash, text-area width bits, max text height bits, min size bits,
/// max size bits).
type FitKey = (u64, u32, u32, u32, u32);

#[derive(Debug, Clone, Copy)]
struct Fit {
    size: f32,
    /// Laid-out text extent at `size`.
    width: f32,
    height: f32,
}

/// Fit-cache entries before it's cleared (a long session sees many lines).
const FIT_CACHE_MAX: usize = 512;
/// OCR rects hug the glyphs; bleed a few px so the source ink doesn't
/// peek out around the English.
const BLEED: f32 = 4.0;
/// Subtitle box: at most this share of the overlay's width / height.
const SUBTITLE_MAX_W: f32 = 0.8;
const SUBTITLE_MAX_H: f32 = 0.45;
const SUBTITLE_MIN_MS: u64 = 4000;
const SUBTITLE_MS_PER_CHAR: u64 = 60;

/// Padding + the 1 px border on both sides: box size minus text area.
fn box_inset(r: &config::Render) -> f32 {
    2.0 * (r.padding as f32 + 1.0)
}

/// Auto-fit range of a box whose source glyphs are `glyph` px tall (None:
/// unknown, e.g. subtitles): (min, start) text size. "match" starts at
/// glyph × match_scale within [min, max]; "fixed" at text_size.
fn size_range(r: &config::Render, glyph: Option<f32>) -> (f32, f32) {
    // A zero size trips a cosmic-text assert.
    let lo = r.min_text_size.max(1.0);
    match matched_glyph(r, glyph) {
        Some(g) => (lo, (g * r.match_scale).round().min(r.max_text_size).max(lo)),
        None => {
            let hi = r.text_size.max(1.0);
            (lo.min(hi), hi)
        }
    }
}

/// The glyph size the text size follows, if any.
fn matched_glyph(r: &config::Render, glyph: Option<f32>) -> Option<f32> {
    glyph.filter(|g| r.size_mode != "fixed" && g.is_finite() && *g > 0.0)
}

/// "match": the English shrinks to at most this share of its start size
/// before its box grows instead, so it stays about the game's size.
const MATCH_MIN_SHRINK: f32 = 0.8;

/// Smallest size a box's English shrinks to before the box grows: the
/// minimum, or for matched text MATCH_MIN_SHRINK of its start size.
fn shrink_floor(r: &config::Render, glyph: Option<f32>, (lo, hi): (f32, f32)) -> f32 {
    match matched_glyph(r, glyph) {
        Some(_) => (hi * MATCH_MIN_SHRINK).round().max(lo).min(hi),
        None => lo,
    }
}

/// Extent of `content` laid out like the rendered text (default font,
/// line height and shaping; word-or-glyph wrap) at `size` within `width`.
fn measure_text(content: &str, size: f32, width: f32) -> iced::Size {
    use iced_runtime::core::text::Paragraph as _;
    textsel::layout(content, size, width, false).min_bounds()
}

/// The largest whole-px text size in [lo, hi] at which `content` fits
/// `max_h` when wrapped at `width` (hi exactly when it fits; lo when
/// nothing does). Cached: streaming partials re-measure only new text.
fn fit_text(
    cache: &mut HashMap<FitKey, Fit>,
    content: &str,
    width: f32,
    max_h: f32,
    (lo, hi): (f32, f32),
) -> Fit {
    let key = (
        xxhash_rust::xxh3::xxh3_64(content.as_bytes()),
        width.to_bits(),
        max_h.to_bits(),
        lo.to_bits(),
        hi.to_bits(),
    );
    if let Some(fit) = cache.get(&key) {
        return *fit;
    }
    let measure = |size: f32| {
        let extent = measure_text(content, size, width);
        Fit { size, width: extent.width, height: extent.height }
    };
    let fits = |f: &Fit| f.height <= max_h + 0.5;
    let fit = 'search: {
        let full = measure(hi);
        if fits(&full) || hi <= lo {
            break 'search full;
        }
        let smallest = measure(lo);
        if !fits(&smallest) {
            break 'search smallest;
        }
        // Binary search over lo + k px: k_ok fits, k_bad doesn't (hi).
        let steps = (hi - lo).ceil() as u32;
        let (mut k_ok, mut best, mut k_bad) = (0u32, smallest, steps);
        while k_bad - k_ok > 1 {
            let k = (k_ok + k_bad) / 2;
            let f = measure((lo + k as f32).min(hi));
            if fits(&f) {
                (k_ok, best) = (k, f);
            } else {
                k_bad = k;
            }
        }
        best
    };
    if cache.len() >= FIT_CACHE_MAX {
        cache.clear();
    }
    cache.insert(key, fit);
    fit
}

/// A box's rect before any growth: over its source rect plus BLEED,
/// clamped up to the minimum box size. For `shrink` boxes the height is
/// the most the English may take before the text shrinks.
fn base_rect(b: &RenderBox, r: &config::Render) -> (f32, f32, f32, f32) {
    let left = (b.x - BLEED).max(0.0);
    let top = (b.y - BLEED).max(0.0);
    // Source rects from OCR can be very small (e.g. 51x21 name plates,
    // 60x16 UI labels). Clamp up so the English is legible.
    let width = b.w.max(r.min_box_width as f32) + (b.x - left) + BLEED;
    let height = b.h.max(r.min_box_height as f32) + (b.y - top) + BLEED;
    (left, top, width, height)
}

/// Auto-fit every box. Name plates go first (see `place_label`); any
/// other box that overflows even at its shrink floor grows to fit, into
/// free space where there is some (see `grow`), shrinking further only
/// where that space runs out.
fn place_boxes(
    boxes: &[RenderBox],
    r: &config::Render,
    (view_w, view_h): (f32, f32),
    cache: &mut HashMap<FitKey, Fit>,
) -> Vec<Placed> {
    let inset = box_inset(r);
    let mut rects: Vec<_> = boxes.iter().map(|b| base_rect(b, r)).collect();
    // Plates first: their final rects bound the other boxes' growth.
    let labels: Vec<Option<Placed>> = boxes
        .iter()
        .zip(&mut rects)
        .map(|(b, rect)| {
            let p = place_label(b, *rect, r, view_w, cache)?;
            *rect = (p.left, p.top, p.width, p.height.unwrap_or(rect.3));
            Some(p)
        })
        .collect();
    boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            if let Some(p) = labels[i] {
                return p;
            }
            let (left, top, width, height) = rects[i];
            let room = height - inset;
            let range = size_range(r, b.glyph);
            if b.shrink {
                let fit = fit_text(cache, &b.text, width - inset, room, range);
                let shown_height = fit.height.ceil() + 2.0 * r.padding as f32;
                return Placed { left, top, width, height: None, shown_height, size: fit.size };
            }
            let floor = shrink_floor(r, b.glyph, range);
            let fit = fit_text(cache, &b.text, width - inset, room, (floor, range.1));
            if fit.height <= room + 0.5 {
                return Placed { left, top, width, height: Some(height), shown_height: height, size: fit.size };
            }
            // Where the free space around the box can't take the English
            // even at `floor`, shrink it further (down to the minimum).
            let (ceiling, bottom) = free_span(&rects, i, view_h);
            let free = (bottom - ceiling - inset).max(room);
            let fit = if fit.height > free + 0.5 && floor > range.0 {
                fit_text(cache, &b.text, width - inset, free, (range.0, floor))
            } else {
                fit
            };
            let (top, height) = grow(&rects, i, fit.height.ceil() + inset, view_h);
            Placed { left, top, width, height: Some(height), shown_height: height, size: fit.size }
        })
        .collect()
}

/// A name plate (or other short one-line label, see `is_label`): one line
/// at the largest size (up to its start size) whose line fits the plate's
/// height, the box widened to the English instead of wrapping it — toward
/// the overlay's middle, as plates hug the text box's edges. None for
/// other boxes, or when one line wouldn't fit across the overlay.
fn place_label(
    b: &RenderBox,
    (left, top, width, height): (f32, f32, f32, f32),
    r: &config::Render,
    view_w: f32,
    cache: &mut HashMap<FitKey, Fit>,
) -> Option<Placed> {
    if !b.label {
        return None;
    }
    let inset = box_inset(r);
    let fit = fit_text(cache, &b.text, f32::INFINITY, height - inset, size_range(r, b.glyph));
    // Slack so the rendered text doesn't wrap one px earlier than measured.
    let w = (fit.width.ceil() + inset + 2.0).max(width);
    if w > view_w {
        return None;
    }
    let h = (fit.height.ceil() + inset).max(height);
    let left = if left + width / 2.0 > view_w / 2.0 { left + width - w } else { left };
    Some(Placed {
        left: left.clamp(0.0, view_w - w),
        top: (top + height / 2.0 - h / 2.0).max(0.0),
        width: w,
        height: Some(h),
        shown_height: h,
        size: fit.size,
    })
}

/// The free vertical span around box `i` of `rects`: (bottom of the
/// nearest box above, top of the nearest one below), else the overlay's
/// edges. Only boxes sharing some of its columns count.
fn free_span(rects: &[(f32, f32, f32, f32)], i: usize, view_h: f32) -> (f32, f32) {
    let (left, top, width, height) = rects[i];
    let mid = top + height / 2.0;
    let mut floor = view_h.max(top + height);
    let mut ceiling = 0.0f32;
    for (j, &(l, t, w, h)) in rects.iter().enumerate() {
        if j == i || l >= left + width || left >= l + w {
            continue;
        }
        if t >= mid {
            floor = floor.min(t.max(top + height));
        } else if t + h <= mid {
            ceiling = ceiling.max((t + h).min(top));
        }
    }
    (ceiling, floor)
}

/// Make box `i` of `rects` `needed` px tall: downward while that stays
/// clear of the boxes below it and inside the overlay, else shifted up
/// into the free space above. Overlaps only when neither has room.
fn grow(rects: &[(f32, f32, f32, f32)], i: usize, needed: f32, view_h: f32) -> (f32, f32) {
    let top = rects[i].1;
    let (ceiling, floor) = free_span(rects, i, view_h);
    if top + needed <= floor {
        return (top, needed);
    }
    ((floor - needed).max(ceiling).min(top), needed)
}

/// Subtitle box: centered at the bottom of the overlay, at most 80% of
/// its width, auto-fit, shrink-wrapped to the text.
fn place_subtitle(
    content: &str,
    r: &config::Render,
    (view_w, view_h): (f32, f32),
    border: f32,
    cache: &mut HashMap<FitKey, Fit>,
) -> Placed {
    let inset = box_inset(r);
    let max_w = (view_w * SUBTITLE_MAX_W).max(view_w.min(r.min_box_width as f32));
    let max_h = (view_h * SUBTITLE_MAX_H).max(r.min_box_height as f32);
    let fit = fit_text(cache, content, max_w - inset, max_h - inset, size_range(r, None));
    // Slack so the rendered text doesn't wrap one px earlier than measured.
    let width = (fit.width.ceil() + inset + 2.0).clamp(inset.min(max_w), max_w);
    let height = fit.height.ceil() + inset;
    let margin = border + 6.0;
    Placed {
        left: ((view_w - width) / 2.0).max(0.0),
        top: (view_h - height - margin).max(0.0),
        width,
        height: Some(height),
        shown_height: height,
        size: fit.size,
    }
}

fn empty_view() -> Element<'static, Message> {
    container(Space::new().width(Length::Fill).height(Length::Fill))
        .width(Length::Fill)
        .height(Length::Fill)
        .style(|_: &Theme| container::Style {
            background: None,
            ..Default::default()
        })
        .into()
}

/// How often a shown X11 overlay puts itself back on top.
const X11_RAISE_EVERY: Duration = Duration::from_secs(1);

/// X11 window shape, as rects (x, y, w, h) in window px.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct X11Shape {
    /// What is drawn: everything else of the window doesn't exist.
    visible: Vec<(i32, i32, i32, i32)>,
    /// What takes pointer input; the rest is click-through.
    input: Vec<(i32, i32, i32, i32)>,
}

/// Shape of a shown `w`x`h` X11 overlay: the frame's `border` ring plus
/// each drawn box (left, top, width, height), clipped to the window. The
/// ring takes clicks (move/resize); boxes let them through to the game,
/// unless `boxes_take_input` (their text is being selected).
fn x11_shape(
    w: i32,
    h: i32,
    border: f32,
    drawn: impl Iterator<Item = (f32, f32, f32, f32)>,
    boxes_take_input: bool,
) -> X11Shape {
    let border = (border.ceil() as i32).clamp(1, (w.min(h) / 2).max(1));
    let ring = [
        (0, 0, w, border),
        (0, h - border, w, border),
        (0, border, border, h - 2 * border),
        (w - border, border, border, h - 2 * border),
    ];
    let mut shape = X11Shape { visible: ring.to_vec(), input: ring.to_vec() };
    for rect in drawn.filter_map(|rect| clip_rect(rect, w, h)) {
        shape.visible.push(rect);
        if boxes_take_input {
            shape.input.push(rect);
        }
    }
    shape
}

/// (left, top, width, height) as the whole-px rect covering it inside a
/// `w`x`h` surface; None when nothing of it is inside.
fn clip_rect((left, top, width, height): (f32, f32, f32, f32), w: i32, h: i32) -> Option<(i32, i32, i32, i32)> {
    let (x0, y0) = ((left.floor() as i32).max(0), (top.floor() as i32).max(0));
    let (x1, y1) = (((left + width).ceil() as i32).min(w), ((top + height).ceil() as i32).min(h));
    (x1 > x0 && y1 > y0).then_some((x0, y0, x1 - x0, y1 - y0))
}

/// Destroy surface `id` (ours to close: a retired or orphaned one).
fn close_surface(id: WindowId) -> Task<Message> {
    if on_x11() { iced::window::close(id) } else { Task::done(Message::RemoveWindow(id)) }
}

/// The frame's `hit_border` ring takes the pointer, plus `boxes` (rects
/// inside the surface: boxes whose text is being selected).
fn input_region_msg(id: WindowId, mode: OverlayMode, w: i32, h: i32, boxes: Vec<(i32, i32, i32, i32)>) -> Message {
    let hb = cfg().overlay.hit_border as i32;
    Message::SetInputRegion {
        id,
        callback: ActionCallback::new(move |region| match mode {
            OverlayMode::Hidden => {} // click-through everywhere
            OverlayMode::FrameOnly | OverlayMode::Active => {
                region.add(0, 0, w, h);
                region.subtract(hb, hb, (w - 2 * hb).max(0), (h - 2 * hb).max(0));
                for &(x, y, bw, bh) in &boxes {
                    region.add(x, y, bw, bh);
                }
            }
        }),
    }
}

fn parse_mode(s: &str) -> OverlayMode {
    match s {
        "active" => OverlayMode::Active,
        "hidden" => OverlayMode::Hidden,
        _ => OverlayMode::FrameOnly,
    }
}

fn ipc_subscription() -> impl futures::Stream<Item = Message> {
    use futures::StreamExt;
    ipc::listener_stream().map(Message::Ipc)
}

/// Clear the translator's in-memory session (names, context, translation
/// memory) and the dub's (audio cache, recent lines). Off the UI thread:
/// it may wait for a running translation.
fn forget_session() {
    let spawned = std::thread::Builder::new()
        .name("translate-forget".into())
        .spawn(|| {
            translate::reset_session();
            dub::clear_cache();
            dub_forget();
            eprintln!("translate: session memory cleared");
        });
    if let Err(e) = spawned {
        eprintln!("translate: spawn forget failed: {e}");
    }
}

/// Run `f` on a fresh thread; the future resolves with its result (None
/// if the thread couldn't be spawned or panicked).
fn off_thread<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> impl Future<Output = Option<T>> + Send + 'static {
    let (tx, rx) = futures::channel::oneshot::channel();
    // On spawn failure the closure (and `tx`) is dropped: rx yields Err.
    let _ = std::thread::Builder::new()
        .name("translate-helper".into())
        .spawn(move || {
            let _ = tx.send(f());
        });
    async move { rx.await.ok() }
}

/// Fetch the monitor list on a helper thread (the lookup blocks, so
/// never on the UI thread), then continue with `then`.
fn lookup_outputs(then: AfterOutputs) -> Task<Message> {
    Task::perform(off_thread(query_outputs), move |outputs| {
        Message::Outputs(outputs.flatten(), then)
    })
}

/// The output holding `g`'s center; failing that, the one it overlaps most.
fn output_for(outputs: &[Output], g: Rect) -> Option<Output> {
    let (cx, cy) = (g.0 + g.2 as i32 / 2, g.1 + g.3 as i32 / 2);
    let contains = |o: &&Output| cx >= o.x && cx < o.x + o.w && cy >= o.y && cy < o.y + o.h;
    if let Some(o) = outputs.iter().find(contains) {
        return Some(o.clone());
    }
    let overlap = |o: &Output| {
        let w = ((g.0 + g.2 as i32).min(o.x + o.w) - g.0.max(o.x)).max(0) as i64;
        let h = ((g.1 + g.3 as i32).min(o.y + o.h) - g.1.max(o.y)).max(0) as i64;
        w * h
    };
    outputs
        .iter()
        .map(|o| (overlap(o), o))
        .filter(|(area, _)| *area > 0)
        .max_by_key(|(area, _)| *area)
        .map(|(_, o)| o.clone())
}

// ---------------------------------------------------------------------------
// Render channel
// ---------------------------------------------------------------------------

/// One render update for the UI. `done` marks a translation's final
/// result; earlier ones are streaming partials.
#[derive(Debug, Clone)]
struct RenderUpdate {
    generation: u64,
    /// The screen job it belongs to (see `next_job`).
    job: u64,
    text_hash: u64,
    boxes: Vec<RenderBox>,
    done: bool,
}

/// One translation as drawn, in overlay-logical px. The source text is
/// kept for copy-jp only (memory, never logged).
#[derive(Debug, Clone)]
struct RenderBox {
    x: f32,
    y: f32,
    w: f32,
    /// Source rect height: the English is fit into it. For `shrink`
    /// boxes, the most it takes before the text shrinks.
    h: f32,
    /// As tall as the text needs (vertical columns, see `RenderMap`).
    shrink: bool,
    /// Glyph size of the source text (see `glyph_sizes`); None = unknown.
    glyph: Option<f32>,
    /// A name plate or similar short label (see `place_label`).
    label: bool,
    /// Index of its (first) source box in the job's boxes.
    slot: usize,
    text: String,
    source: String,
    /// Final geometry and text size; None until `App::relayout`.
    placed: Option<Placed>,
}

/// A spoken line's translation (see `submit_subtitle`). `done` = final.
#[derive(Debug, Clone)]
struct SubtitleUpdate {
    seq: u64,
    text: String,
    source: String,
    done: bool,
}

#[derive(Debug, Clone)]
struct Subtitle {
    seq: u64,
    text: String,
    source: String,
    placed: Option<Placed>,
}

/// Boxes of screen job `job` whose source text left the screen (by job
/// box index, see `RenderBox::slot`); None = all of them.
#[derive(Debug, Clone)]
struct Hide {
    generation: u64,
    job: u64,
    slots: Option<Vec<usize>>,
}

/// What the pipeline threads send the iced runtime.
enum PipelineEvent {
    Render(RenderUpdate),
    Subtitle(SubtitleUpdate),
    Hide(Hide),
    Blank(bool),
}

/// Pipeline threads → iced runtime.
static RENDER_TX: OnceLock<UnboundedSender<PipelineEvent>> = OnceLock::new();
static RENDER_RX: Mutex<Option<futures::channel::mpsc::UnboundedReceiver<PipelineEvent>>> =
    Mutex::new(None);

fn init_render_channel() {
    if RENDER_TX.get().is_some() {
        return;
    }
    let (tx, rx) = unbounded();
    let _ = RENDER_TX.set(tx);
    *lock(&RENDER_RX) = Some(rx);
}

fn render_updates_subscription() -> impl futures::Stream<Item = Message> {
    use futures::StreamExt;
    let rx = lock(&RENDER_RX).take().expect("render rx already consumed");
    rx.map(|event| match event {
        PipelineEvent::Render(update) => Message::Translated(update),
        PipelineEvent::Hide(hide) => Message::Hide(hide),
        PipelineEvent::Subtitle(update) => Message::Subtitle(update),
        PipelineEvent::Blank(on) => Message::Blank(on),
    })
}

fn send_event(event: PipelineEvent) {
    if let Some(tx) = RENDER_TX.get() {
        let _ = tx.unbounded_send(event);
    }
}

fn send_update(update: RenderUpdate) {
    send_event(PipelineEvent::Render(update));
}

/// Push a partial translation set to the renderer. Streaming backends
/// call this as tokens arrive; each call replaces the box list. Boxes are
/// in OCR (buffer) px; partials of a superseded or stale job are dropped.
pub fn send_partial(boxes: Vec<translate::TranslatedBox>) {
    let target = lock(&MT)
        .inflight
        .as_ref()
        .filter(|f| !f.superseded.load(Ordering::Acquire))
        .map(|f| f.kind.clone());
    match target {
        Some(JobKind::Screen { generation, text_hash, map }) if gen_is_current(generation) => {
            send_update(RenderUpdate {
                generation,
                job: map.job,
                text_hash,
                boxes: map.apply(boxes),
                done: false,
            });
        }
        Some(JobKind::Subtitle { seq }) => {
            if let Some(b) = boxes.into_iter().next().filter(|b| !b.translated.trim().is_empty()) {
                send_event(PipelineEvent::Subtitle(SubtitleUpdate {
                    seq,
                    text: b.translated,
                    source: b.original,
                    done: false,
                }));
            }
        }
        _ => {}
    }
}

/// Width range for the English of a vertical (tategaki) column, which is
/// laid out horizontally instead of squeezed into the column.
const VERTICAL_MIN_W: f32 = 160.0;
const VERTICAL_MAX_W: f32 = 360.0;
/// One horizontal line of at most LABEL_MAX_CHARS characters, under
/// LABEL_ASPECT line heights wide, reads as a name plate / short label.
const LABEL_MAX_CHARS: usize = 8;
const LABEL_ASPECT: f32 = 7.0;

/// OCR box geometry (crop buffer px) → overlay-logical px. The crop's
/// origin sits at `off` inside the overlay (non-zero when the overlay
/// starts left of / above the window).
#[derive(Clone)]
struct RenderMap {
    off_x: f32,
    off_y: f32,
    scale: f32, // buffer px per logical px
    /// Overlay width (logical px), to keep relaid-out boxes inside.
    view_w: f32,
    /// Source glyph size per OCR box of the job, in its order (buffer px,
    /// see `glyph_sizes`); empty = unknown.
    glyphs: Arc<[f32]>,
    /// The screen job these boxes belong to (0 = none yet).
    job: u64,
}

impl RenderMap {
    fn new((off_x, off_y): (u32, u32), scale: f32, view_w: u32) -> Self {
        let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
        Self {
            off_x: off_x as f32,
            off_y: off_y as f32,
            scale,
            view_w: view_w as f32,
            glyphs: Arc::default(),
            job: 0,
        }
    }

    fn with_glyphs(self, glyphs: Arc<[f32]>) -> Self {
        Self { glyphs, ..self }
    }

    /// The boxes to draw. A blank Japanese line of the same block as a
    /// drawn box (the translator put their shared English in that box's
    /// slot) is folded into it, so the English covers all of its source.
    fn apply(&self, boxes: Vec<translate::TranslatedBox>) -> Vec<RenderBox> {
        // The translator keeps the job's box order: glyphs match by index.
        let aligned = self.glyphs.len() == boxes.len();
        let mut items: Vec<(ocr::OcrBox, String, Option<f32>)> = boxes
            .into_iter()
            .enumerate()
            .map(|(i, b)| {
                let source = ocr::OcrBox {
                    x: b.x,
                    y: b.y,
                    w: b.w,
                    h: b.h,
                    text: b.original,
                    confidence: 1.0,
                };
                (source, b.translated, aligned.then(|| self.glyphs[i]))
            })
            .collect();
        // "" = context-only (non-JP), deduplicated or UI-junk segment.
        let drawn: Vec<bool> = items.iter().map(|(_, t, _)| !t.trim().is_empty()).collect();
        for i in 0..items.len() {
            let line = &items[i].0;
            if drawn[i] || !ocr::has_japanese(&line.text) || ocr::is_vertical(line) {
                continue;
            }
            let host = (0..items.len())
                .filter(|&j| drawn[j] && !is_label(&items[j].0, items[j].2))
                .filter_map(|j| Some((block_gap(&items[j].0, items[j].2, line)?, j)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, j)) = host else { continue };
            let line = items[i].0.clone();
            let host = &mut items[j].0;
            let (x2, y2) = ((host.x + host.w).max(line.x + line.w), (host.y + host.h).max(line.y + line.h));
            host.x = host.x.min(line.x);
            host.y = host.y.min(line.y);
            host.w = x2 - host.x;
            host.h = y2 - host.y;
            host.text.push_str(&line.text);
        }
        items
            .into_iter()
            .zip(drawn)
            .enumerate()
            .filter(|(_, (_, drawn))| *drawn)
            .map(|(slot, ((source, text, glyph), _))| {
                let x = self.off_x + source.x as f32 / self.scale;
                let y = self.off_y + source.y as f32 / self.scale;
                let w = (source.w as f32 / self.scale).max(1.0);
                let h = (source.h as f32 / self.scale).max(1.0);
                let label = is_label(&source, glyph);
                let glyph = glyph.map(|g| g / self.scale);
                // Horizontal text, and merged multi-column tategaki
                // paragraphs wide enough to hold wrapped English, cover
                // their own rect so no source text peeks out.
                if !ocr::is_vertical(&source) || w >= VERTICAL_MIN_W {
                    return RenderBox {
                        x,
                        y,
                        w,
                        h,
                        shrink: false,
                        glyph,
                        label,
                        slot,
                        text,
                        source: source.text,
                        placed: None,
                    };
                }
                // A tall narrow column: render the English horizontally,
                // about as wide as the column is tall, centered on it, at
                // most as tall as the column.
                let width = h.clamp(VERTICAL_MIN_W, VERTICAL_MAX_W).min(self.view_w.max(1.0));
                let left = (x + w / 2.0 - width / 2.0).clamp(0.0, (self.view_w - width).max(0.0));
                RenderBox {
                    x: left,
                    y,
                    w: width,
                    h,
                    shrink: true,
                    glyph,
                    label: false,
                    slot,
                    text,
                    source: source.text,
                    placed: None,
                }
            })
            .collect()
    }
}

/// A name plate or similar short label: one horizontal line (`glyph` = its
/// line height, if known) of few characters, not much wider than tall.
fn is_label(b: &ocr::OcrBox, glyph: Option<f32>) -> bool {
    let line = glyph.unwrap_or(b.h as f32);
    !ocr::is_vertical(b)
        && (b.h as f32) < 1.6 * line
        && (b.w as f32) < LABEL_ASPECT * b.h as f32
        && b.text.trim().chars().count() <= LABEL_MAX_CHARS
}

/// How far horizontal `line` is from `host`'s block (`glyph`: its line
/// height) when it reads as part of it: a line just above or below with a
/// similar height, sharing its columns or left edge, or the rest of the
/// same row. None otherwise.
fn block_gap(host: &ocr::OcrBox, glyph: Option<f32>, line: &ocr::OcrBox) -> Option<f32> {
    if ocr::is_vertical(host) {
        return None;
    }
    let lh = line.h as f32;
    let hh = glyph.unwrap_or(host.h as f32);
    if hh > 1.5 * lh || lh > 1.5 * hh {
        return None;
    }
    let (hx1, hy1) = (host.x as f32, host.y as f32);
    let (hx2, hy2) = (hx1 + host.w as f32, hy1 + host.h as f32);
    let (lx1, ly1) = (line.x as f32, line.y as f32);
    let (lx2, ly2) = (lx1 + line.w as f32, ly1 + lh);
    let x_overlap = hx2.min(lx2) - hx1.max(lx1);
    if hy2.min(ly2) - hy1.max(ly1) >= 0.5 * lh {
        // Same row: the rest of a line OCR'd in pieces.
        let gap = (-x_overlap).max(0.0);
        return (gap <= 2.0 * lh).then_some(gap);
    }
    let gap = (hy1.max(ly1) - hy2.min(ly2)).max(0.0);
    let shares = x_overlap >= 0.5 * host.w.min(line.w) as f32 || (hx1 - lx1).abs() <= 2.0 * lh;
    (shares && gap <= 0.8 * lh).then_some(gap)
}

// ---------------------------------------------------------------------------
// Generations + dedupe
// ---------------------------------------------------------------------------

/// Pipeline generation. Bumped on the UI thread whenever the region or
/// mode changes; a worker exits once its generation is stale, and results
/// tagged with a stale one are dropped.
static GENERATION: AtomicU64 = AtomicU64::new(0);

fn current_gen() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

fn gen_is_current(generation: u64) -> bool {
    current_gen() == generation
}

/// Dedupe state of the current generation. Hashes are committed only once
/// a frame's outcome is final (translated, or nothing to translate), so a
/// failed OCR/MT run is retried on the next frame rather than skipped.
struct Pipe {
    generation: u64,
    /// Last fully handled frame (one-shot path; the stream dedupes itself).
    frame_hash: Option<u64>,
    /// Text whose translation is on screen.
    text_hash: Option<u64>,
    /// OCR checks in a row that found no text.
    empty_checks: u32,
}

static PIPE: Mutex<Pipe> = Mutex::new(Pipe {
    generation: 0,
    frame_hash: None,
    text_hash: None,
    empty_checks: 0,
});

/// Start a new generation: reset dedupe (seeded with the on-screen text,
/// if any), drop queued MT work and cancel the in-flight translation.
fn new_generation(shown_text: Option<u64>) -> u64 {
    let generation = {
        let mut p = lock(&PIPE);
        p.generation += 1;
        p.frame_hash = None;
        p.text_hash = shown_text;
        p.empty_checks = 0;
        GENERATION.store(p.generation, Ordering::Release);
        p.generation
    };
    drop_screen_jobs();
    generation
}

/// Drop queued screen text and cancel the in-flight screen translation.
fn drop_screen_jobs() {
    let cancel = {
        let mut mt = lock(&MT);
        mt.pending = None;
        // Subtitles don't belong to a generation.
        mt.inflight.as_ref().is_some_and(|f| {
            matches!(f.kind, JobKind::Screen { .. }) && !f.superseded.swap(true, Ordering::AcqRel)
        })
    };
    if cancel {
        translate::cancel_inflight();
    }
}

/// Forget the on-screen text so the next OCR result is translated (and
/// re-positioned) even if unchanged.
fn forget_text(generation: u64) {
    let mut p = lock(&PIPE);
    if p.generation == generation {
        p.text_hash = None;
        p.frame_hash = None;
    }
}

fn commit_frame_hash(generation: u64, frame_hash: Option<u64>) {
    let mut p = lock(&PIPE);
    if p.generation == generation && frame_hash.is_some() {
        p.frame_hash = frame_hash;
    }
}

fn frame_hash(img: &image::RgbaImage) -> u64 {
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    h.update(&img.width().to_le_bytes());
    h.update(&img.height().to_le_bytes());
    h.update(img.as_raw());
    h.digest()
}

fn text_hash(boxes: &[ocr::OcrBox]) -> u64 {
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    for b in boxes {
        h.update(b.text.as_bytes());
        h.update(b"\n");
    }
    h.digest()
}

// ---------------------------------------------------------------------------
// Realtime capture worker
// ---------------------------------------------------------------------------

/// OCR a frame once the crop has been pixel-stable this long (typewriter
/// text has landed)...
const STABLE: Duration = Duration::from_millis(400);
/// ...or once a change has been pending this long (blinking cursors and
/// animated icons keep the crop changing forever).
const MAX_PENDING: Duration = Duration::from_millis(1500);
const IDLE_WAIT: Duration = Duration::from_secs(1);
/// Delay before each reopen attempt after a failure; the last one repeats
/// for as long as the worker is live.
const REOPEN_BACKOFF_MS: [u64; 4] = [250, 500, 1000, 2000];
/// Open attempts before falling back when the stream never came up.
const INITIAL_OPEN_ATTEMPTS: usize = 3;
/// A session that lived at least this long resets the failure count.
const SESSION_OK: Duration = Duration::from_secs(5);
/// A session stopping sooner than this pauses before reopening.
const QUICK_STOP: Duration = Duration::from_secs(1);
/// How often an idle stream re-checks the window's geometry.
const REPICK_EVERY: Duration = Duration::from_secs(1);

struct WorkerHandle {
    generation: u64,
    alive: Arc<AtomicBool>,
}

static WORKER: Mutex<Option<WorkerHandle>> = Mutex::new(None);

fn is_worker_running() -> bool {
    lock(&WORKER)
        .as_ref()
        .is_some_and(|w| gen_is_current(w.generation) && w.alive.load(Ordering::Acquire))
}

/// Stop the realtime worker without waiting for it (this runs on the UI
/// thread): the generation bump makes it exit within ~100 ms, drops what
/// it was about to publish and cancels the in-flight translation.
fn stop_worker(shown_text: Option<u64>) {
    lock(&WORKER).take();
    new_generation(shown_text);
}

/// Start (or replace) the realtime worker for `global` under a fresh
/// generation. The previous worker is detached and exits on its own.
fn start_worker(global: Rect, shown_text: Option<u64>) {
    lock(&WORKER).take();
    let generation = new_generation(shown_text);
    let alive = Arc::new(AtomicBool::new(true));
    let alive_flag = Arc::clone(&alive);
    let spawned = std::thread::Builder::new()
        .name("translate-capture".into())
        .spawn(move || {
            // Clears on any exit path so the PollTick fallback can take over.
            struct AliveGuard(Arc<AtomicBool>);
            impl Drop for AliveGuard {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _alive = AliveGuard(alive_flag);
            if catch_unwind(AssertUnwindSafe(|| worker_main(generation, global))).is_err() {
                // No payload: panic messages can embed OCR text.
                eprintln!("translate: worker panicked");
            }
            eprintln!("translate: worker stopped");
        });
    match spawned {
        Ok(_) => *lock(&WORKER) = Some(WorkerHandle { generation, alive }),
        Err(e) => eprintln!("translate: spawn capture worker failed: {e}"),
    }
}

/// Worker body. Holds a persistent capture session on the window under
/// the overlay and feeds stable frames to the OCR stage. Re-picks the
/// window and reopens if the session stops (window closed/recreated,
/// buffer resized) or the window moved/resized. Once it has streamed it
/// keeps retrying while live; if it never comes up it gives up to the
/// one-shot/PollTick fallback.
fn worker_main(generation: u64, global: Rect) {
    let live = || gen_is_current(generation);
    let mut ever_opened = false;
    let mut failures = 0usize;
    while live() {
        match open_stream(global) {
            Ok((mut stream, win, offset)) => {
                ever_opened = true;
                let opened_at = Instant::now();
                let end = pump(stream.as_mut(), generation, global, &win, offset);
                drop(stream);
                match end {
                    Ok(PumpEnd::Cancelled) => return,
                    Ok(end @ (PumpEnd::Stopped | PumpEnd::WindowChanged)) => {
                        // Expected (closed window, buffer realloc, move/resize):
                        // reopen right away; not a failure.
                        if matches!(end, PumpEnd::WindowChanged) {
                            eprintln!("translate: worker: window moved/resized; reopening");
                            // On-screen boxes are positioned for the old
                            // geometry: let the same text through once more.
                            forget_text(generation);
                        } else {
                            eprintln!("translate: worker: capture session stopped; re-picking window");
                        }
                        failures = 0;
                        // Only a session that stops instantly gets a pause, so
                        // a stop/reopen loop can't spin.
                        if opened_at.elapsed() < QUICK_STOP {
                            sleep_while(Duration::from_millis(REOPEN_BACKOFF_MS[0]), &live);
                        }
                        continue;
                    }
                    Err(e) => {
                        eprintln!("translate: worker: stream failed ({e:#}); reopening");
                        if opened_at.elapsed() >= SESSION_OK {
                            failures = 0;
                        }
                        failures += 1;
                    }
                }
            }
            Err(e) => {
                failures += 1;
                // Logged until the backoff caps; after that it just keeps trying.
                if failures <= REOPEN_BACKOFF_MS.len() {
                    eprintln!("translate: worker: open stream failed ({e:#})");
                }
            }
        }
        if !ever_opened && failures >= INITIAL_OPEN_ATTEMPTS {
            eprintln!("translate: worker: stream capture unavailable; one-shot/poll fallback");
            // Capture once so show/capture/set-region still produce a
            // result even with polling off.
            if live() {
                if let Some(_guard) = CaptureGuard::acquire() {
                    if let Err(e) = run_capture(generation, global) {
                        eprintln!("translate: capture failed: {e:#}");
                    }
                }
            }
            return;
        }
        let backoff = REOPEN_BACKOFF_MS[failures.saturating_sub(1).min(REOPEN_BACKOFF_MS.len() - 1)];
        sleep_while(Duration::from_millis(backoff), &live);
    }
}

/// Pick the window under `global` and open a stream on the overlapping
/// part. Returns the stream, the window it was opened against, and where
/// the crop sits inside the overlay.
fn open_stream(
    global: Rect,
) -> anyhow::Result<(Box<dyn platform::FrameStream>, platform::Window, (u32, u32))> {
    let (gx, gy, gw, gh) = global;
    let win = platform::get().window_for_region(gx, gy, gw, gh)?;
    let (local, offset) = window_local_rect(global, &win)
        .ok_or_else(|| anyhow::anyhow!("region doesn't overlap the window"))?;
    // Same window snapshot for the local rect and the scale.
    let stream = platform::get().open_stream(&win, local)?;
    remember_captured(&win);
    let (lx, ly, lw, lh) = local;
    eprintln!(
        "translate: worker: streaming local=({lx},{ly}) {lw}x{lh} offset=({},{}) scale {:.2}",
        offset.0,
        offset.1,
        stream.scale()
    );
    Ok((stream, win, offset))
}

enum PumpEnd {
    Cancelled,
    Stopped,
    WindowChanged,
}

/// Stability gate. Changed frames are held as pending; the pending frame
/// is OCR'd once a STABLE window passes with no change, or once it has
/// been pending for MAX_PENDING. While idle, re-picks the window every
/// REPICK_EVERY: the stream can't see the window move or resize.
fn pump(
    stream: &mut dyn platform::FrameStream,
    generation: u64,
    global: Rect,
    win: &platform::Window,
    offset: (u32, u32),
) -> anyhow::Result<PumpEnd> {
    use platform::FrameEvent;
    let live = || gen_is_current(generation);
    let mut pending: Option<(image::RgbaImage, Instant)> = None;
    // A frame whose OCR found no text, to check once more if it stays put.
    let mut recheck: Option<image::RgbaImage> = None;
    // A drawn box is failing the presence check: look again soon.
    let mut failing = false;
    let mut last_repick = Instant::now();
    loop {
        if !live() {
            return Ok(PumpEnd::Cancelled);
        }
        if pending.is_none() && last_repick.elapsed() >= REPICK_EVERY {
            last_repick = Instant::now();
            if window_changed(global, win) {
                return Ok(PumpEnd::WindowChanged);
            }
        }
        let wait = match &pending {
            Some((_, since)) => STABLE
                .min(MAX_PENDING.saturating_sub(since.elapsed()))
                .max(Duration::from_millis(1)),
            None => IDLE_WAIT,
        };
        let wait = if failing { wait.min(GONE_AFTER) } else { wait };
        let event = stream.next_event(wait, &live)?;
        // Before the stability gate: drawn text whose source left goes now,
        // not once the screen settles.
        failing = match &event {
            FrameEvent::Changed(img) => check_presence(generation, Some(img)),
            FrameEvent::Unchanged if failing => check_presence(generation, None),
            _ => false,
        };
        let ready = match event {
            FrameEvent::Changed(img) => {
                recheck = None;
                let since = pending.take().map_or_else(Instant::now, |(_, since)| since);
                if since.elapsed() >= MAX_PENDING {
                    Some(img)
                } else {
                    pending = Some((img, since));
                    None
                }
            }
            // A presence re-check cut the wait short: keep waiting.
            FrameEvent::Unchanged if failing => None,
            FrameEvent::Unchanged => pending.take().map(|(img, _)| img).or_else(|| recheck.take()),
            FrameEvent::Stopped => return Ok(PumpEnd::Stopped),
        };
        if let Some(img) = ready.filter(|_| live()) {
            let map = RenderMap::new(offset, stream.scale(), global.2);
            match ocr_stage(generation, &img, map, None, true) {
                Ok(again) => recheck = again.then_some(img),
                Err(e) => eprintln!("translate: ocr stage failed: {e:#}"),
            }
        }
    }
}

/// True if the window under `global` is now a different one or moved /
/// resized. Lookup errors (e.g. workspace switched away) count as no
/// change; a closed window surfaces as Stopped instead.
fn window_changed(global: Rect, win: &platform::Window) -> bool {
    let (gx, gy, gw, gh) = global;
    match platform::get().window_for_region(gx, gy, gw, gh) {
        Ok(now) => {
            now.identifier != win.identifier
                || (now.x, now.y, now.w, now.h) != (win.x, win.y, win.w, win.h)
        }
        Err(_) => false,
    }
}

fn sleep_while(d: Duration, live: &dyn Fn() -> bool) {
    let end = Instant::now() + d;
    while live() {
        let now = Instant::now();
        if now >= end {
            break;
        }
        std::thread::sleep((end - now).min(Duration::from_millis(50)));
    }
}

/// Intersect the overlay's global rect with the window's. Returns the
/// window-local logical rect to capture and where its origin sits inside
/// the overlay (logical px), or None if they don't overlap.
fn window_local_rect(
    global: Rect,
    win: &platform::Window,
) -> Option<((u32, u32, u32, u32), (u32, u32))> {
    let (gx, gy, gw, gh) = global;
    let x0 = gx.max(win.x);
    let y0 = gy.max(win.y);
    let x1 = (gx + gw as i32).min(win.x + win.w);
    let y1 = (gy + gh as i32).min(win.y + win.h);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let local = ((x0 - win.x) as u32, (y0 - win.y) as u32, (x1 - x0) as u32, (y1 - y0) as u32);
    Some((local, ((x0 - gx) as u32, (y0 - gy) as u32)))
}

// ---------------------------------------------------------------------------
// One-shot capture (fallback)
// ---------------------------------------------------------------------------

/// True while a one-shot capture is running. Prevents concurrent jobs.
static CAPTURE_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

/// Dedupes the "capture skipped" log during cold model loads.
static SKIP_LOGGED: AtomicBool = AtomicBool::new(false);

/// Releases CAPTURE_IN_FLIGHT on drop, including on panic.
struct CaptureGuard;
impl CaptureGuard {
    fn acquire() -> Option<Self> {
        if CAPTURE_IN_FLIGHT.swap(true, Ordering::SeqCst) {
            None
        } else {
            Some(CaptureGuard)
        }
    }
}
impl Drop for CaptureGuard {
    fn drop(&mut self) {
        CAPTURE_IN_FLIGHT.store(false, Ordering::SeqCst);
    }
}

/// One-shot capture on a helper thread, for when the realtime worker
/// isn't running. No-op if one is already in flight, so rapid commands
/// and poll ticks don't pile up.
fn spawn_capture(generation: u64, global: Rect) {
    let Some(guard) = CaptureGuard::acquire() else {
        // Only log the first miss in a run of skips — a slow first load
        // would otherwise spam one line per poll tick.
        if !SKIP_LOGGED.swap(true, Ordering::SeqCst) {
            eprintln!("translate: capture skipped — another already in flight");
        }
        return;
    };
    let spawned = std::thread::Builder::new()
        .name("translate-oneshot".into())
        .spawn(move || {
            let _guard = guard;
            let r = catch_unwind(AssertUnwindSafe(|| run_capture(generation, global)));
            SKIP_LOGGED.store(false, Ordering::SeqCst);
            match r {
                Ok(Ok(())) => {}
                Ok(Err(e)) => eprintln!("translate: capture failed: {e:#}"),
                // No payload: panic messages can embed OCR text.
                Err(_) => eprintln!("translate: capture panicked"),
            }
        });
    if let Err(e) = spawned {
        eprintln!("translate: spawn capture failed: {e}");
    }
}

/// The overlay is drawing boxes or a subtitle right now (UI thread's word).
static BOXES_DRAWN: AtomicBool = AtomicBool::new(false);
/// ...and their text is selectable (`select-text`).
static SELECTING: AtomicBool = AtomicBool::new(false);
/// The screen, boxes included, as the last `capture_screen` found it:
/// (pipeline generation, hash).
static SCREEN_SEEN: Mutex<Option<(u64, u64)>> = Mutex::new(None);
/// Time for the boxes to leave the screen: the UI redraws, the compositor
/// shows it.
const BLANK_SETTLE: Duration = Duration::from_millis(120);

/// A shot of the composited screen under the overlay without the
/// overlay's own boxes, which would otherwise be read back as text: they
/// come off the screen for the shot. That shows as a blink, so it only
/// happens when the screen (boxes included; they are see-through enough
/// for the game to show in the hash) differs from the last look. None =
/// it doesn't.
fn capture_screen(generation: u64, global: Rect) -> anyhow::Result<Option<image::RgbaImage>> {
    let (x, y, w, h) = global;
    let shot = || platform::get().capture_region(x, y, w, h);
    if !BOXES_DRAWN.load(Ordering::Acquire) {
        *lock(&SCREEN_SEEN) = None;
        return shot().map(Some);
    }
    // Not while their text is being selected: the highlight is a change on
    // the screen like any other, and a press that falls in the blink would
    // go to the game. The screen is read again when `select-text` is off.
    if SELECTING.load(Ordering::Acquire) {
        return Ok(None);
    }
    let seen = (generation, frame_hash(&shot()?));
    if lock(&SCREEN_SEEN).replace(seen) == Some(seen) {
        return Ok(None);
    }
    /// Puts the boxes back, however the shot ends.
    struct Unblank;
    impl Drop for Unblank {
        fn drop(&mut self) {
            send_event(PipelineEvent::Blank(false));
        }
    }
    send_event(PipelineEvent::Blank(true));
    let _unblank = Unblank;
    std::thread::sleep(BLANK_SETTLE);
    shot().map(Some)
}

/// Capture once (per-window, falling back to the composited screen) and
/// run the OCR stage on it.
fn run_capture(generation: u64, global: Rect) -> anyhow::Result<()> {
    let (img, map) = match capture_via_toplevel(global) {
        Ok(v) => v,
        Err(e) => {
            // Once per pipeline run, not once per poll.
            static LOGGED_FOR: AtomicU64 = AtomicU64::new(u64::MAX);
            if LOGGED_FOR.swap(generation, Ordering::AcqRel) != generation {
                eprintln!("translate: per-window capture failed ({e:#}); reading the screen instead");
            }
            let Some(img) = capture_screen(generation, global)? else {
                return Ok(()); // nothing on screen has changed
            };
            let scale = img.width() as f32 / global.2 as f32;
            (img, RenderMap::new((0, 0), scale, global.2))
        }
    };
    let hash = frame_hash(&img);
    // Polls check an empty screen again by themselves.
    ocr_stage(generation, &img, map, Some(hash), false).map(|_| ())
}

fn capture_via_toplevel(global: Rect) -> anyhow::Result<(image::RgbaImage, RenderMap)> {
    let (gx, gy, gw, gh) = global;
    let win = platform::get().window_for_region(gx, gy, gw, gh)?;
    let (local, offset) = window_local_rect(global, &win)
        .ok_or_else(|| anyhow::anyhow!("region doesn't overlap the window"))?;
    // A one-frame stream, so the scale comes from the same window
    // snapshot as `local`.
    let mut stream = platform::get().open_stream(&win, local)?;
    remember_captured(&win);
    match stream.next_event(Duration::from_secs(2), &|| true)? {
        platform::FrameEvent::Changed(img) => {
            Ok((img, RenderMap::new(offset, stream.scale(), global.2)))
        }
        platform::FrameEvent::Unchanged => anyhow::bail!("timed out waiting for a frame"),
        platform::FrameEvent::Stopped => anyhow::bail!("capture session stopped"),
    }
}

// ---------------------------------------------------------------------------
// OCR stage (capture threads) → MT thread
// ---------------------------------------------------------------------------

/// Serializes the OCR stage: the worker (or a detached old one) and a
/// one-shot capture never run it concurrently.
static STAGE_LOCK: Mutex<()> = Mutex::new(());

/// OCR → confidence filter → line merge → JP filter → dedupe → MT
/// thread hand-off (English games: → straight to the dub line, no MT).
/// Runs on the calling capture thread. Skips do nothing: whatever is on
/// screen stays as is.
fn ocr_stage(
    generation: u64,
    img: &image::RgbaImage,
    map: RenderMap,
    frame_hash: Option<u64>,
    clean: bool,
) -> anyhow::Result<bool> {
    let _stage = lock(&STAGE_LOCK);
    if !gen_is_current(generation) {
        return Ok(false);
    }
    if frame_hash.is_some() && lock(&PIPE).frame_hash == frame_hash {
        return Ok(false);
    }
    let snapshot = cfg();
    if snapshot.behavior.debug_dump_capture {
        // Private runtime dir only, never shared /tmp; no dump without it.
        if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") {
            let _ = img.save(std::path::Path::new(&dir).join("translate-capture.png"));
        }
    }

    // ocr.language = "auto": this game's language, decided from its first
    // frames; until then there's nothing to do.
    let Some(language) = source_language(&snapshot, img)? else {
        return Ok(false);
    };
    let en = language == "en";
    let ocr_backend = cached_ocr(&ocr_config(&snapshot.ocr, language))?;
    let t0 = Instant::now();
    let mut boxes = ocr_backend.run(img)?;
    let ocr_ms = t0.elapsed().as_millis() as u64;
    let found = boxes.len();
    // English OCR scores junk (textures, icons) at 0.66–0.86 while real
    // dialogue scored ≥ 0.885 in validation: use a 0.8 floor there.
    let min_conf = if en {
        snapshot.ocr.confidence_threshold.max(EN_MIN_CONFIDENCE)
    } else {
        snapshot.ocr.confidence_threshold
    };
    boxes.retain(|b| b.confidence >= min_conf);
    // Merge before the JP filter so kana-less tails ("……」") stay attached
    // to their paragraph. Non-JP boxes still go to the translator as
    // context (romaji name tags); it returns "" for them, so they're never
    // drawn. Only source-language text decides whether there's anything
    // to do.
    let lines = boxes.clone();
    let boxes = ocr::merge_adjacent_lines(boxes);
    let map = map.with_glyphs(glyph_sizes(&lines, &boxes));
    let jp: Vec<ocr::OcrBox> =
        boxes.iter().filter(|b| ocr::has_source_text(&b.text, language)).cloned().collect();
    eprintln!(
        "translate: ocr {found} boxes → {} {} lines in {} ms",
        jp.len(),
        if en { "EN" } else { "JP" },
        t0.elapsed().as_millis()
    );

    if jp.is_empty() {
        // No text: once a second check agrees (one OCR miss shouldn't
        // flicker), whatever is drawn is gone from the screen.
        let empty = {
            let mut p = lock(&PIPE);
            if p.generation != generation {
                return Ok(false);
            }
            p.empty_checks = p.empty_checks.saturating_add(1);
            p.empty_checks
        };
        if empty >= 2 {
            commit_frame_hash(generation, frame_hash);
        }
        if empty == 2 {
            clear_text(generation, JOB_SEQ.load(Ordering::Acquire));
        }
        return Ok(empty < 2);
    }

    let text_hash = text_hash(&jp);
    // Only while auto-dubbing may ask the screen gate about it.
    let shot = dub_shot(&snapshot, img);
    {
        let mut p = lock(&PIPE);
        if p.generation != generation {
            return Ok(false);
        }
        p.empty_checks = 0;
        if p.text_hash == Some(text_hash) {
            // Same text as on screen (background animated, cursor blinked).
            if frame_hash.is_some() {
                p.frame_hash = frame_hash;
            }
            return Ok(false);
        }
        if en {
            // Nothing to translate: this text is now the shown one.
            publish_en(&mut p, text_hash, frame_hash, jp, ocr_ms, shot);
            return Ok(false);
        }
        // The screen is about to change to this text. If the old text comes
        // back before this job lands (popup closed), it must not be skipped
        // as "on screen": it has to supersede this job.
        p.text_hash = None;
    }
    // What's drawn belongs to the previous screen: replace it now, not when
    // this translation lands (queued, model loading, slow first token), so
    // no box of an earlier screen outlives it. Same as a streaming partial
    // with nothing translated yet; the UI keeps English of unchanged lines.
    let map = RenderMap { job: next_job(), ..map };
    let provisional = RenderUpdate {
        generation,
        job: map.job,
        text_hash,
        boxes: map.apply(boxes.iter().map(untranslated).collect()),
        done: false,
    };
    // Stream frames never hold the overlay: what's under each box can be
    // watched for the text leaving (see `check_presence`).
    let footprint = clean.then(|| footprint(img, &boxes, language));
    let job = MtJob {
        generation,
        text_hash,
        frame_hash,
        map,
        boxes,
        ocr_ms,
        shot,
    };
    submit_mt(job, provisional, footprint);
    Ok(false)
}

// ---------------------------------------------------------------------------
// Presence: hide translations whose source text left the screen
// ---------------------------------------------------------------------------

/// A box's source pixels as SIG_COLS × SIG_ROWS luminance cells.
const SIG_COLS: u32 = 32;
const SIG_ROWS: u32 = 8;
/// A box's text is gone once its cells correlate with the ones it was read
/// from below SIG_MIN_CORR, or keep under SIG_MIN_CONTRAST of their
/// contrast (faded out, box emptied). On recorded gameplay, text still
/// shown stayed ≥ 0.97 (video noise, cursor); gone text fell to ≤ 0.4.
const SIG_MIN_CORR: f32 = 0.7;
const SIG_MIN_CONTRAST: f32 = 0.5;
/// Scene cut / fade: SCENE_SHARE of the crop's SCENE_COLS × SCENE_ROWS
/// cells changed by more than SCENE_DELTA (luminance 0..1) since the text
/// was read. Text still shown: 0.00 there; cuts: 0.68–0.96.
const SCENE_COLS: u32 = 64;
const SCENE_ROWS: u32 = 36;
const SCENE_DELTA: f32 = 0.12;
const SCENE_SHARE: f32 = 0.6;
/// A box goes only after failing for this long: white impact flashes (one
/// or two frames) leave the text in place.
const GONE_AFTER: Duration = Duration::from_millis(150);

/// The screen where a job's text was read (crop buffer px).
struct Footprint {
    size: (u32, u32),
    scene: Vec<f32>,
    /// Per job box: rect and cells (None: not drawn, or already gone).
    boxes: Vec<Option<((u32, u32, u32, u32), Vec<f32>)>>,
}

/// The screen job whose boxes are drawn (the latest submitted).
struct Shown {
    generation: u64,
    job: u64,
    footprint: Footprint,
    /// Per job box: failing the check since (see GONE_AFTER).
    failing: Vec<Option<Instant>>,
}

static SHOWN: Mutex<Option<Shown>> = Mutex::new(None);
static JOB_SEQ: AtomicU64 = AtomicU64::new(0);

/// A new screen job id (ids only grow).
fn next_job() -> u64 {
    JOB_SEQ.fetch_add(1, Ordering::AcqRel) + 1
}

fn footprint(img: &image::RgbaImage, boxes: &[ocr::OcrBox], language: &str) -> Footprint {
    let (w, h) = img.dimensions();
    Footprint {
        size: (w, h),
        scene: cells(img, (0, 0, w, h), SCENE_COLS, SCENE_ROWS),
        boxes: boxes
            .iter()
            .map(|b| {
                let r = (b.x, b.y, b.w, b.h);
                ocr::has_source_text(&b.text, language).then(|| (r, cells(img, r, SIG_COLS, SIG_ROWS)))
            })
            .collect(),
    }
}

/// Mean luminance (0..1) of `cols` × `rows` cells over `rect`, from at
/// most ~64k sampled pixels.
fn cells(img: &image::RgbaImage, (x, y, w, h): (u32, u32, u32, u32), cols: u32, rows: u32) -> Vec<f32> {
    let n = (cols * rows) as usize;
    let (x1, y1) = (x.saturating_add(w).min(img.width()), y.saturating_add(h).min(img.height()));
    let (w, h) = (x1.saturating_sub(x), y1.saturating_sub(y));
    if w == 0 || h == 0 {
        return vec![0.0; n];
    }
    let step = ((w as f64 * h as f64 / 65536.0).sqrt().ceil() as usize).max(1);
    let (raw, stride) = (img.as_raw(), img.width() as usize * 4);
    let (mut sum, mut count) = (vec![0f32; n], vec![0u32; n]);
    for py in (y..y1).step_by(step) {
        let row = (py - y) * rows / h * cols;
        for px in (x..x1).step_by(step) {
            let i = py as usize * stride + px as usize * 4;
            let l = 0.299 * raw[i] as f32 + 0.587 * raw[i + 1] as f32 + 0.114 * raw[i + 2] as f32;
            let c = (row + (px - x) * cols / w) as usize;
            sum[c] += l;
            count[c] += 1;
        }
    }
    sum.iter().zip(&count).map(|(s, &k)| if k > 0 { s / k as f32 / 255.0 } else { 0.0 }).collect()
}

/// `now` (cells of the same rect) still shows the text read as `then`.
fn still_there(then: &[f32], now: &[f32]) -> bool {
    let n = then.len().max(1) as f32;
    let (ma, mb) = (then.iter().sum::<f32>() / n, now.iter().sum::<f32>() / n);
    let (mut ab, mut aa, mut bb) = (0f32, 0f32, 0f32);
    for (a, b) in then.iter().zip(now) {
        let (a, b) = (a - ma, b - mb);
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    if aa < 1e-6 * n {
        return true; // nothing to compare against
    }
    bb >= SIG_MIN_CONTRAST * SIG_MIN_CONTRAST * aa && ab >= SIG_MIN_CORR * (aa * bb).sqrt()
}

fn scene_cut(then: &[f32], now: &[f32]) -> bool {
    let changed = then.iter().zip(now).filter(|(a, b)| (*a - *b).abs() > SCENE_DELTA).count();
    changed as f32 >= SCENE_SHARE * then.len() as f32
}

/// Stream path, every changed frame (before the stability gate) and
/// while waiting (`img` None: the last frame stands): hide the drawn boxes
/// whose source text left the screen — all of them on a scene cut or fade.
/// Our overlay is never in these frames. True while a box is failing but
/// not gone yet: check again within GONE_AFTER.
fn check_presence(generation: u64, img: Option<&image::RgbaImage>) -> bool {
    let now = Instant::now();
    let (job, gone, all) = {
        let mut shown = lock(&SHOWN);
        let Some(s) = shown.as_mut().filter(|s| s.generation == generation) else {
            return false;
        };
        let f = &mut s.footprint;
        if let Some(img) = img {
            if img.dimensions() != f.size {
                return false;
            }
            let (w, h) = f.size;
            let cut = scene_cut(&f.scene, &cells(img, (0, 0, w, h), SCENE_COLS, SCENE_ROWS));
            for (slot, failing) in f.boxes.iter().zip(&mut s.failing) {
                let Some((r, then)) = slot else { continue };
                let fails = cut || !still_there(then, &cells(img, *r, SIG_COLS, SIG_ROWS));
                *failing = if fails { Some(failing.unwrap_or(now)) } else { None };
            }
        }
        let mut gone = Vec::new();
        let mut waiting = false;
        for (i, (slot, failing)) in f.boxes.iter_mut().zip(&mut s.failing).enumerate() {
            match failing {
                Some(since) if slot.is_some() && now.duration_since(*since) >= GONE_AFTER => {
                    *slot = None;
                    *failing = None;
                    gone.push(i);
                }
                Some(_) if slot.is_some() => waiting = true,
                _ => {}
            }
        }
        if gone.is_empty() {
            return waiting;
        }
        let all = f.boxes.iter().all(Option::is_none);
        let job = s.job;
        if all {
            *shown = None;
        }
        (job, gone, all)
    };
    if all {
        clear_text(generation, job);
    } else {
        // If the rest of the text turns out unchanged, the next settled
        // frame redraws it rather than skipping it as shown.
        forget_text(generation);
        send_event(PipelineEvent::Hide(Hide { generation, job, slots: Some(gone) }));
    }
    false
}

/// The text on screen is gone: hide everything up to `job`, drop its
/// translation if still running, and let the same text through again if
/// it comes back (from the translation memory, so at once).
fn clear_text(generation: u64, job: u64) {
    if lock(&SHOWN).as_ref().is_some_and(|s| s.job <= job) {
        *lock(&SHOWN) = None;
    }
    drop_screen_jobs();
    forget_text(generation);
    send_event(PipelineEvent::Hide(Hide { generation, job, slots: None }));
}

/// `b` as a streaming partial shows it before its translation: Japanese
/// as is, the rest (context only, never drawn) blank.
fn untranslated(b: &ocr::OcrBox) -> translate::TranslatedBox {
    translate::TranslatedBox {
        x: b.x,
        y: b.y,
        w: b.w,
        h: b.h,
        original: b.text.clone(),
        translated: if ocr::has_japanese(&b.text) { b.text.clone() } else { String::new() },
    }
}

/// Glyph size of each merged box's text (buffer px): the median height of
/// the OCR lines it was merged from (a vertical column's width) — the
/// merged rect spans all of them. Lines are matched by rect and text.
fn glyph_sizes(lines: &[ocr::OcrBox], merged: &[ocr::OcrBox]) -> Arc<[f32]> {
    let size = |b: &ocr::OcrBox| if ocr::is_vertical(b) { b.w } else { b.h };
    merged
        .iter()
        .map(|m| {
            let inside = |l: &&ocr::OcrBox| {
                l.x >= m.x && l.y >= m.y && l.x + l.w <= m.x + m.w && l.y + l.h <= m.y + m.h
            };
            let mut sizes: Vec<u32> = lines
                .iter()
                .filter(inside)
                .filter(|l| m.text.contains(l.text.trim()))
                .map(size)
                .collect();
            if sizes.is_empty() {
                sizes = lines.iter().filter(inside).map(size).collect();
            }
            sizes.sort_unstable();
            sizes.get(sizes.len() / 2).copied().unwrap_or_else(|| size(m)) as f32
        })
        .collect()
}

struct MtJob {
    generation: u64,
    text_hash: u64,
    frame_hash: Option<u64>,
    map: RenderMap,
    boxes: Vec<ocr::OcrBox>,
    /// For the status' last-frame latency (OCR + MT).
    ocr_ms: u64,
    /// Downscaled crop for the dub's screen gate (see `ScreenLine::shot`).
    shot: Option<Arc<image::RgbaImage>>,
}

/// A spoken line to translate (see `submit_subtitle`).
struct SubJob {
    seq: u64,
    text: String,
    /// Already pre-empted by screen text once.
    retried: bool,
}

enum Job {
    Screen(MtJob),
    Subtitle(SubJob),
}

#[derive(Clone)]
enum JobKind {
    Screen { generation: u64, text_hash: u64, map: RenderMap },
    Subtitle { seq: u64 },
}

struct Inflight {
    kind: JobKind,
    /// Set when newer text or a new generation made this job stale.
    superseded: Arc<AtomicBool>,
}

struct MtState {
    /// Latest-wins slot for screen text.
    pending: Option<MtJob>,
    /// Latest-wins slot for subtitles; runs only when `pending` is empty.
    subtitle: Option<SubJob>,
    inflight: Option<Inflight>,
}

static MT: Mutex<MtState> = Mutex::new(MtState {
    pending: None,
    subtitle: None,
    inflight: None,
});
static MT_WAKE: Condvar = Condvar::new();

/// OCR + MT time of the last published frame, ms (0 = none yet).
static LAST_LATENCY_MS: AtomicU64 = AtomicU64::new(0);

fn start_mt_thread() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new()
            .name("translate-mt".into())
            .spawn(mt_main)
        {
            eprintln!("translate: spawn MT thread failed: {e}");
        }
    });
}

/// Queue `job`, replacing any queued one. A translation of different text
/// that's still streaming is cancelled so new dialog isn't stuck behind a
/// stale line; an in-flight subtitle yields too and is retried after.
/// `provisional` replaces what's drawn unless this text is already being
/// translated; sent under the MT lock, so no update of a superseded job
/// lands after it and none of this job's before it.
fn submit_mt(job: MtJob, provisional: RenderUpdate, footprint: Option<Footprint>) {
    let generation = job.generation;
    let cancel = {
        let mut mt = lock(&MT);
        let same_text_inflight = mt.inflight.as_ref().is_some_and(|f| {
            matches!(f.kind, JobKind::Screen { generation, text_hash, .. }
                if generation == job.generation && text_hash == job.text_hash)
                && !f.superseded.load(Ordering::Acquire)
        });
        if same_text_inflight {
            // Already translating exactly this; anything queued is older.
            mt.pending = None;
            return;
        }
        mt.pending = Some(job);
        MT_WAKE.notify_one();
        let cancel = match &mt.inflight {
            Some(f) if matches!(f.kind, JobKind::Subtitle { .. }) => {
                !f.superseded.load(Ordering::Acquire)
            }
            Some(f) => !f.superseded.swap(true, Ordering::AcqRel),
            None => false,
        };
        let id = provisional.job;
        send_update(provisional);
        *lock(&SHOWN) = footprint.map(|footprint| Shown {
            generation,
            job: id,
            failing: vec![None; footprint.boxes.len()],
            footprint,
        });
        cancel
    };
    if cancel {
        translate::cancel_inflight();
    }
}

/// Subtitles accepted (Active and not paused); set by the UI thread.
static SUBTITLES_ON: AtomicBool = AtomicBool::new(false);
static SUBTITLE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Audio callback: one finished Japanese utterance. Queued behind screen
/// text; a newer line replaces one still waiting. Never logged.
fn submit_subtitle(jp: String) {
    if !SUBTITLES_ON.load(Ordering::Acquire) || !ocr::has_japanese(&jp) {
        return;
    }
    let mut mt = lock(&MT);
    let seq = SUBTITLE_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
    mt.subtitle = Some(SubJob { seq, text: jp, retried: false });
    MT_WAKE.notify_one();
}

/// Subtitles turned off: drop the queued one, stop the running one.
fn drop_subtitle_jobs() {
    let cancel = {
        let mut mt = lock(&MT);
        mt.subtitle = None;
        mt.inflight.as_ref().is_some_and(|f| {
            matches!(f.kind, JobKind::Subtitle { .. }) && !f.superseded.swap(true, Ordering::AcqRel)
        })
    };
    if cancel {
        translate::cancel_inflight();
    }
}

/// Screen text first: a subtitle never delays what's on screen.
fn next_mt_job() -> (Job, Arc<AtomicBool>) {
    let mut mt = lock(&MT);
    loop {
        let (job, kind) = if let Some(job) = mt.pending.take() {
            let kind = JobKind::Screen {
                generation: job.generation,
                text_hash: job.text_hash,
                map: job.map.clone(),
            };
            (Job::Screen(job), kind)
        } else if let Some(job) = mt.subtitle.take() {
            let kind = JobKind::Subtitle { seq: job.seq };
            (Job::Subtitle(job), kind)
        } else {
            mt = MT_WAKE.wait(mt).unwrap_or_else(PoisonError::into_inner);
            continue;
        };
        let superseded = Arc::new(AtomicBool::new(false));
        mt.inflight = Some(Inflight {
            kind,
            superseded: Arc::clone(&superseded),
        });
        return (job, superseded);
    }
}

fn mt_main() {
    loop {
        match next_mt_job() {
            (Job::Screen(job), superseded) => run_screen_job(job, &superseded),
            (Job::Subtitle(job), superseded) => run_subtitle_job(job, &superseded),
        }
    }
}

fn run_screen_job(job: MtJob, superseded: &AtomicBool) {
    let t0 = Instant::now();
    let result = (gen_is_current(job.generation) && !superseded.load(Ordering::Acquire)).then(|| {
        catch_unwind(AssertUnwindSafe(|| {
            if !cfg().translation.enabled {
                // OCR only: each box keeps the text that was read.
                return Ok((job.boxes.iter().map(untranslated).collect(), None));
            }
            translate_job(&job, superseded).map(|(out, mt)| (out, Some(mt)))
        }))
    });
    lock(&MT).inflight = None;
    match result {
        None => {}
        // No payload: panic messages can embed OCR text.
        Some(Err(_)) => eprintln!("translate: translation panicked"),
        // Pre-empted by newer text or a stopped pipeline: not an error.
        Some(Ok(Err(e))) if translate::is_cancelled(&e) => {}
        Some(Ok(Err(e))) => eprintln!("translate: translation failed: {e:#}"),
        Some(Ok(Ok((out, mt)))) => publish(&job, out, superseded, t0.elapsed(), mt.as_deref()),
    }
}

/// Translate one spoken line. Pre-empted by screen text, it's queued
/// again once (behind that text) unless a newer line came in meanwhile.
fn run_subtitle_job(job: SubJob, superseded: &AtomicBool) {
    let result = (SUBTITLES_ON.load(Ordering::Acquire) && !superseded.load(Ordering::Acquire))
        .then(|| {
            catch_unwind(AssertUnwindSafe(|| {
                // Wide and short: reads as a dialogue line, never a name plate.
                let line = ocr::OcrBox {
                    x: 0,
                    y: 0,
                    w: 1600,
                    h: 40,
                    text: job.text.clone(),
                    confidence: 1.0,
                };
                if !cfg().translation.enabled {
                    return Ok(vec![untranslated(&line)]); // OCR only: the transcript itself
                }
                cached_mt(&cfg())?.translate(std::slice::from_ref(&line))
            }))
        });
    let mut mt = lock(&MT);
    mt.inflight = None;
    match result {
        None => {}
        // No payload: panic messages can embed the transcript.
        Some(Err(_)) => eprintln!("translate: subtitle translation panicked"),
        Some(Ok(Err(e))) if translate::is_cancelled(&e) => {
            if !job.retried && !superseded.load(Ordering::Acquire) && mt.subtitle.is_none() {
                mt.subtitle = Some(SubJob { retried: true, ..job });
            }
        }
        Some(Ok(Err(e))) => eprintln!("translate: subtitle translation failed: {e:#}"),
        Some(Ok(Ok(out))) => {
            drop(mt);
            if let Some(b) = out.into_iter().next().filter(|b| !b.translated.trim().is_empty()) {
                send_event(PipelineEvent::Subtitle(SubtitleUpdate {
                    seq: job.seq,
                    text: b.translated,
                    source: job.text,
                    done: true,
                }));
            }
        }
    }
}

/// The translations, and the backend that made them (for the speaker of
/// the dub line; dropped right after publishing).
fn translate_job(
    job: &MtJob,
    superseded: &AtomicBool,
) -> anyhow::Result<(Vec<translate::TranslatedBox>, Arc<dyn translate::Translator>)> {
    let mut retried = false;
    loop {
        // Re-fetched per attempt (and dropped in between) so a model switch
        // that cancelled us can free the old model and we run on the new one.
        let mt = cached_mt(&cfg())?;
        if superseded.load(Ordering::Acquire) || !gen_is_current(job.generation) {
            // Went stale during a model load; `publish` drops it.
            return Ok((Vec::new(), mt));
        }
        match mt.translate(&job.boxes) {
            // Cancelled, but nothing wanted *this* job gone (a cancel racing
            // our start, or a model switch): run it once more.
            Err(e)
                if !retried
                    && translate::is_cancelled(&e)
                    && !superseded.load(Ordering::Acquire)
                    && gen_is_current(job.generation) =>
            {
                retried = true;
            }
            r => return r.map(|out| (out, mt)),
        }
    }
}

/// Commit the job's hashes and send the final render — only if the job is
/// still current. PIPE is held across the send so a generation bump can't
/// land between commit and send.
fn publish(
    job: &MtJob,
    out: Vec<translate::TranslatedBox>,
    superseded: &AtomicBool,
    mt_time: Duration,
    mt: Option<&dyn translate::Translator>,
) {
    // Before taking PIPE: the speaker lookup takes the translator's locks.
    // Nothing translated (OCR only): nothing to dub.
    let line = mt
        .filter(|_| !superseded.load(Ordering::Acquire) && gen_is_current(job.generation))
        .map(|mt| ja_dub_line(job, &out, mt));
    let boxes = job.map.apply(out);
    let mut p = lock(&PIPE);
    if p.generation != job.generation || superseded.load(Ordering::Acquire) {
        return;
    }
    p.text_hash = Some(job.text_hash);
    if job.frame_hash.is_some() {
        p.frame_hash = job.frame_hash;
    }
    LAST_LATENCY_MS.store(job.ocr_ms + mt_time.as_millis() as u64, Ordering::Relaxed);
    if let Some(line) = line {
        offer_dub_line(line);
    }
    send_update(RenderUpdate {
        generation: job.generation,
        job: job.map.job,
        text_hash: job.text_hash,
        boxes,
        done: true,
    });
}

// ---------------------------------------------------------------------------
// Backend caches
// ---------------------------------------------------------------------------

/// Cached OCR + MT backends, rebuilt only when relevant config changes.
#[derive(Clone, PartialEq, Eq)]
struct OcrSig {
    language: String,
    det_path: String,
    rec_path: String,
    rec_vertical_path: String,
    en_det_path: String,
    en_rec_path: String,
    en_dict_path: String,
}

/// MT is keyed on the model only; max_tokens is applied live.
#[derive(Clone, PartialEq, Eq)]
struct MtSig {
    model_path: String,
}

/// A lazily built backend. The mutex is held through the build, so two
/// callers (preload, worker, MT thread) never load at once. Failures
/// aren't kept: the same config is retried after BUILD_RETRY, and right
/// away after `reload`.
struct BackendSlot<S, B: ?Sized> {
    ready: Option<(S, Arc<B>)>,
    failed: Option<(S, Instant)>,
}

const BUILD_RETRY: Duration = Duration::from_secs(10);
/// Longest wait for in-flight users to release a replaced backend.
const RELEASE_WAIT: Duration = Duration::from_secs(2);
/// The LLM's: covers `Translator::complete`'s 8 s timeout (dub casting).
const MT_RELEASE_WAIT: Duration = Duration::from_secs(9);

/// MeikiOCR (Japanese) and the English backend have a slot each: "auto"
/// language detection runs both on a game's first frames.
static OCR_SLOT: Mutex<BackendSlot<OcrSig, dyn ocr::Ocr>> = Mutex::new(BackendSlot {
    ready: None,
    failed: None,
});
static OCR_EN_SLOT: Mutex<BackendSlot<OcrSig, dyn ocr::Ocr>> = Mutex::new(BackendSlot {
    ready: None,
    failed: None,
});

fn ocr_slot(language: &str) -> &'static Mutex<BackendSlot<OcrSig, dyn ocr::Ocr>> {
    if language == "en" { &OCR_EN_SLOT } else { &OCR_SLOT }
}
static MT_SLOT: Mutex<BackendSlot<MtSig, dyn translate::Translator>> = Mutex::new(BackendSlot {
    ready: None,
    failed: None,
});

/// `cancel` stops in-flight users of the old backend when it's replaced;
/// they get `release_wait` to let go (off the UI thread: never called there).
fn get_or_build<S: PartialEq, B: ?Sized>(
    slot: &Mutex<BackendSlot<S, B>>,
    sig: S,
    what: &str,
    release_wait: Duration,
    cancel: impl FnOnce(),
    build: impl FnOnce() -> anyhow::Result<Box<B>>,
) -> anyhow::Result<Arc<B>> {
    let mut s = lock(slot);
    if let Some((have, backend)) = &s.ready {
        if *have == sig {
            return Ok(Arc::clone(backend));
        }
    }
    if let Some((failed, at)) = &s.failed {
        if *failed == sig && at.elapsed() < BUILD_RETRY {
            anyhow::bail!("{what} backend unavailable (load failed {}s ago)", at.elapsed().as_secs());
        }
    }
    // Free the old backend before loading the new one: two LLMs don't fit
    // in VRAM. Users hold a clone only for one OCR run / translation, so
    // cancel that and wait (bounded; off the UI thread) to be the last owner.
    if let Some((_, old)) = s.ready.take() {
        if Arc::strong_count(&old) > 1 {
            cancel();
            let deadline = Instant::now() + release_wait;
            while Arc::strong_count(&old) > 1 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        drop(old);
    }
    let t0 = Instant::now();
    match build() {
        Ok(backend) => {
            eprintln!("translate: {what} backend loaded in {:.1}s", t0.elapsed().as_secs_f32());
            let backend: Arc<B> = Arc::from(backend);
            s.ready = Some((sig, Arc::clone(&backend)));
            s.failed = None;
            Ok(backend)
        }
        Err(e) => {
            s.failed = Some((sig, Instant::now()));
            Err(e.context(format!("{what} backend load failed")))
        }
    }
}

/// `c.language` must be concrete ("ja" / "en"; see `ocr_config`).
fn cached_ocr(c: &config::Ocr) -> anyhow::Result<Arc<dyn ocr::Ocr>> {
    let c = &ocr_config(c, if c.language == "en" { "en" } else { "ja" });
    let sig = OcrSig {
        language: c.language.clone(),
        det_path: c.det_model_path.clone(),
        rec_path: c.rec_model_path.clone(),
        rec_vertical_path: c.rec_vertical_model_path.clone(),
        en_det_path: c.en_det_model_path.clone(),
        en_rec_path: c.en_rec_model_path.clone(),
        en_dict_path: c.en_dict_path.clone(),
    };
    get_or_build(ocr_slot(&c.language), sig, "ocr", RELEASE_WAIT, || {}, || ocr::build(c))
}

fn cached_mt(c: &config::Config) -> anyhow::Result<Arc<dyn translate::Translator>> {
    let t = &c.translation;
    let sig = MtSig {
        model_path: t.model_path.clone(),
    };
    // A trait inference (complete(), not cancellable) may hold the old
    // model for up to its 8 s timeout: wait that out before loading.
    let mt = get_or_build(&MT_SLOT, sig, "mt", MT_RELEASE_WAIT, translate::cancel_inflight, || {
        make_room_for_llm(&t.model_path);
        translate::build(t)
    })?;
    // Live-tunable: a max_tokens change must not reload the model.
    mt.set_max_tokens(t.max_tokens);
    apply_glossary(&mt, &c.glossary);
    Ok(mt)
}

/// The backend + glossary hash last given to `set_glossary`. Weak keeps
/// the allocation, so a rebuilt backend can't reuse the address.
static GLOSSARY_SET: Mutex<Option<(Weak<dyn translate::Translator>, u64)>> = Mutex::new(None);

/// Hand the glossary to a freshly built backend, and again whenever it
/// changed (reload, profile switch). set_glossary rewrites the session,
/// so it isn't called per job.
fn apply_glossary(mt: &Arc<dyn translate::Translator>, glossary: &BTreeMap<String, String>) {
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    for (jp, en) in glossary {
        h.update(jp.as_bytes());
        h.update(b"\0");
        h.update(en.as_bytes());
        h.update(b"\n");
    }
    let hash = h.digest();
    let mut last = lock(&GLOSSARY_SET);
    let same = last
        .as_ref()
        .is_some_and(|(w, have)| *have == hash && std::ptr::addr_eq(w.as_ptr(), Arc::as_ptr(mt)));
    if !same {
        mt.set_glossary(glossary);
        *last = Some((Arc::downgrade(mt), hash));
    }
}

/// Unload the LLM (English game without dub casting). Users still holding
/// it (a finishing trait inference) free it when done.
fn release_mt() {
    let old = lock(&MT_SLOT).ready.take();
    if old.is_some() {
        drop(old);
        eprintln!("translate: mt backend released (English source, no casting)");
    }
}

/// OCR device for the status: "cuda" / "cpu" (as the backend actually
/// loaded, incl. its CPU fallback), "loading", or None (not loaded).
fn ocr_device() -> Option<&'static str> {
    match ocr_slot(effective_language(&cfg())).try_lock() {
        // Held through a build: never wait on it from the UI thread.
        Err(std::sync::TryLockError::WouldBlock) => Some("loading"),
        Err(std::sync::TryLockError::Poisoned(p)) => {
            p.into_inner().ready.as_ref().map(|(_, b)| b.device())
        }
        Ok(slot) => slot.ready.as_ref().map(|(_, b)| b.device()),
    }
}

/// Build OCR + MT for the live config on a background thread, so the
/// first capture doesn't pay the model load (English games: MT only for
/// dub casting). Backends whose config didn't
/// change are kept. `retry_failed` (after a reload) forgets recent load
/// failures. Slot locks are taken on this thread, never the UI thread.
fn preload_backends(retry_failed: bool) {
    let c = cfg();
    let spawned = std::thread::Builder::new()
        .name("translate-preload".into())
        .spawn(move || {
            if retry_failed {
                lock(&OCR_SLOT).failed = None;
                lock(&OCR_EN_SLOT).failed = None;
                lock(&MT_SLOT).failed = None;
                lock(&DECIDE).failed = None;
            }
            let language = effective_language(&c);
            if let Err(e) = cached_ocr(&ocr_config(&c.ocr, language)) {
                eprintln!("translate: preload: {e:#}");
            }
            // A fixed language never needs the other OCR backend.
            if c.ocr.language != "auto" {
                let other = if language == "en" { "ja" } else { "en" };
                if lock(ocr_slot(other)).ready.take().is_some() {
                    eprintln!("translate: {other} OCR backend released");
                }
            }
            // English games need the LLM only to cast voices (dub on +
            // auto_cast), and with translation off nothing does;
            // otherwise its VRAM is freed.
            let llm_unused = if is_en(&c) {
                !(c.dub.auto_cast && dub::mode() != DubMode::Off)
            } else {
                !c.translation.enabled
            };
            if llm_unused {
                release_mt();
            } else if let Err(e) = cached_mt(&c) {
                eprintln!("translate: preload: {e:#}");
            }
        });
    if let Err(e) = spawned {
        eprintln!("translate: spawn preload failed: {e}");
    }
}

// ---------------------------------------------------------------------------
// Auto region
// ---------------------------------------------------------------------------

/// Bumped per `auto` and by anything that supersedes one (set-region, a
/// mode change); a detection whose number is stale stops and is ignored.
static AUTO_SEQ: AtomicU64 = AtomicU64::new(0);
/// How long `auto` watches the window for changing text.
const AUTO_BUDGET: Duration = Duration::from_secs(6);

/// The focused window's dialogue box (global logical rect), the whole
/// window if none was found, or None if detection failed or was
/// superseded. Blocking: helper threads only.
fn detect_region(seq: u64) -> Option<Rect> {
    let live = || AUTO_SEQ.load(Ordering::Acquire) == seq;
    let run = || -> anyhow::Result<Option<Rect>> {
        let win = platform::get().focused_window()?;
        let c = cfg();
        let ocr = cached_ocr(&ocr_config(&c.ocr, effective_language(&c)))?;
        let t0 = Instant::now();
        let found = autoregion::detect_dialogue_region(&win, ocr.as_ref(), AUTO_BUDGET, &live)?;
        if !live() {
            return Ok(None);
        }
        let ms = t0.elapsed().as_millis();
        let region = match found {
            Some(r) => {
                let (x, y, w, h) = r;
                eprintln!("translate: auto: dialogue region {w}x{h} at ({x},{y}) in {ms} ms");
                r
            }
            None => {
                eprintln!(
                    "translate: auto: no dialogue region found in {ms} ms; using the whole window"
                );
                (win.x, win.y, win.w.max(1) as u32, win.h.max(1) as u32)
            }
        };
        Ok(Some(region))
    };
    match run() {
        Ok(region) => region,
        Err(e) => {
            eprintln!("translate: auto failed: {e:#}");
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Clipboard
// ---------------------------------------------------------------------------

/// Copy `body`, marked sensitive (clipboard managers are asked not to
/// keep it). Errors never include the text. Blocking: helper threads only.
fn copy_sensitive(body: &str) -> Result<(), String> {
    platform::get().copy_sensitive(body).map_err(|e| format!("{e:#}"))
}

// ---------------------------------------------------------------------------
// Subtitles (audio)
// ---------------------------------------------------------------------------

/// The [audio] fields that need a restart when changed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct AudioSig {
    asr_model_path: String,
    vad_model_path: String,
    source: String,
}

impl AudioSig {
    fn of(a: &config::Audio) -> Self {
        Self {
            asr_model_path: a.asr_model_path.clone(),
            vad_model_path: a.vad_model_path.clone(),
            source: a.source.clone(),
        }
    }
}

/// Wanted subtitle config (None = off). Control threads move AUDIO toward
/// it, so starting (model load) and stopping never block the UI.
static AUDIO_WANT: Mutex<Option<config::Audio>> = Mutex::new(None);
/// The running pipeline; its lock also serializes control threads.
static AUDIO: Mutex<Option<(AudioSig, audio::AudioHandle)>> = Mutex::new(None);
static AUDIO_RUNNING: AtomicBool = AtomicBool::new(false);

fn set_audio(want: Option<config::Audio>) {
    *lock(&AUDIO_WANT) = want;
    if let Err(e) = std::thread::Builder::new()
        .name("translate-audio-ctl".into())
        .spawn(reconcile_audio)
    {
        eprintln!("translate: spawn audio control failed: {e}");
    }
}

fn reconcile_audio() {
    let mut running = lock(&AUDIO);
    // Read under the AUDIO lock: the last control thread sees the last want.
    let want = lock(&AUDIO_WANT).clone();
    let sig = want.as_ref().map(AudioSig::of);
    if running.as_ref().map(|(s, _)| s) == sig.as_ref() {
        return;
    }
    if let Some((_, handle)) = running.take() {
        handle.stop();
        AUDIO_RUNNING.store(false, Ordering::Release);
        eprintln!("translate: subtitles off");
    }
    let (Some(want), Some(sig)) = (want, sig) else {
        return;
    };
    let t0 = Instant::now();
    match audio::start(&want, Box::new(submit_subtitle)) {
        Ok(handle) => {
            *running = Some((sig, handle));
            AUDIO_RUNNING.store(true, Ordering::Release);
            eprintln!("translate: subtitles on (started in {} ms)", t0.elapsed().as_millis());
        }
        Err(e) => eprintln!("translate: subtitles unavailable: {e:#}"),
    }
}

/// Before `quit`: stop the audio pipeline, waiting briefly (a start in
/// progress finishes first).
fn stop_audio_for_exit() {
    *lock(&AUDIO_WANT) = None;
    let (tx, rx) = std::sync::mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("translate-audio-ctl".into())
        .spawn(move || {
            reconcile_audio();
            let _ = tx.send(());
        });
    if spawned.is_ok() {
        let _ = rx.recv_timeout(Duration::from_secs(2));
    }
}

// ---------------------------------------------------------------------------
// Dubbing
// ---------------------------------------------------------------------------

/// `read` / `dub-preview` while dubbing is off.
const DUB_OFF: &str = "dub is off — run `translate dub manual` or `translate dub auto` first";
/// How long a line waits for the cast observer (who's speaking; a new
/// character's voice) before it's spoken in the narrator's voice instead.
const OBSERVE_WAIT: Duration = Duration::from_millis(1500);
/// Line counts (`lines_seen`) and gender updates are saved at most this
/// often; new characters, aliases and voice picks right away.
const CAST_SAVE_EVERY: Duration = Duration::from_secs(30);
/// Lines waiting for the cast observer (older ones dropped beyond).
const OBSERVE_QUEUE_CAP: usize = 16;
/// Observed lines remembered for the dub thread (text hash → speaker).
const OBSERVED_KEEP: usize = 32;
/// The cast observer's looks at the screen wait this long for a load.
const CAST_DECIDE_WAIT: Duration = Duration::from_millis(300);
/// Ask the decision model whether a renamed / hidden speaker looks like a
/// known character. Off: faces on screen are too often someone else's
/// (a lingering portrait, a protagonist without one) to tell.
const LOOK_SAME: bool = false;
/// Lines waiting for the dub thread (when they're queued, not interrupting).
const DUB_QUEUE_CAP: usize = 8;
/// Dialogue punctuation: a box with any of it reads as a spoken line.
const DIALOGUE_MARKS: &[char] = &[
    '「', '」', '『', '』', '（', '）', '。', '、', '！', '？', '!', '?', '…', '‥', '～', '〜', '♪',
];
/// A box with at least this many characters is a line, not a label.
const DIALOGUE_MIN_CHARS: usize = 6;
/// A name plate is at most this long (characters, source).
const PLATE_MAX_CHARS: usize = 10;

/// What a final screen render offers the dub: the dialogue to speak and
/// who says it. Memory only; never logged.
#[derive(Clone)]
struct ScreenLine {
    generation: u64,
    /// The screen text it was made from (`text_hash` of the OCR stage).
    text_hash: u64,
    /// Cast key of the captured window (None: no per-window capture).
    game: Option<String>,
    /// Romanized speaker; None = narration / unknown.
    speaker: Option<String>,
    /// The name plate as shown (source text; a hidden speaker's "？？？"
    /// too): who's speaking, for the cast. None: no plate.
    plate: Option<String>,
    /// Dialogue to speak (English): no name plate, no UI. May be empty.
    text: String,
    /// The same dialogue in the source language (the emotion question).
    source: String,
    /// The OCR'd crop, downscaled for the decision model (screen gate);
    /// only kept while it may be asked. Memory only.
    shot: Option<Arc<image::RgbaImage>>,
    /// Everything shown, for a manual `read` of a screen without dialogue.
    all: String,
}

enum DubJob {
    /// Auto mode: a new line on screen.
    Speak { line: ScreenLine },
    /// `read`: answered once the speech request went through.
    Read { line: ScreenLine, reply: ipc::Reply },
}

struct DubState {
    /// Bumped by `dub_stop`: queued and in-progress jobs of an older epoch
    /// are dropped (hide, pause, region change, dub off, quit).
    epoch: u64,
    queue: VecDeque<(u64, DubJob)>,
    /// The latest final screen line (whatever the dub mode).
    last: Option<ScreenLine>,
    /// Hash of the last auto-spoken (speaker, text): a re-render of the
    /// same line (window moved, resume) isn't spoken twice.
    spoken: Option<u64>,
}

static DUB: Mutex<DubState> = Mutex::new(DubState {
    epoch: 0,
    queue: VecDeque::new(),
    last: None,
    spoken: None,
});
static DUB_WAKE: Condvar = Condvar::new();

/// The cast observer's work (identity.rs): every final line while dub is
/// on, in order, whatever the dub mode — who's speaking, gender evidence,
/// new characters and their voices. Memory only.
struct ObserveState {
    queue: VecDeque<ScreenLine>,
    /// Observed lines: text hash → cast key whose voice reads it (None:
    /// the narrator's), oldest first.
    done: VecDeque<(u64, Option<String>)>,
    /// The line being observed now.
    current: Option<u64>,
}

static OBSERVE: Mutex<ObserveState> = Mutex::new(ObserveState {
    queue: VecDeque::new(),
    done: VecDeque::new(),
    current: None,
});
static OBSERVE_WAKE: Condvar = Condvar::new();
/// Signalled (with OBSERVE) when a line was observed, or on a stop.
static OBSERVED: Condvar = Condvar::new();
/// Bumped by `dub_forget`: the observer drops its session memory.
static OBSERVE_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Bumped whenever CASTS is re-read from disk: an observation made on the
/// older copy isn't written back over the settings window's edits.
static CASTS_GEN: AtomicU64 = AtomicU64::new(0);

/// Cast files by game key, loaded on first use while dub is on. Disk
/// reads/writes happen under this lock, never under DUB.
static CASTS: Mutex<BTreeMap<String, CastSlot>> = Mutex::new(BTreeMap::new());

struct CastSlot {
    file: cast::CastFile,
    /// Last write by us; `lines_seen` bumps since then are unsaved.
    saved_at: Option<Instant>,
    dirty: bool,
}

/// The game's slot in CASTS (loaded from disk on first use).
fn cast_slot<'a>(casts: &'a mut BTreeMap<String, CastSlot>, game: &str) -> &'a mut CastSlot {
    if CASTS_STALE.swap(false, Ordering::AcqRel) {
        casts.clear();
        CASTS_GEN.fetch_add(1, Ordering::AcqRel);
    }
    casts
        .entry(game.to_string())
        .or_insert_with(|| CastSlot { file: cast::load(game), saved_at: None, dirty: false })
}

/// Save the game's cast (dub on only). The error may name the cast file
/// (derived from the window class): log its kind only.
fn save_cast(game: &str, slot: &mut CastSlot) -> bool {
    if dub::mode() == DubMode::Off {
        return false;
    }
    slot.saved_at = Some(Instant::now());
    match cast::save(game, &slot.file) {
        Ok(()) => {
            slot.dirty = false;
            true
        }
        Err(e) => {
            eprintln!(
                "translate: dub: saving the cast failed ({})",
                e.chain()
                    .find_map(|c| c.downcast_ref::<std::io::Error>())
                    .map_or_else(|| "see the settings window".to_string(), |io| io.kind().to_string())
            );
            false
        }
    }
}

/// Set on reload (the settings window may have edited a cast) and dub
/// off: the next use re-reads from disk.
static CASTS_STALE: AtomicBool = AtomicBool::new(false);

/// Run `f` on a named helper thread (IPC answers that may block).
fn on_helper(name: &str, f: impl FnOnce() + Send + 'static) {
    if let Err(e) = std::thread::Builder::new().name(name.into()).spawn(f) {
        eprintln!("translate: spawn {name} failed: {e}");
    }
}

fn start_dub_thread() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("translate-dub".into()).spawn(dub_main) {
            eprintln!("translate: spawn dub thread failed: {e}");
        }
        if let Err(e) = std::thread::Builder::new().name("translate-dub-cast".into()).spawn(observe_main) {
            eprintln!("translate: spawn dub cast thread failed: {e}");
        }
    });
}

/// Offer a final screen line: kept for `read`; in Auto mode, queued to be
/// spoken unless it's the line spoken last. New text cuts off what's
/// playing (dub.interrupt), in Manual mode too. Called with PIPE held, so
/// it only touches DUB (and dub.rs's stop).
fn offer_dub_line(line: ScreenLine) {
    let mode = dub::mode();
    let interrupt = cfg().dub.interrupt;
    let new_text = {
        let d = lock(&DUB);
        d.last.as_ref().map(|l| l.text_hash) != Some(line.text_hash)
    };
    if interrupt && new_text && mode != DubMode::Off && dub::is_speaking() {
        // The line playing is stale now; don't wait for the next one's TTS.
        dub::stop_speaking();
    }
    if mode != DubMode::Off && line.game.is_some() {
        // Who's speaking is worked out for every line (in order), spoken
        // or not: the cast's evidence builds up from all of them.
        queue_observe(line.clone());
    }
    let mut d = lock(&DUB);
    d.last = Some(line.clone());
    if mode != DubMode::Auto || line.text.trim().is_empty() {
        return;
    }
    if lock(&DUB_GAME).as_deref().is_some_and(|g| line.game.as_deref() != Some(g)) {
        // Not the app dubbing was switched on for (see remember_captured).
        return;
    }
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    h.update(line.speaker.as_deref().unwrap_or("").as_bytes());
    h.update(b"\0");
    h.update(line.text.as_bytes());
    let hash = h.digest();
    if d.spoken == Some(hash) {
        return;
    }
    d.spoken = Some(hash);
    if interrupt {
        // Only the newest line matters; dub.rs cuts off the one playing.
        d.queue.retain(|(_, j)| !matches!(j, DubJob::Speak { .. }));
    }
    while d.queue.len() >= DUB_QUEUE_CAP {
        if let Some((_, DubJob::Read { reply, .. })) = d.queue.pop_front() {
            reply.err("superseded");
        }
    }
    let epoch = d.epoch;
    d.queue.push_back((epoch, DubJob::Speak { line }));
    DUB_WAKE.notify_one();
}

/// Queue a `read` ahead of any waiting lines (an older read is answered).
fn queue_dub(job: DubJob) {
    let older: Vec<ipc::Reply> = {
        let mut d = lock(&DUB);
        let epoch = d.epoch;
        let mut older = Vec::new();
        let queued: Vec<(u64, DubJob)> = d.queue.drain(..).collect();
        for (e, j) in queued {
            match j {
                DubJob::Read { reply, .. } => older.push(reply),
                speak => d.queue.push_back((e, speak)),
            }
        }
        d.queue.push_front((epoch, job));
        DUB_WAKE.notify_one();
        older
    };
    for reply in older {
        reply.err("superseded by a newer read");
    }
}

/// Stop speaking now and drop everything queued (pending reads are
/// answered). UI thread: dub.rs's stop only signals its player.
fn dub_stop() {
    let reads: Vec<ipc::Reply> = {
        let mut d = lock(&DUB);
        d.epoch = d.epoch.wrapping_add(1);
        let drained: Vec<(u64, DubJob)> = d.queue.drain(..).collect();
        drained
            .into_iter()
            .filter_map(|(_, j)| match j {
                DubJob::Read { reply, .. } => Some(reply),
                DubJob::Speak { .. } => None,
            })
            .collect()
    };
    // A dub thread waiting for the cast observer gives up on the line now.
    OBSERVED.notify_all();
    for reply in reads {
        reply.err("stopped");
    }
    dub::stop_speaking();
}

/// Drop the dub's session memory: the cast observer's (who said what,
/// gender evidence, reference frames), the spoken line, and the in-memory
/// casts (re-read from disk on next use). The shown line stays: it's
/// what's on screen.
fn dub_forget() {
    lock(&DUB).spoken = None;
    {
        let mut o = lock(&OBSERVE);
        o.queue.clear();
        o.done.clear();
        OBSERVE_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    OBSERVED.notify_all();
    CASTS_STALE.store(true, Ordering::Release);
}

fn dub_main() {
    loop {
        let (epoch, job) = {
            let mut d = lock(&DUB);
            loop {
                if let Some(next) = d.queue.pop_front() {
                    break next;
                }
                d = DUB_WAKE.wait(d).unwrap_or_else(PoisonError::into_inner);
            }
        };
        if catch_unwind(AssertUnwindSafe(|| run_dub_job(epoch, job))).is_err() {
            // No payload: panic messages can embed game text.
            eprintln!("translate: dub job panicked");
        }
    }
}

fn dub_current(epoch: u64) -> bool {
    lock(&DUB).epoch == epoch
}

fn run_dub_job(epoch: u64, job: DubJob) {
    match job {
        DubJob::Speak { line } => {
            let interrupt = cfg().dub.interrupt;
            // Stale once stopped, superseded by a newer line (interrupt), or
            // its region / mode is gone.
            let live = |line: &ScreenLine| {
                dub::mode() == DubMode::Auto
                    && gen_is_current(line.generation)
                    && {
                        let d = lock(&DUB);
                        d.epoch == epoch
                            && !(interrupt
                                && d.queue.iter().any(|(_, j)| matches!(j, DubJob::Speak { .. })))
                    }
            };
            if !live(&line) {
                return;
            }
            // Waits for the decision model (load, GPU) share one budget.
            let deadline = Instant::now() + DECIDE_WAIT;
            if !is_dialogue_screen(&line, deadline) {
                eprintln!("translate: dub: skipped a non-dialogue screen");
                return;
            }
            let voice_id = resolve_voice(&line, epoch);
            if !live(&line) {
                return;
            }
            let emotion = line_emotion(&line, deadline);
            let chars = line.text.chars().count();
            let result = dub::say(dub::Line { text: line.text.clone(), voice_id, emotion }, interrupt);
            // Stopped while the request went out: don't let it play on.
            if !dub_current(epoch) {
                dub::stop_speaking();
            }
            match result {
                Ok(()) => eprintln!("translate: dub: line of {chars} chars"),
                Err(e) => eprintln!("translate: dub failed: {e:#}"),
            }
        }
        DubJob::Read { line, reply } => {
            let check = || {
                if dub::mode() == DubMode::Off {
                    Some(DUB_OFF)
                } else if !dub_current(epoch) {
                    Some("stopped")
                } else {
                    None
                }
            };
            if let Some(msg) = check() {
                reply.err(msg);
                return;
            }
            let voice_id = resolve_voice(&line, epoch);
            if let Some(msg) = check() {
                reply.err(msg);
                return;
            }
            // A manual read always reads (no screen gate).
            let emotion = line_emotion(&line, Instant::now() + DECIDE_WAIT);
            let chars = line.text.chars().count();
            let result = dub::say(dub::Line { text: line.text.clone(), voice_id, emotion }, true);
            if !dub_current(epoch) {
                dub::stop_speaking();
            }
            match result {
                Ok(()) => {
                    eprintln!("translate: dub: read {chars} chars");
                    reply.ok("");
                }
                Err(e) => {
                    eprintln!("translate: dub read failed: {e:#}");
                    reply.err(&format!("{e:#}"));
                }
            }
        }
    }
}

/// The voice for `line`: its speaker's per the cast observer (waiting up
/// to OBSERVE_WAIT for it), else the narrator's. Dub thread only.
fn resolve_voice(line: &ScreenLine, epoch: u64) -> String {
    let c = cfg();
    let voices = dub::voices();
    let Some(game) = line.game.as_deref() else {
        return cast::voice_for(&cast::CastFile::default(), None, &c.dub, &voices);
    };
    let key = match await_observed(line, epoch) {
        Some(key) => key,
        None => {
            // Not settled in time: a known plate still gets its voice.
            let file = cast_file(game);
            line.plate
                .as_deref()
                .filter(|p| !cast::is_unknown_plate(p))
                .and_then(|p| cast::resolve(&file, p))
        }
    };
    cast::voice_for(&cast_file(game), key.as_deref(), &c.dub, &voices)
}

/// The game's cast, from memory or disk. Only called while dub is on.
fn cast_file(game: &str) -> cast::CastFile {
    let mut casts = lock(&CASTS);
    cast_slot(&mut casts, game).file.clone()
}

/// Queue a line for the cast observer, unless it's already been (or is
/// being) observed.
fn queue_observe(line: ScreenLine) {
    let mut o = lock(&OBSERVE);
    let h = line.text_hash;
    if o.current == Some(h) || o.done.iter().any(|(d, _)| *d == h) || o.queue.iter().any(|l| l.text_hash == h) {
        return;
    }
    while o.queue.len() >= OBSERVE_QUEUE_CAP {
        o.queue.pop_front();
    }
    o.queue.push_back(line);
    OBSERVE_WAKE.notify_one();
}

/// The cast observer's answer for `line` (queued now if it wasn't): the
/// cast key whose voice reads it, or None if that took longer than
/// OBSERVE_WAIT or the dub stopped.
fn await_observed(line: &ScreenLine, epoch: u64) -> Option<Option<String>> {
    queue_observe(line.clone());
    let deadline = Instant::now() + OBSERVE_WAIT;
    let mut o = lock(&OBSERVE);
    loop {
        if let Some((_, key)) = o.done.iter().rev().find(|(h, _)| *h == line.text_hash) {
            return Some(key.clone());
        }
        let now = Instant::now();
        if now >= deadline || !dub_current(epoch) {
            return None;
        }
        o = OBSERVED.wait_timeout(o, deadline - now).unwrap_or_else(PoisonError::into_inner).0;
    }
}

fn observe_main() {
    // Per game: this session's evidence. Memory only; dropped by
    // `dub_forget` (dub off, forget, profile switch).
    let mut engines: HashMap<String, identity::Engine> = HashMap::new();
    let mut epoch = OBSERVE_EPOCH.load(Ordering::Acquire);
    loop {
        let line = {
            let mut o = lock(&OBSERVE);
            loop {
                if let Some(line) = o.queue.pop_front() {
                    o.current = Some(line.text_hash);
                    break line;
                }
                o = OBSERVE_WAKE.wait(o).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let now = OBSERVE_EPOCH.load(Ordering::Acquire);
        if now != epoch {
            engines.clear();
            epoch = now;
        }
        let key = match catch_unwind(AssertUnwindSafe(|| observe_line(&mut engines, &line))) {
            Ok(key) => key,
            Err(_) => {
                // No payload: panic messages can embed game text.
                eprintln!("translate: dub: speaker check panicked");
                engines.clear();
                None
            }
        };
        let mut o = lock(&OBSERVE);
        o.current = None;
        if OBSERVE_EPOCH.load(Ordering::Acquire) == now {
            if o.done.len() >= OBSERVED_KEEP {
                o.done.pop_front();
            }
            o.done.push_back((line.text_hash, key));
        }
        OBSERVED.notify_all();
    }
}

/// Who speaks `line`, per the game's cast and this session's evidence
/// (identity.rs); the cast is updated and saved — only while dub is on,
/// for the app it was switched on for. Returns the cast key whose voice
/// reads the line (None: the narrator's).
fn observe_line(engines: &mut HashMap<String, identity::Engine>, line: &ScreenLine) -> Option<String> {
    if dub::mode() == DubMode::Off {
        return None;
    }
    let game = line.game.as_deref()?;
    if lock(&DUB_GAME).as_deref().is_some_and(|g| g != game) {
        return None;
    }
    let c = cfg();
    let voices = dub::voices();
    let (mut file, generation) = {
        let mut casts = lock(&CASTS);
        let file = cast_slot(&mut casts, game).file.clone();
        (file, CASTS_GEN.load(Ordering::Acquire))
    };
    let engine = engines.entry(game.to_string()).or_insert_with(|| {
        let mut e = identity::Engine::new();
        e.look_same = LOOK_SAME;
        e
    });
    let oracles = LiveOracles {
        win: lock(&CAPTURED).as_ref().filter(|w| w.game == game).map(|w| w.win.clone()),
        max_pixels: c.decide.max_image_pixels,
        frame: OnceLock::new(),
    };
    let seen = identity::Line {
        plate: line.plate.as_deref(),
        display: line.speaker.as_deref(),
        source: &line.source,
        english: &line.text,
    };
    let t0 = Instant::now();
    let out = engine.observe(&mut file, &seen, &oracles, &voices, c.dub.auto_cast);
    let ms = t0.elapsed().as_millis();
    if out.structural || ms >= 100 {
        let recast = match out.recast {
            Some(cast::Recast::First) => ", voice picked",
            Some(cast::Recast::Repick) => ", voice re-picked",
            None => "",
        };
        eprintln!("translate: dub: speaker check in {ms} ms ({}{recast})", out.kind.label());
    }
    if out.changed || out.structural {
        let mut casts = lock(&CASTS);
        let slot = cast_slot(&mut casts, game);
        // Re-read meanwhile (settings edit, dub off): drop this update.
        if CASTS_GEN.load(Ordering::Acquire) == generation && dub::mode() != DubMode::Off {
            slot.file = file;
            slot.dirty = true;
            if (out.structural || slot.saved_at.is_none_or(|at| at.elapsed() >= CAST_SAVE_EVERY))
                && save_cast(game, slot)
                && out.structural
            {
                eprintln!("translate: dub: cast now has {} characters", slot.file.characters.len());
            }
        }
    }
    out.key
}

/// The cast observer's local helpers: the LLM, the decision model and
/// frames of the game window (captured once per line, on demand).
struct LiveOracles {
    win: Option<platform::Window>,
    max_pixels: u32,
    frame: OnceLock<Option<Arc<image::RgbaImage>>>,
}

impl identity::Oracles for LiveOracles {
    fn complete(&self, system: &str, user: &str, max_tokens: usize) -> Option<String> {
        if dub::mode() == DubMode::Off {
            return None;
        }
        // Local model: nothing leaves the machine here.
        match cached_mt(&cfg()).and_then(|mt| mt.complete(system, user, max_tokens)) {
            Ok(reply) => Some(reply),
            Err(e) => {
                eprintln!("translate: dub: cast question failed: {e:#}");
                None
            }
        }
    }

    fn decider(&self) -> Option<Arc<decide::Decider>> {
        get_decider(CAST_DECIDE_WAIT).filter(|d| d.has_vision())
    }

    fn frame(&self) -> Option<Arc<image::RgbaImage>> {
        self.frame
            .get_or_init(|| {
                let shot = capture_window(self.win.as_ref()?).ok()?;
                Some(Arc::new(downscale(&shot, self.max_pixels)))
            })
            .clone()
    }
}

/// The cast key of the window being captured.
fn captured_game() -> Option<String> {
    lock(&CAPTURED).as_ref().map(|c| c.game.clone())
}

/// English game: the dialogue boxes (per cast.rs) are the line; nothing
/// is translated or drawn. PIPE is held by the caller (OCR stage).
fn publish_en(
    p: &mut Pipe,
    text_hash: u64,
    frame_hash: Option<u64>,
    boxes: Vec<ocr::OcrBox>,
    ocr_ms: u64,
    shot: Option<Arc<image::RgbaImage>>,
) {
    let (plate, dialogue) = cast::en_plate(&boxes);
    let plate = plate.filter(|p| !p.trim().is_empty());
    let speaker = plate.clone().filter(|p| !cast::is_unknown_plate(p));
    // Without the "Name:" prefix; only the quoted words of `"Hi," said Al.`
    let text = cast::en_dialogue_text(&boxes, &dialogue, speaker.as_deref()).trim().to_string();
    let all = join_lines(boxes.iter().map(|b| b.text.as_str()));
    p.text_hash = Some(text_hash);
    if frame_hash.is_some() {
        p.frame_hash = frame_hash;
    }
    LAST_LATENCY_MS.store(ocr_ms, Ordering::Relaxed);
    let generation = p.generation;
    offer_dub_line(ScreenLine {
        generation,
        text_hash,
        game: captured_game(),
        speaker,
        plate,
        source: text.clone(),
        text,
        all,
        shot,
    });
    send_update(RenderUpdate {
        generation,
        job: next_job(),
        text_hash,
        boxes: Vec::new(),
        done: true,
    });
}

/// Japanese game: the English of the dialogue boxes, without the name
/// plate and UI labels, in reading order; the speaker (and the plate as
/// shown) from the translator.
fn ja_dub_line(
    job: &MtJob,
    out: &[translate::TranslatedBox],
    mt: &dyn translate::Translator,
) -> ScreenLine {
    let speaker = mt.speaker(&job.boxes, out).filter(|s| !s.trim().is_empty());
    let plate = mt.plate(&job.boxes).filter(|p| !p.trim().is_empty());
    let (text, all, source) = dialogue_parts(out, speaker.as_deref(), plate.as_deref());
    ScreenLine {
        generation: job.generation,
        text_hash: job.text_hash,
        game: captured_game(),
        speaker,
        plate,
        text,
        source,
        all,
        shot: job.shot.clone(),
    }
}

/// A translated screen's dub line: (the English to speak, everything
/// shown, the source of the spoken part) — the dialogue boxes without the
/// name plate (`plate`: its source text, from `Translator::plate`) and UI
/// labels, in reading order. Also used by `translate test-cast`.
pub(crate) fn dialogue_parts(
    out: &[translate::TranslatedBox],
    speaker: Option<&str>,
    plate: Option<&str>,
) -> (String, String, String) {
    let shown: Vec<&translate::TranslatedBox> =
        out.iter().filter(|b| !b.translated.trim().is_empty()).collect();
    let is_plate = |b: &translate::TranslatedBox| {
        plate.is_some_and(|p| b.original.trim().trim_matches(['【', '】', '[', ']']).trim() == p)
            || is_name_plate(b, speaker, &shown)
    };
    let kept: Vec<&translate::TranslatedBox> = shown.iter().copied().filter(|b| !is_plate(b)).collect();
    let mut dialogue: Vec<&translate::TranslatedBox> =
        kept.iter().copied().filter(|b| is_dialogue(&b.original)).collect();
    if dialogue.is_empty() && speaker.is_some() {
        // A short line under a name plate ("そうか") is still dialogue.
        dialogue = kept.clone();
    }
    let text = join_lines(dialogue.iter().map(|b| strip_speaker(&b.translated, speaker)));
    let all = join_lines(kept.iter().map(|b| b.translated.as_str()));
    let source = join_lines(dialogue.iter().map(|b| b.original.as_str()));
    (text, all, source)
}

fn join_lines<'a>(lines: impl Iterator<Item = &'a str>) -> String {
    lines.map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" ")
}

/// Letters and digits only, lowercased: "Akiya" == "AKIYA:" == "akiya".
fn name_key(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// A spoken line: dialogue punctuation, or long enough not to be a label.
fn is_dialogue(source: &str) -> bool {
    source.contains(DIALOGUE_MARKS)
        || source.chars().filter(|c| !c.is_whitespace()).count() >= DIALOGUE_MIN_CHARS
}

/// The name plate: its English is the speaker's name, or it's a short,
/// unpunctuated label sitting right above a dialogue box.
fn is_name_plate(
    b: &translate::TranslatedBox,
    speaker: Option<&str>,
    shown: &[&translate::TranslatedBox],
) -> bool {
    if speaker.is_some_and(|s| !name_key(s).is_empty() && name_key(s) == name_key(&b.translated)) {
        return true;
    }
    let chars = b.original.chars().filter(|c| !c.is_whitespace()).count();
    if chars == 0 || chars > PLATE_MAX_CHARS || b.original.contains(DIALOGUE_MARKS) {
        return false;
    }
    let (bx0, bx1) = (b.x as i64, (b.x + b.w) as i64);
    let below = b.y as i64 + b.h as i64 / 2;
    shown.iter().any(|o| {
        !std::ptr::eq(*o, b)
            && o.y as i64 >= below
            && (o.y as i64) < b.y as i64 + 4 * b.h.max(1) as i64
            && (o.x as i64) < bx1 + b.w as i64
            && bx0 < (o.x + o.w) as i64 + b.w as i64
            && is_dialogue(&o.original)
    })
}

/// "Akiya: Sorry." → "Sorry." when the translator kept the speaker tag.
fn strip_speaker<'a>(en: &'a str, speaker: Option<&str>) -> &'a str {
    let en = en.trim();
    let Some(speaker) = speaker.map(str::trim).filter(|s| !s.is_empty()) else {
        return en;
    };
    let head = en.get(..speaker.len()).filter(|h| h.eq_ignore_ascii_case(speaker));
    match head.and_then(|_| en[speaker.len()..].trim_start().strip_prefix([':', '：'])) {
        Some(rest) if !rest.trim().is_empty() => rest.trim_start(),
        _ => en,
    }
}

// ---------------------------------------------------------------------------
// Decision model (Clef-flash, local)
// ---------------------------------------------------------------------------

/// Longest a line waits for the decision model (loaded or GPU free)
/// before it's spoken without its emotion / screen check.
const DECIDE_WAIT: Duration = Duration::from_millis(150);
/// Language detection of an ambiguous game waits this long for a load
/// (from the on-disk quant cache: ~2 s).
const LANG_DECIDE_WAIT: Duration = Duration::from_secs(3);
/// Answers below this probability are treated as "don't know".
const DECIDE_MIN_PROB: f32 = 0.6;
/// A screen is skipped only when the model is this sure it isn't dialogue.
const NOT_DIALOGUE_PROB: f32 = 0.7;
/// Failed loads are retried after this long (or on reload).
const DECIDE_RETRY: Duration = Duration::from_secs(60);
/// Idle checks (unload after `idle_unload_secs`, or when no longer wanted).
const DECIDE_IDLE_TICK: Duration = Duration::from_secs(5);
/// The state text given with a question is cut to this many characters.
const DECIDE_STATE_CHARS: usize = 600;
/// LLM swap: unload the decision model first unless this much VRAM
/// (MiB) is free beyond the model file's size.
const LLM_VRAM_HEADROOM_MIB: u64 = 3072;

/// What a loaded Decider was built from: a change means a reload.
#[derive(Clone, PartialEq, Eq)]
struct DecideSig {
    model_dir: String,
    quant: String,
    vision: bool,
    max_image_pixels: u32,
    cache_dir: String,
}

impl DecideSig {
    /// None: disabled or no model directory.
    fn of(c: &config::Config) -> Option<Self> {
        let d = &c.decide;
        (d.enabled && !d.model_dir.trim().is_empty()).then(|| Self {
            model_dir: d.model_dir.clone(),
            quant: d.quant.clone(),
            vision: d.vision,
            max_image_pixels: d.max_image_pixels,
            cache_dir: d.cache_dir.clone(),
        })
    }
}

struct DecideSlot {
    ready: Option<(DecideSig, Arc<decide::Decider>)>,
    loading: Option<DecideSig>,
    failed: Option<(DecideSig, Instant)>,
    last_used: Option<Instant>,
}

static DECIDE: Mutex<DecideSlot> = Mutex::new(DecideSlot {
    ready: None,
    loading: None,
    failed: None,
    last_used: None,
});
/// Signalled (with DECIDE) when a load finished.
static DECIDE_LOADED: Condvar = Condvar::new();
/// For the status, without locking: 0 off, 1 loading, 2 loaded.
static DECIDE_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// An "auto" game's language is undecided and may need the model.
static LANG_NEEDS_DECIDE: AtomicBool = AtomicBool::new(false);

fn decide_status() -> &'static str {
    match DECIDE_STATE.load(Ordering::Acquire) {
        1 => "loading",
        2 => "loaded",
        _ => "off",
    }
}

fn set_decide_state(s: &DecideSlot) {
    let v = if s.ready.is_some() {
        2
    } else if s.loading.is_some() {
        1
    } else {
        0
    };
    DECIDE_STATE.store(v, Ordering::Release);
}

/// The model is wanted: configured, and dubbing is on or a game's
/// language still needs deciding.
fn decide_wanted(c: &config::Config) -> bool {
    DecideSig::of(c).is_some()
        && (dub::mode() != DubMode::Off || LANG_NEEDS_DECIDE.load(Ordering::Acquire))
}

/// The loaded model, starting a load (on its own thread) if it's wanted
/// and not loaded; waits up to `wait` for one in progress. Marks it used.
/// Never call with a non-zero wait on the UI thread.
fn get_decider(wait: Duration) -> Option<Arc<decide::Decider>> {
    let c = cfg();
    let sig = DecideSig::of(&c)?;
    if !decide_wanted(&c) {
        return None;
    }
    let deadline = Instant::now() + wait;
    let mut s = lock(&DECIDE);
    loop {
        if let Some((have, d)) = &s.ready {
            if *have == sig {
                let d = Arc::clone(d);
                s.last_used = Some(Instant::now());
                return Some(d);
            }
        }
        start_decide_load(&mut s, &sig);
        let now = Instant::now();
        if s.loading.is_none() || now >= deadline {
            return None;
        }
        s = DECIDE_LOADED
            .wait_timeout(s, deadline - now)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
}

/// Without waiting: load the model now if it's wanted (dub switched on).
fn prewarm_decider() {
    on_helper("translate-decide-prewarm", || {
        get_decider(Duration::ZERO);
    });
}

fn start_decide_load(s: &mut DecideSlot, sig: &DecideSig) {
    if s.loading.is_some() {
        return;
    }
    if s.failed.as_ref().is_some_and(|(f, at)| f == sig && at.elapsed() < DECIDE_RETRY) {
        return;
    }
    s.loading = Some(sig.clone());
    set_decide_state(s);
    let sig = sig.clone();
    let spawned = std::thread::Builder::new().name("translate-decide-load".into()).spawn({
        let sig = sig.clone();
        move || load_decider(sig)
    });
    if let Err(e) = spawned {
        eprintln!("translate: spawn decision-model load failed: {e}");
        s.loading = None;
        s.failed = Some((sig, Instant::now()));
        set_decide_state(s);
    }
}

fn load_decider(sig: DecideSig) {
    // A model of another config goes first (VRAM).
    let old = lock(&DECIDE).ready.take();
    drop(old);
    let cache_dir = if sig.cache_dir.trim().is_empty() {
        directories::ProjectDirs::from("", "", "translate").map(|d| d.cache_dir().join("clef"))
    } else {
        Some(std::path::PathBuf::from(&sig.cache_dir))
    };
    if let Some(dir) = &cache_dir {
        let _ = std::fs::create_dir_all(dir);
    }
    let opts = decide::DecideOptions {
        quant: decide::Quant::parse(&sig.quant).unwrap_or(decide::Quant::Q4K),
        vision: sig.vision,
        max_image_pixels: sig.max_image_pixels.max(1) as u64,
        cache_dir,
        ..Default::default()
    };
    let t0 = Instant::now();
    let loaded = catch_unwind(AssertUnwindSafe(|| {
        decide::Decider::load(std::path::Path::new(&sig.model_dir), opts)
    }));
    let mut s = lock(&DECIDE);
    s.loading = None;
    match loaded {
        Ok(Ok(d)) => {
            eprintln!(
                "translate: decision model loaded in {:.1}s{}",
                t0.elapsed().as_secs_f32(),
                if d.has_vision() { " (with vision)" } else { "" }
            );
            s.ready = Some((sig, Arc::new(d)));
            s.failed = None;
            s.last_used = Some(Instant::now());
        }
        Ok(Err(e)) => {
            eprintln!("translate: decision model load failed: {e:#}");
            s.failed = Some((sig, Instant::now()));
        }
        Err(_) => {
            eprintln!("translate: decision model load panicked");
            s.failed = Some((sig, Instant::now()));
        }
    }
    set_decide_state(&s);
    DECIDE_LOADED.notify_all();
}

/// Drop the decision model now (users finishing a call free it after).
fn release_decider(why: &str) {
    let old = {
        let mut s = lock(&DECIDE);
        let old = s.ready.take();
        set_decide_state(&s);
        old
    };
    if old.is_some() {
        drop(old);
        eprintln!("translate: decision model unloaded ({why})");
    }
}

/// Unloads the model when idle for `idle_unload_secs`, when it's no
/// longer wanted (dub off, languages decided) or its config changed.
fn start_decide_janitor() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("translate-decide-idle".into()).spawn(|| loop {
            std::thread::sleep(DECIDE_IDLE_TICK);
            let c = cfg();
            let why = {
                let s = lock(&DECIDE);
                let Some((sig, _)) = &s.ready else { continue };
                let idle = c.decide.idle_unload_secs;
                if DecideSig::of(&c).as_ref() != Some(sig) {
                    "config changed"
                } else if !decide_wanted(&c) {
                    "not needed"
                } else if idle > 0
                    && s.last_used.is_some_and(|t| t.elapsed() >= Duration::from_secs(idle as u64))
                {
                    "idle"
                } else {
                    continue;
                }
            };
            release_decider(why);
        });
        if let Err(e) = spawned {
            eprintln!("translate: spawn decision-model idle thread failed: {e}");
        }
    });
}

/// Before an LLM load: unload the decision model if the LLM might not
/// fit next to it (free VRAM < model file + headroom). Build thread only.
fn make_room_for_llm(model_path: &str) {
    if lock(&DECIDE).ready.is_none() {
        return;
    }
    let need = std::fs::metadata(model_path).map_or(0, |m| m.len() >> 20) + LLM_VRAM_HEADROOM_MIB;
    if query_vram_free().is_none_or(|free| free < need) {
        release_decider("VRAM for the translation model");
    }
}

/// Free VRAM on the first GPU (MiB). Blocking (nvidia-smi): helper threads.
fn query_vram_free() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse().ok()
}

/// The model for a dub line: loaded and the GPU not busy with a screen
/// translation (its prefill must not compete) by `deadline`, which is
/// at most DECIDE_WAIT after the line came up.
fn decider_for_line(deadline: Instant) -> Option<Arc<decide::Decider>> {
    let d = get_decider(deadline.saturating_duration_since(Instant::now()))?;
    while mt_screen_busy() {
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    Some(d)
}

/// A screen translation is running on the MT thread.
fn mt_screen_busy() -> bool {
    lock(&MT).inflight.as_ref().is_some_and(|f| matches!(f.kind, JobKind::Screen { .. }))
}

/// `s` cut to DECIDE_STATE_CHARS characters.
fn clip(s: &str) -> String {
    s.chars().take(DECIDE_STATE_CHARS).collect()
}

/// Auto-dub screen gate: false when the model is sure the screen isn't
/// dialogue (a menu, a choice list, no text). True without the model.
fn is_dialogue_screen(line: &ScreenLine, deadline: Instant) -> bool {
    let c = cfg();
    if !c.decide.screen_gate {
        return true;
    }
    let Some(shot) = line.shot.as_deref() else {
        return true;
    };
    let Some(d) = decider_for_line(deadline).filter(|d| d.has_vision()) else {
        return true;
    };
    let state = serde_json::json!({ "ocr_text": clip(&line.all) }).to_string();
    let q = [decide::Question::choice(
        "screen",
        "What kind of text does this game screen region show?",
        &[
            ("dialogue", "a character's spoken line or narration in a dialogue or text box"),
            ("menu", "a menu, settings, buttons or other interface labels"),
            ("choice", "a list of choices for the player to pick from"),
            ("no_text", "no readable text"),
        ],
    )];
    let t0 = Instant::now();
    match d.decide(&state, Some(shot), &q) {
        Ok(ans) => {
            let (kind, p) = ans.first().map_or(("dialogue", 0.0), |a| a.best());
            eprintln!("translate: dub: screen check in {} ms", t0.elapsed().as_millis());
            kind == "dialogue" || p < NOT_DIALOGUE_PROB
        }
        Err(e) => {
            eprintln!("translate: dub: screen check failed: {e:#}");
            true
        }
    }
}

/// The line's delivery (dub::Line.emotion) from its source + English
/// text; None (neutral) when unsure, disabled or the model isn't ready.
fn line_emotion(line: &ScreenLine, deadline: Instant) -> Option<String> {
    if !cfg().decide.emotion {
        return None;
    }
    let d = decider_for_line(deadline)?;
    let state = serde_json::json!({
        "speaker": line.speaker,
        "line_source": clip(&line.source),
        "line_english": clip(&line.text),
    })
    .to_string();
    let q = [decide::Question::choice(
        "emotion",
        "How should a voice actor deliver this game line?",
        &[
            ("neutral", "calm, plain, matter-of-fact"),
            ("happy", "happy, cheerful, amused, excited"),
            ("sad", "sad, hurt, lonely, gloomy"),
            ("angry", "angry, annoyed, irritated"),
            ("surprised", "surprised, shocked, startled"),
            ("whisper", "whispered, secretive, very quiet"),
            ("shout", "shouted, yelling, very loud"),
        ],
    )];
    let t0 = Instant::now();
    match d.decide(&state, None, &q) {
        Ok(ans) => {
            eprintln!("translate: dub: emotion in {} ms", t0.elapsed().as_millis());
            let (id, p) = ans.first()?.best();
            (id != "neutral" && p >= DECIDE_MIN_PROB).then(|| id.to_string())
        }
        Err(e) => {
            eprintln!("translate: dub: emotion failed: {e:#}");
            None
        }
    }
}

/// One frame of the whole window (buffer px). Blocking.
fn capture_window(win: &platform::Window) -> anyhow::Result<image::RgbaImage> {
    let rect = (0, 0, win.w.max(1) as u32, win.h.max(1) as u32);
    let mut stream = platform::get().open_stream(win, rect)?;
    match stream.next_event(Duration::from_secs(1), &|| true)? {
        platform::FrameEvent::Changed(img) => Ok(img),
        _ => anyhow::bail!("no frame"),
    }
}

/// `img` scaled down to at most `max_pixels` pixels (aspect kept).
fn downscale(img: &image::RgbaImage, max_pixels: u32) -> image::RgbaImage {
    let (w, h) = img.dimensions();
    let px = w as u64 * h as u64;
    let max = (max_pixels as u64).max(1);
    if px <= max {
        return img.clone();
    }
    let f = (max as f64 / px as f64).sqrt();
    let nw = ((w as f64 * f).floor() as u32).max(1);
    let nh = ((h as f64 * f).floor() as u32).max(1);
    image::imageops::thumbnail(img, nw, nh)
}

/// The OCR'd crop for the auto-dub screen gate (downscaled), when it may
/// be asked: Auto mode, gate on, a vision model configured.
fn dub_shot(c: &config::Config, img: &image::RgbaImage) -> Option<Arc<image::RgbaImage>> {
    (dub::mode() == DubMode::Auto && c.decide.screen_gate && c.decide.vision && DecideSig::of(c).is_some())
        .then(|| Arc::new(downscale(img, c.decide.max_image_pixels)))
}

// ---------------------------------------------------------------------------
// Source language ("auto")
// ---------------------------------------------------------------------------

/// Game key → decided language ("ja" / "en"), this session. Memory only.
static GAME_LANG: Mutex<BTreeMap<String, &'static str>> = Mutex::new(BTreeMap::new());
/// English words that only occur in running text, never in button rows.
const FUNCTION_WORDS: &[&str] = &[
    "the", "a", "an", "to", "of", "and", "is", "are", "was", "were", "you", "i", "it", "in", "that",
    "this", "what", "my", "me", "we", "be", "not", "your", "do", "have", "he", "she", "they", "with",
    "for", "on", "at", "but", "so", "if", "just", "can", "don't", "i'm", "it's",
];
/// "Clear English": this many words, this many of them function words.
const EN_MIN_WORDS: usize = 4;
const EN_MIN_FUNCTION_WORDS: usize = 2;
/// Japanese characters in MeikiOCR's output that make a game Japanese.
const JA_MIN_CHARS: usize = 2;

fn decided_language(game: &str) -> Option<&'static str> {
    lock(&GAME_LANG).get(game).copied()
}

/// Confidence floor for English OCR boxes (see the OCR stage).
const EN_MIN_CONFIDENCE: f32 = 0.8;

/// The language of this frame's game: fixed by the config, or for
/// "auto" decided once per game (None = not decidable from this frame).
fn source_language(c: &config::Config, img: &image::RgbaImage) -> anyhow::Result<Option<&'static str>> {
    match c.ocr.language.as_str() {
        "en" => Ok(Some("en")),
        "auto" => {
            let game = captured_game().unwrap_or_default();
            match decided_language(&game) {
                Some(l) => Ok(Some(l)),
                None => detect_language(&game, img, c),
            }
        }
        _ => Ok(Some("ja")),
    }
}

/// Script heuristic first (Japanese characters from MeikiOCR → ja; clear
/// English sentences from the English OCR → en); only when that's
/// ambiguous, the decision model on the screenshot. Logs only the result.
fn detect_language(
    game: &str,
    img: &image::RgbaImage,
    c: &config::Config,
) -> anyhow::Result<Option<&'static str>> {
    static EN_OCR_WARNED: AtomicBool = AtomicBool::new(false);
    let min_conf = c.ocr.confidence_threshold;
    let ja = cached_ocr(&ocr_config(&c.ocr, "ja"))?.run(img)?;
    let ja_chars: usize = ja
        .iter()
        .filter(|b| b.confidence >= min_conf)
        .map(|b| b.text.chars().filter(|ch| ocr::has_japanese(ch.encode_utf8(&mut [0; 4]))).count())
        .sum();
    let mut any_text = ja.iter().any(|b| b.confidence >= min_conf);
    let mut found = (ja_chars >= JA_MIN_CHARS).then_some(("ja", "script"));
    if found.is_none() {
        match cached_ocr(&ocr_config(&c.ocr, "en")) {
            Ok(en_ocr) => {
                let en = en_ocr.run(img)?;
                let (mut words, mut function) = (0usize, 0usize);
                for b in en.iter().filter(|b| b.confidence >= min_conf) {
                    any_text = true;
                    for w in b.text.split(|ch: char| !(ch.is_alphabetic() || ch == '\'')) {
                        if !ocr::has_source_text(w, "en") {
                            continue;
                        }
                        words += 1;
                        if FUNCTION_WORDS.contains(&w.to_lowercase().as_str()) {
                            function += 1;
                        }
                    }
                }
                if words >= EN_MIN_WORDS && function >= EN_MIN_FUNCTION_WORDS {
                    found = Some(("en", "script"));
                }
            }
            Err(e) => {
                if !EN_OCR_WARNED.swap(true, Ordering::AcqRel) {
                    eprintln!("translate: language detection without English OCR: {e:#}");
                }
            }
        }
    }
    if found.is_none() && any_text {
        found = decide_language(img, c).map(|l| (l, "decision model"));
    }
    let Some((language, how)) = found else {
        return Ok(None);
    };
    lock(&GAME_LANG).insert(game.to_string(), language);
    LANG_NEEDS_DECIDE.store(false, Ordering::Release);
    eprintln!("translate: source language: {language} (by {how})");
    autoregion::set_source_language(language);
    // An English game may not need the LLM (and the other OCR) at all.
    preload_backends(false);
    Ok(Some(language))
}

/// Ask the decision model which language the screenshot's text is in.
fn decide_language(img: &image::RgbaImage, c: &config::Config) -> Option<&'static str> {
    if !c.decide.vision || DecideSig::of(c).is_none() {
        return None;
    }
    LANG_NEEDS_DECIDE.store(true, Ordering::Release);
    let d = get_decider(LANG_DECIDE_WAIT).filter(|d| d.has_vision())?;
    let shot = downscale(img, c.decide.max_image_pixels);
    let q = [decide::Question::choice(
        "language",
        "Which language is the text shown in this game screenshot written in?",
        &[
            ("ja", "Japanese (kana/kanji)"),
            ("en", "English"),
            ("other", "another language or no readable text"),
        ],
    )];
    let ans = match d.decide("A screenshot of a video game.", Some(&shot), &q) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("translate: language check failed: {e:#}");
            return None;
        }
    };
    match ans.first()?.best() {
        ("ja", p) if p >= DECIDE_MIN_PROB => Some("ja"),
        ("en", p) if p >= DECIDE_MIN_PROB => Some("en"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// VRAM (status only)
// ---------------------------------------------------------------------------

/// nvidia-smi takes ~100 ms: query at most this often, off the UI thread.
const VRAM_TTL: Duration = Duration::from_secs(10);

struct VramCache {
    mib: Option<u64>,
    at: Option<Instant>,
    busy: bool,
}

static VRAM: Mutex<VramCache> = Mutex::new(VramCache { mib: None, at: None, busy: false });

/// This process's VRAM use (MiB) as last measured; refreshes in the
/// background when older than VRAM_TTL. None until the first measurement
/// (or without nvidia-smi).
fn vram_mib() -> Option<u64> {
    let mut v = lock(&VRAM);
    if !v.busy && v.at.is_none_or(|at| at.elapsed() >= VRAM_TTL) {
        v.busy = true;
        let spawned = std::thread::Builder::new().name("translate-vram".into()).spawn(|| {
            let mib = query_vram();
            let mut v = lock(&VRAM);
            (v.mib, v.at, v.busy) = (mib, Some(Instant::now()), false);
        });
        if spawned.is_err() {
            v.busy = false;
        }
    }
    v.mib
}

fn query_vram() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let pid = std::process::id().to_string();
    let mib: u64 = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_once(','))
        .filter(|(p, _)| p.trim() == pid)
        .filter_map(|(_, m)| m.trim().parse::<u64>().ok())
        .sum();
    (mib > 0).then_some(mib)
}

// ---------------------------------------------------------------------------
// Platform: monitors, focus
// ---------------------------------------------------------------------------

enum WmEvent {
    /// Monitor added/removed (or the slow poll ticked).
    Monitors,
    /// follow_focus: whether the captured window is now the focused one.
    Focus(bool),
}

/// Monitor hotplug → `MonitorsChanged`; focus changes → `GameFocus`.
/// The platform's watcher runs on its own thread, which is also where a
/// focus change gets its (blocking) `game_focused` lookup.
fn platform_events() -> impl futures::Stream<Item = Message> {
    use futures::StreamExt;
    let (tx, rx) = unbounded::<WmEvent>();
    if let Err(e) = std::thread::Builder::new()
        .name("translate-wm-events".into())
        .spawn(move || watch_platform(tx))
    {
        eprintln!("translate: spawn platform watcher failed: {e}");
    }
    rx.map(|event| match event {
        WmEvent::Monitors => Message::MonitorsChanged,
        WmEvent::Focus(focused) => Message::GameFocus(focused),
    })
}

fn watch_platform(tx: UnboundedSender<WmEvent>) {
    platform::get().watch(&mut |event| match event {
        platform::Event::OutputsChanged => tx.unbounded_send(WmEvent::Monitors).is_ok(),
        platform::Event::FocusChanged => match game_focused() {
            Some(focused) => tx.unbounded_send(WmEvent::Focus(focused)).is_ok(),
            None => true,
        },
    });
}

/// The window the worker last captured (identifier as in
/// `window_for_region`), whether it had focus at the last check, and
/// its dub cast key. Memory only; never logged.
struct Captured {
    identifier: String,
    focused: bool,
    /// Dub cast key (cast::game_key of class + initial title).
    game: String,
    /// Geometry as of the last stream open (whole-window screenshots).
    win: platform::Window,
}

static CAPTURED: Mutex<Option<Captured>> = Mutex::new(None);

/// Called by capture threads on each stream open. A newly captured window
/// gets its current focus looked up (blocking), so leaving it can pause.
fn remember_captured(win: &platform::Window) {
    if let Some(c) = lock(&CAPTURED).as_mut().filter(|c| c.identifier == win.identifier) {
        c.win = win.clone();
        return;
    }
    let focused = platform::get().focused_window().is_ok_and(|a| a.identifier == win.identifier);
    let game = cast::game_key(&win.class, &win.initial_title);
    if dub::mode() != DubMode::Off {
        let mut bound = lock(&DUB_GAME);
        match bound.as_deref() {
            None => *bound = Some(game.clone()),
            Some(g) if g != game => {
                drop(bound);
                dub_off_window_changed();
            }
            Some(_) => {}
        }
    }
    *lock(&CAPTURED) = Some(Captured {
        identifier: win.identifier.clone(),
        focused,
        game,
        win: win.clone(),
    });
}

/// The app (cast key) dubbing was switched on for, this session. Consent
/// is per app: the overlay follows whatever window is under its region, so
/// if that becomes a different app (a browser, chat…), dubbing switches
/// itself off rather than read it — the user re-enables it explicitly.
static DUB_GAME: Mutex<Option<String>> = Mutex::new(None);

fn dub_off_window_changed() {
    dub_stop();
    dub::set_mode(DubMode::Off);
    tray::set_dub(DubMode::Off);
    dub_forget();
    *lock(&DUB_GAME) = None;
    eprintln!("translate: dub off — the captured window is a different app");
}

/// Active mode (paused or not): the only time focus changes matter.
static WATCH_FOCUS: AtomicBool = AtomicBool::new(false);

/// follow_focus, after a focus change: Some(true) when the captured window
/// is focused, Some(false) when it just lost focus to another window. None
/// when that doesn't apply: off, not Active, nothing captured, no focused
/// window, or focus moved between two other windows. Blocking (platform
/// lookup): the event thread only.
fn game_focused() -> Option<bool> {
    if !cfg().behavior.follow_focus || !WATCH_FOCUS.load(Ordering::Acquire) {
        return None;
    }
    let identifier = lock(&CAPTURED).as_ref()?.identifier.clone();
    let active = platform::get().focused_window().ok()?;
    let focused = active.identifier == identifier;
    let mut captured = lock(&CAPTURED);
    // Re-captured (another window) meanwhile: its own state applies.
    let c = captured.as_mut().filter(|c| c.identifier == identifier)?;
    let had_focus = std::mem::replace(&mut c.focused, focused);
    (focused || had_focus).then_some(focused)
}

/// Monitors holding a layer surface of ours, or None (logged) if the
/// lookup failed. Blocking: helper threads only.
fn query_layer_outputs() -> Option<Vec<String>> {
    match platform::get().overlay_outputs(NAMESPACE) {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("translate: layer lookup failed: {e:#}");
            None
        }
    }
}

/// Enabled monitors in global logical coords, or None (logged) if the
/// lookup failed. Blocking: helper threads only.
fn query_outputs() -> Option<Vec<Output>> {
    match platform::get().outputs() {
        Ok(list) => Some(list),
        Err(e) => {
            eprintln!("translate: monitor lookup failed: {e:#}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x11_shape_is_the_frame_ring_plus_clipped_boxes() {
        let covers = |rects: &[(i32, i32, i32, i32)], x: i32, y: i32| {
            rects.iter().any(|&(rx, ry, rw, rh)| x >= rx && x < rx + rw && y >= ry && y < ry + rh)
        };
        let boxes = [(10.4, 20.0, 100.2, 30.0), (150.0, 80.0, 100.0, 50.0), (-20.0, -5.0, 10.0, 3.0)];
        let shape = x11_shape(200, 100, 3.0, boxes.into_iter(), false);
        // The ring is 3 px all the way round and is all that takes input.
        for (x, y) in [(0, 0), (199, 0), (0, 99), (199, 99), (100, 2), (100, 97), (2, 50), (197, 50)] {
            assert!(covers(&shape.visible, x, y) && covers(&shape.input, x, y), "ring at {x},{y}");
        }
        assert!(!covers(&shape.input, 100, 3) && !covers(&shape.input, 3, 50));
        assert_eq!(shape.input.len(), 4);
        assert_eq!(shape.input.iter().map(|r| r.2 * r.3).sum::<i32>(), 200 * 100 - 194 * 94);
        // Boxes show (grown to whole px) but let clicks through.
        assert!(covers(&shape.visible, 10, 20) && covers(&shape.visible, 110, 49));
        assert!(!covers(&shape.visible, 111, 30) && !covers(&shape.input, 50, 30));
        // Clipped to the window; one wholly outside is dropped.
        assert!(shape.visible.contains(&(150, 80, 50, 20)));
        assert_eq!(shape.visible.len(), 4 + 2);
        assert!(shape.visible.iter().all(|r| r.0 >= 0 && r.1 >= 0 && r.0 + r.2 <= 200 && r.1 + r.3 <= 100));
        // With their text selectable, the boxes take clicks too.
        let selecting = x11_shape(200, 100, 3.0, boxes.into_iter(), true);
        assert_eq!(selecting.visible, shape.visible);
        assert!(covers(&selecting.input, 50, 30) && covers(&selecting.input, 160, 90));
        assert!(!covers(&selecting.input, 130, 60));
        assert_eq!(selecting.input.len(), 4 + 2);
        // A window smaller than two borders still gets a sane ring.
        let tiny = x11_shape(4, 4, 3.0, std::iter::empty(), false);
        assert!(tiny.visible.iter().all(|r| r.2 >= 0 && r.3 >= 0 && r.0 + r.2 <= 4 && r.1 + r.3 <= 4));
    }
}
