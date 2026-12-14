// X11, any window manager: EWMH root properties for the window list and
// focus (falling back to the bare window tree when no EWMH window manager
// runs), RandR for monitors, Composite for a window's own pixels.
//
// Each query opens its own connection (cheap on a local socket, and it
// keeps the backend stateless); a stream and the watcher hold theirs.
// X ids and titles never reach a log: x11rb's error text names the
// offending resource id, so replies go through `reply`/`check`, which keep
// the error kind only.

use super::{EVENT_TICK, Event, FOCUS_SETTLE, FrameEvent, FrameStream, MONITOR_SETTLE, Output, Platform, Window};
use anyhow::{Result, anyhow, bail};
use image::RgbaImage;
use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};
use x11rb::connection::{Connection, RequestConnection as _};
use x11rb::cookie::{Cookie, VoidCookie};
use x11rb::errors::{ConnectionError, ReplyError};
use x11rb::protocol::composite::{self, ConnectionExt as _};
use x11rb::protocol::randr::{self, ConnectionExt as _};
use x11rb::protocol::shape::{self, ConnectionExt as _};
use x11rb::protocol::xproto::{
    Atom, AtomEnum, ChangeWindowAttributesAux, ClipOrdering, ColormapAlloc, ConfigureWindowAux, ConnectionExt as _,
    CreateWindowAux,
    EventMask, GrabMode, GrabStatus, ImageFormat, ImageOrder, MapState, PropMode, Rectangle, SELECTION_NOTIFY_EVENT,
    SelectionNotifyEvent, StackMode, VisualClass, WindowClass,
};
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as _;
use x11rb::x11_utils::TryParse;

/// Minimum spacing between frame fetches (~15 fps), as on Wayland.
const FRAME_INTERVAL: Duration = Duration::from_micros(66_667);
/// Longest single sleep, so `should_continue` is checked often.
const POLL_SLICE: Duration = Duration::from_millis(100);
/// _NET_WM_DESKTOP of a window shown on every desktop.
const ALL_DESKTOPS: u32 = 0xFFFF_FFFF;

x11rb::atom_manager! {
    Atoms: AtomsCookie {
        _NET_CLIENT_LIST_STACKING,
        _NET_ACTIVE_WINDOW,
        _NET_CURRENT_DESKTOP,
        _NET_WM_DESKTOP,
        _NET_WM_STATE,
        _NET_WM_STATE_HIDDEN,
        _NET_WM_PID,
        _NET_WM_NAME,
    }
}

pub struct X11 {
    /// Title of each window as first seen: the stand-in for an "initial
    /// title", so a game's cast key doesn't move when its title does.
    /// Memory only; pruned to the windows that still exist.
    titles: Mutex<HashMap<u32, String>>,
}

impl X11 {
    pub fn new() -> Self {
        Self { titles: Mutex::new(HashMap::new()) }
    }

    fn first_title(&self, id: u32, current: impl FnOnce() -> String) -> String {
        let mut titles = self.titles.lock().unwrap_or_else(PoisonError::into_inner);
        titles.entry(id).or_insert_with(current).clone()
    }

    fn forget_titles_except(&self, alive: &[u32]) {
        let mut titles = self.titles.lock().unwrap_or_else(PoisonError::into_inner);
        titles.retain(|id, _| alive.contains(id));
    }
}

impl Platform for X11 {
    fn name(&self) -> &'static str {
        "x11"
    }

    /// Windows on other desktops, minimized or unmapped ones, and this
    /// process's own are skipped; among the windows covering at least half
    /// as much of the region as the best one, the topmost wins.
    fn window_for_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<Window> {
        let s = Session::open()?;
        let stacking = s.stacking()?;
        self.forget_titles_except(&stacking);
        let current_desktop = s.cardinal(s.root, s.atoms._NET_CURRENT_DESKTOP);
        let mut cands: Vec<(Window, i64)> = Vec::new();
        for &id in &stacking {
            if !s.on_screen(id, current_desktop) {
                continue;
            }
            let Some(win) = s.describe(self, id) else { continue };
            let iw = ((x + w as i32).min(win.x + win.w) - x.max(win.x)).max(0) as i64;
            let ih = ((y + h as i32).min(win.y + win.h) - y.max(win.y)).max(0) as i64;
            if iw * ih > 0 {
                cands.push((win, iw * ih));
            }
        }
        let areas: Vec<i64> = cands.iter().map(|c| c.1).collect();
        pick_topmost(&areas)
            .map(|i| cands.swap_remove(i).0)
            .ok_or_else(|| anyhow!("no visible window overlaps region {x},{y} {w}x{h}"))
    }

    /// _NET_ACTIVE_WINDOW; without an EWMH window manager, the top-level
    /// window holding the input focus.
    fn focused_window(&self) -> Result<Window> {
        let s = Session::open()?;
        let id = match s.active_window() {
            Some(id) => id,
            None => s.focus_toplevel()?,
        };
        s.describe(self, id).ok_or_else(|| anyhow!("no focused window"))
    }

    /// RandR monitors. "Focused" is the one under the pointer (X has no
    /// focused monitor), else the primary. Without RandR 1.5: the whole
    /// screen as one output.
    fn outputs(&self) -> Result<Vec<Output>> {
        let s = Session::open()?;
        let mut outputs = s.monitors().unwrap_or_default();
        if outputs.is_empty() {
            outputs.push((
                Output { name: "screen".into(), x: 0, y: 0, w: s.root_w, h: s.root_h, focused: false },
                true,
            ));
        }
        let pointer = reply(s.conn.query_pointer(s.root)).ok().map(|p| (p.root_x as i32, p.root_y as i32));
        let under = pointer.and_then(|(px, py)| {
            outputs.iter().position(|(o, _)| px >= o.x && px < o.x + o.w && py >= o.y && py < o.y + o.h)
        });
        let focused = under.or_else(|| outputs.iter().position(|(_, primary)| *primary)).unwrap_or(0);
        Ok(outputs
            .into_iter()
            .enumerate()
            .map(|(i, (o, _))| Output { focused: i == focused, ..o })
            .collect())
    }

    fn overlay_outputs(&self, _namespace: &str) -> Result<Vec<String>> {
        bail!("no layer surfaces on X11")
    }

    /// PropertyNotify on the root for focus (needs an EWMH window manager),
    /// RandR and root-size events for monitors. Returns when the X server
    /// goes away.
    fn watch(&self, sink: &mut dyn FnMut(Event) -> bool) {
        let s = match Session::open() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("translate: x11: not watching for focus/monitor changes: {e:#}");
                return;
            }
        };
        let select = || -> Result<()> {
            let mask = EventMask::PROPERTY_CHANGE | EventMask::STRUCTURE_NOTIFY;
            check(s.conn.change_window_attributes(s.root, &ChangeWindowAttributesAux::new().event_mask(mask)))?;
            if s.has_randr() {
                let mask = randr::NotifyMask::SCREEN_CHANGE | randr::NotifyMask::CRTC_CHANGE;
                check(s.conn.randr_select_input(s.root, mask))?;
            }
            Ok(())
        };
        if let Err(e) = select() {
            eprintln!("translate: x11: not watching for focus/monitor changes: {e:#}");
            return;
        }
        // Deadlines: act once the burst of events has settled.
        let mut monitors_due: Option<Instant> = None;
        let mut focus_due: Option<Instant> = None;
        loop {
            use x11rb::protocol::Event as X;
            match s.conn.poll_for_event() {
                Ok(Some(X::PropertyNotify(e))) if e.atom == s.atoms._NET_ACTIVE_WINDOW => {
                    // Focus on nothing (an empty desktop, or a window that
                    // takes no focus such as an overlay): never a reason
                    // to pause.
                    if s.active_window().is_some() {
                        focus_due = Some(Instant::now() + FOCUS_SETTLE);
                    }
                    continue;
                }
                Ok(Some(X::RandrScreenChangeNotify(_) | X::RandrNotify(_))) => {
                    monitors_due = Some(Instant::now() + MONITOR_SETTLE);
                    continue;
                }
                Ok(Some(X::ConfigureNotify(e))) if e.window == s.root => {
                    monitors_due = Some(Instant::now() + MONITOR_SETTLE);
                    continue;
                }
                Ok(Some(_)) => continue,
                Ok(None) => std::thread::sleep(EVENT_TICK),
                Err(_) => return, // X server gone
            }
            let now = Instant::now();
            if monitors_due.is_some_and(|due| now >= due) {
                monitors_due = None;
                if !sink(Event::OutputsChanged) {
                    return;
                }
            }
            if focus_due.is_some_and(|due| now >= due) {
                focus_due = None;
                if !sink(Event::FocusChanged) {
                    return;
                }
            }
        }
    }

    /// The window's off-screen pixmap (Composite), so windows above it,
    /// the overlay included, are never in the picture.
    fn open_stream(&self, win: &Window, local_rect: (u32, u32, u32, u32)) -> Result<Box<dyn FrameStream>> {
        Ok(Box::new(Stream::open(win, local_rect)?))
    }

    /// GetImage on the root window, clipped to the screen.
    fn capture_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<RgbaImage> {
        let s = Session::open()?;
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w as i32).min(s.root_w);
        let y1 = (y + h as i32).min(s.root_h);
        if x1 <= x0 || y1 <= y0 {
            bail!("region {x},{y} {w}x{h} is off screen");
        }
        let root_visual = s.conn.setup().roots[s.screen].root_visual;
        let depth = s.conn.setup().roots[s.screen].root_depth;
        check_pixel_layout(&s.conn, depth, root_visual)?;
        let (cw, ch) = ((x1 - x0) as u32, (y1 - y0) as u32);
        let img = reply(s.conn.get_image(ImageFormat::Z_PIXMAP, s.root, x0 as i16, y0 as i16, cw as u16, ch as u16, !0))?;
        bgrx_to_rgba(&img.data, cw, ch)
    }

    /// A built-in rubber band: press, drag, release. Any other button or
    /// any key cancels (under XWayland keys only while an X11 window has
    /// focus), as does a drag smaller than SELECT_MIN px.
    fn select_region(&self) -> Result<Option<String>> {
        let s = Session::open()?;
        let conn = &s.conn;
        let id = || conn.generate_id().map_err(|_| anyhow!("X id allocation failed"));
        // The standard cursor font's crosshair (glyph 34, mask 35).
        let (font, cursor) = (id()?, id()?);
        check(conn.open_font(font, b"cursor"))?;
        check(conn.create_glyph_cursor(cursor, font, font, 34, 35, 0, 0, 0, 0xFFFF, 0xFFFF, 0xFFFF))?;
        let mask = EventMask::BUTTON_PRESS | EventMask::BUTTON_RELEASE | EventMask::POINTER_MOTION;
        // XWayland only hears about the pointer while it is over an X11
        // window, so the whole screen gets one for the selection: see-
        // through (a 32-bit window left unpainted), above everything.
        if reply(conn.query_extension(b"XWAYLAND")).is_ok_and(|r| r.present) {
            let screen = &conn.setup().roots[s.screen];
            let argb = screen
                .allowed_depths
                .iter()
                .filter(|d| d.depth == 32)
                .flat_map(|d| d.visuals.iter())
                .find(|v| v.class == VisualClass::TRUE_COLOR)
                .ok_or_else(|| anyhow!("the X server has no 32-bit visual"))?;
            let (colormap, cover) = (id()?, id()?);
            check(conn.create_colormap(ColormapAlloc::NONE, colormap, s.root, argb.visual_id))?;
            let aux = CreateWindowAux::new()
                .override_redirect(1)
                .background_pixel(0)
                .border_pixel(0)
                .colormap(colormap)
                .event_mask(mask)
                .cursor(cursor);
            check(conn.create_window(
                32,
                cover,
                s.root,
                0,
                0,
                s.root_w.max(1) as u16,
                s.root_h.max(1) as u16,
                0,
                WindowClass::INPUT_OUTPUT,
                argb.visual_id,
                &aux,
            ))?;
            check(conn.map_window(cover))?;
        }
        let grab = reply(conn.grab_pointer(
            false,
            s.root,
            mask,
            GrabMode::ASYNC,
            GrabMode::ASYNC,
            x11rb::NONE,
            cursor,
            x11rb::CURRENT_TIME,
        ))?;
        if grab.status != GrabStatus::SUCCESS {
            bail!("couldn't grab the pointer (another program is holding it)");
        }
        // For "any key cancels"; without it the mouse still works.
        let _ = reply(conn.grab_keyboard(false, s.root, x11rb::CURRENT_TIME, GrabMode::ASYNC, GrabMode::ASYNC));
        // The outline: four thin override-redirect windows, so it shows
        // with or without a compositing manager.
        let mut edges = [0u32; 4];
        for edge in &mut edges {
            *edge = id()?;
            let aux = CreateWindowAux::new().override_redirect(1).background_pixel(SELECT_COLOR);
            check(conn.create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                *edge,
                s.root,
                -8,
                -8,
                1,
                1,
                0,
                WindowClass::INPUT_OUTPUT,
                x11rb::COPY_FROM_PARENT,
                &aux,
            ))?;
        }
        let rect = |a: (i32, i32), b: (i32, i32)| (a.0.min(b.0), a.1.min(b.1), (a.0 - b.0).abs(), (a.1 - b.1).abs());
        let mut start: Option<(i32, i32)> = None;
        let picked = loop {
            use x11rb::protocol::Event as X;
            conn.flush().map_err(connection)?;
            match conn.wait_for_event().map_err(connection)? {
                X::ButtonPress(e) if e.detail == 1 => start = Some((e.root_x as i32, e.root_y as i32)),
                X::ButtonPress(_) | X::KeyPress(_) => break None,
                X::MotionNotify(e) => {
                    let Some(from) = start else { continue };
                    let (x, y, w, h) = rect(from, (e.root_x as i32, e.root_y as i32));
                    let t = SELECT_LINE;
                    let sides = [(x, y, w, t), (x, y + h - t, w, t), (x, y, t, h), (x + w - t, y, t, h)];
                    for (&edge, (ex, ey, ew, eh)) in edges.iter().zip(sides) {
                        let aux = ConfigureWindowAux::new()
                            .x(ex)
                            .y(ey.max(y))
                            .width(ew.max(1) as u32)
                            .height(eh.max(1) as u32)
                            .stack_mode(StackMode::ABOVE);
                        conn.configure_window(edge, &aux).map_err(connection)?;
                        conn.map_window(edge).map_err(connection)?;
                    }
                }
                X::ButtonRelease(e) if e.detail == 1 => {
                    let Some(from) = start else { continue };
                    let (x, y, w, h) = rect(from, (e.root_x as i32, e.root_y as i32));
                    break (w >= SELECT_MIN && h >= SELECT_MIN).then(|| format!("{x},{y} {w}x{h}"));
                }
                _ => {}
            }
        };
        // Closing the connection releases the grabs and destroys the outline.
        Ok(picked)
    }

    /// Owns the CLIPBOARD selection from a helper thread until another
    /// program takes it (X has no clipboard without a live owner, so the
    /// text also goes when the daemon quits). The KDE
    /// `x-kde-passwordManagerHint = secret` target is the X11 convention
    /// for "don't keep this".
    fn copy_sensitive(&self, text: &str) -> Result<()> {
        let (conn, screen) = x11rb::connect(None).map_err(|e| anyhow!("connecting to the X server: {e}"))?;
        let root = conn.setup().roots[screen].root;
        let atom = |name: &[u8]| reply(conn.intern_atom(false, name)).map(|r| r.atom);
        let targets = ClipboardTargets {
            clipboard: atom(b"CLIPBOARD")?,
            targets: atom(b"TARGETS")?,
            utf8: atom(b"UTF8_STRING")?,
            text_plain: atom(b"text/plain;charset=utf-8")?,
            secret_hint: atom(b"x-kde-passwordManagerHint")?,
        };
        if text.len() + 256 > conn.maximum_request_bytes() {
            bail!("too much text for the X clipboard");
        }
        let window = conn.generate_id().map_err(|_| anyhow!("X id allocation failed"))?;
        check(conn.create_window(
            x11rb::COPY_DEPTH_FROM_PARENT,
            window,
            root,
            -8,
            -8,
            1,
            1,
            0,
            WindowClass::INPUT_OUTPUT,
            x11rb::COPY_FROM_PARENT,
            &CreateWindowAux::new(),
        ))?;
        check(conn.set_selection_owner(window, targets.clipboard, x11rb::CURRENT_TIME))?;
        if reply(conn.get_selection_owner(targets.clipboard))?.owner != window {
            bail!("couldn't take the X clipboard");
        }
        let data = text.as_bytes().to_vec();
        std::thread::Builder::new()
            .name("translate-clipboard".into())
            .spawn(move || serve_clipboard(&conn, &targets, &data))
            .map_err(|e| anyhow!("clipboard thread: {e}"))?;
        Ok(())
    }
}

/// Outline colour and thickness of the region selector, and the smallest
/// drag that counts as a selection (px).
const SELECT_COLOR: u32 = 0x00F2_4D4D;
const SELECT_LINE: i32 = 2;
const SELECT_MIN: i32 = 8;

struct ClipboardTargets {
    clipboard: Atom,
    targets: Atom,
    utf8: Atom,
    text_plain: Atom,
    secret_hint: Atom,
}

/// Answer paste requests for `data` until the selection is taken away.
fn serve_clipboard(conn: &RustConnection, t: &ClipboardTargets, data: &[u8]) {
    use x11rb::protocol::Event as X;
    loop {
        let request = match conn.wait_for_event() {
            Ok(X::SelectionRequest(e)) => e,
            Ok(X::SelectionClear(_)) | Err(_) => return,
            Ok(_) => continue,
        };
        // Obsolete clients send no property: the target names it.
        let property = if request.property == x11rb::NONE { request.target } else { request.property };
        let written = if request.target == t.targets {
            let list = [t.targets, t.utf8, t.text_plain, t.secret_hint];
            conn.change_property32(PropMode::REPLACE, request.requestor, property, AtomEnum::ATOM, &list).is_ok()
        } else if request.target == t.utf8 || request.target == t.text_plain {
            conn.change_property8(PropMode::REPLACE, request.requestor, property, request.target, data).is_ok()
        } else if request.target == t.secret_hint {
            conn.change_property8(PropMode::REPLACE, request.requestor, property, request.target, b"secret").is_ok()
        } else {
            false
        };
        let notify = SelectionNotifyEvent {
            response_type: SELECTION_NOTIFY_EVENT,
            sequence: 0,
            time: request.time,
            requestor: request.requestor,
            selection: request.selection,
            target: request.target,
            property: if written { property } else { x11rb::NONE },
        };
        let sent = conn.send_event(false, request.requestor, EventMask::NO_EVENT, notify);
        if sent.is_err() || conn.flush().is_err() {
            return;
        }
    }
}

/// The connection the overlay window's shape and stacking requests go out
/// on: they are frequent (every render change), so it is kept open.
static OVERLAY_CONN: Mutex<Option<RustConnection>> = Mutex::new(None);

/// Send requests for the overlay window without waiting for replies (the
/// UI thread calls this). A dead connection is dropped and reopened on the
/// next call; failures are logged by kind only.
fn overlay_request(what: &str, send: impl FnOnce(&RustConnection) -> Result<(), ConnectionError>) {
    let mut slot = OVERLAY_CONN.lock().unwrap_or_else(PoisonError::into_inner);
    if slot.is_none() {
        match x11rb::connect(None) {
            Ok((conn, _)) => *slot = Some(conn),
            Err(e) => {
                eprintln!("translate: x11: {what}: connecting to the X server: {e}");
                return;
            }
        }
    }
    let Some(conn) = slot.as_ref() else { return };
    let sent = send(conn).and_then(|()| conn.flush());
    // Nobody reads this connection: drain errors of unchecked requests.
    let drained = loop {
        match conn.poll_for_event() {
            Ok(Some(_)) => {}
            Ok(None) => break Ok(()),
            Err(e) => break Err(e),
        }
    };
    if let Err(e) = sent.and(drained) {
        eprintln!("translate: x11: {what}: X connection: {e}");
        *slot = None;
    }
}

/// Shape window `window` down to `visible` and make only `input` take
/// pointer events; rects are (x, y, w, h) in window px. Empty `visible`
/// = nothing of the window shows.
pub fn set_shape(window: u32, visible: &[(i32, i32, i32, i32)], input: &[(i32, i32, i32, i32)]) {
    let rects = |list: &[(i32, i32, i32, i32)]| -> Vec<Rectangle> {
        list.iter()
            .filter(|r| r.2 > 0 && r.3 > 0)
            .map(|&(x, y, w, h)| Rectangle {
                x: x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                y: y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                width: w.min(u16::MAX as i32) as u16,
                height: h.min(u16::MAX as i32) as u16,
            })
            .collect()
    };
    let (visible, input) = (rects(visible), rects(input));
    overlay_request("shape", |conn| {
        for (kind, list) in [(shape::SK::BOUNDING, &visible), (shape::SK::INPUT, &input)] {
            conn.shape_rectangles(shape::SO::SET, kind, ClipOrdering::UNSORTED, window, 0, 0, list)?;
        }
        Ok(())
    });
}

/// Put `window` on top of the stack. An override-redirect window isn't
/// restacked by the window manager, so a window raised later covers it.
pub fn raise(window: u32) {
    overlay_request("raise", |conn| {
        conn.configure_window(window, &ConfigureWindowAux::new().stack_mode(StackMode::ABOVE))?;
        Ok(())
    });
}

/// What puts this display's windows on the screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compositing {
    /// The X server alone: no window is see-through.
    None,
    /// A compositing manager (picom, KWin, Mutter, xfwm4, ...).
    Manager,
    /// A Wayland compositor: this is XWayland.
    Xwayland,
}

/// Ask the server (a compositing manager can come and go, so this is not
/// cached). Anything that fails counts as `None`.
pub fn compositing() -> Compositing {
    let Ok(s) = Session::open() else { return Compositing::None };
    if reply(s.conn.query_extension(b"XWAYLAND")).is_ok_and(|r| r.present) {
        return Compositing::Xwayland;
    }
    // ICCCM: a compositing manager owns _NET_WM_CM_S<screen>.
    let owned = reply(s.conn.intern_atom(false, format!("_NET_WM_CM_S{}", s.screen).as_bytes()))
        .and_then(|atom| reply(s.conn.get_selection_owner(atom.atom)))
        .is_ok_and(|owner| owner.owner != x11rb::NONE);
    if owned { Compositing::Manager } else { Compositing::None }
}

/// The pointer in screen px. One round trip on the overlay connection
/// (the UI thread asks while a drag is in progress).
pub fn pointer() -> Option<(i32, i32)> {
    let mut slot = OVERLAY_CONN.lock().unwrap_or_else(PoisonError::into_inner);
    if slot.is_none() {
        *slot = x11rb::connect(None).ok().map(|(conn, _)| conn);
    }
    let conn = slot.as_ref()?;
    let root = conn.setup().roots.first()?.root;
    match conn.query_pointer(root).ok().and_then(|cookie| cookie.reply().ok()) {
        Some(p) => Some((p.root_x as i32, p.root_y as i32)),
        None => {
            *slot = None;
            None
        }
    }
}

/// Index of the window the user sees, given each candidate's overlap with
/// the region in stacking order (bottom to top): the topmost one covering
/// at least half as much as the best.
fn pick_topmost(areas: &[i64]) -> Option<usize> {
    let max = areas.iter().copied().max().filter(|&a| a > 0)?;
    areas.iter().rposition(|&a| a * 2 >= max)
}

/// One connection with the root window and atoms looked up.
struct Session {
    conn: RustConnection,
    screen: usize,
    root: u32,
    root_w: i32,
    root_h: i32,
    atoms: Atoms,
}

impl Session {
    fn open() -> Result<Self> {
        let (conn, screen) = x11rb::connect(None).map_err(|e| anyhow!("connecting to the X server: {e}"))?;
        let root = &conn.setup().roots[screen];
        let (id, w, h) = (root.root, root.width_in_pixels as i32, root.height_in_pixels as i32);
        let atoms = Atoms::new(&conn).map_err(connection)?.reply().map_err(scrub)?;
        Ok(Self { conn, screen, root: id, root_w: w, root_h: h, atoms })
    }

    /// A 32-bit list property, or None when unset (or the window is gone).
    fn u32s(&self, win: u32, prop: Atom) -> Option<Vec<u32>> {
        let r = reply(self.conn.get_property(false, win, prop, AtomEnum::ANY, 0, 4096)).ok()?;
        Some(r.value32()?.collect())
    }

    fn cardinal(&self, win: u32, prop: Atom) -> Option<u32> {
        self.u32s(win, prop)?.first().copied()
    }

    /// A text property as (lossy) UTF-8; empty when unset.
    fn text(&self, win: u32, prop: impl Into<Atom>) -> String {
        match reply(self.conn.get_property(false, win, prop, AtomEnum::ANY, 0, 1024)) {
            Ok(r) if r.format == 8 => String::from_utf8_lossy(&r.value).into_owned(),
            _ => String::new(),
        }
    }

    /// Top-level client windows, bottom to top. Without an EWMH window
    /// manager the root's children are the top-levels, in stacking order.
    fn stacking(&self) -> Result<Vec<u32>> {
        match self.u32s(self.root, self.atoms._NET_CLIENT_LIST_STACKING) {
            Some(list) if !list.is_empty() => Ok(list),
            _ => Ok(reply(self.conn.query_tree(self.root))?.children),
        }
    }

    fn active_window(&self) -> Option<u32> {
        self.cardinal(self.root, self.atoms._NET_ACTIVE_WINDOW).filter(|&id| id != 0)
    }

    /// The top-level ancestor of the window holding the input focus.
    fn focus_toplevel(&self) -> Result<u32> {
        let mut id = reply(self.conn.get_input_focus())?.focus;
        // 0 = None, 1 = PointerRoot.
        if id <= 1 || id == self.root {
            bail!("no focused window");
        }
        for _ in 0..32 {
            let parent = reply(self.conn.query_tree(id))?.parent;
            if parent == self.root || parent == 0 {
                return Ok(id);
            }
            id = parent;
        }
        bail!("no focused window")
    }

    /// Shown right now: mapped, a normal window, not minimized, on the
    /// current desktop, and not one of ours.
    fn on_screen(&self, id: u32, current_desktop: Option<u32>) -> bool {
        let Ok(attrs) = reply(self.conn.get_window_attributes(id)) else { return false };
        if attrs.map_state != MapState::VIEWABLE
            || attrs.class != WindowClass::INPUT_OUTPUT
            || attrs.override_redirect
        {
            return false;
        }
        if self.cardinal(id, self.atoms._NET_WM_PID) == Some(std::process::id()) {
            return false;
        }
        if let (Some(current), Some(desktop)) = (current_desktop, self.cardinal(id, self.atoms._NET_WM_DESKTOP)) {
            if desktop != ALL_DESKTOPS && desktop != current {
                return false;
            }
        }
        let hidden = self.atoms._NET_WM_STATE_HIDDEN;
        !self.u32s(id, self.atoms._NET_WM_STATE).is_some_and(|states| states.contains(&hidden))
    }

    /// Geometry in root coordinates plus the cast-key strings.
    fn describe(&self, platform: &X11, id: u32) -> Option<Window> {
        let geometry = reply(self.conn.get_geometry(id)).ok()?;
        let origin = reply(self.conn.translate_coordinates(id, self.root, 0, 0)).ok()?;
        if geometry.width == 0 || geometry.height == 0 {
            return None;
        }
        // WM_CLASS is "instance\0class\0"; the class is what other tools
        // (and Hyprland, for X clients) call the window class.
        let wm_class = self.text(id, AtomEnum::WM_CLASS);
        let mut parts = wm_class.split('\0').filter(|p| !p.is_empty());
        let instance = parts.next().unwrap_or_default();
        let class = parts.next().unwrap_or(instance).to_string();
        let initial_title = platform.first_title(id, || {
            let name = self.text(id, self.atoms._NET_WM_NAME);
            if name.is_empty() { self.text(id, AtomEnum::WM_NAME) } else { name }
        });
        Some(Window {
            identifier: format!("{id:x}"),
            x: origin.dst_x as i32,
            y: origin.dst_y as i32,
            w: geometry.width as i32,
            h: geometry.height as i32,
            class,
            initial_title,
        })
    }

    fn has_randr(&self) -> bool {
        reply(self.conn.randr_query_version(1, 5)).is_ok_and(|v| (v.major_version, v.minor_version) >= (1, 5))
    }

    /// Monitors with their primary flag; None without RandR 1.5.
    fn monitors(&self) -> Option<Vec<(Output, bool)>> {
        if !self.has_randr() {
            return None;
        }
        let list = reply(self.conn.randr_get_monitors(self.root, true)).ok()?;
        let mut outputs = Vec::new();
        for m in list.monitors {
            let name = reply(self.conn.get_atom_name(m.name))
                .map(|r| String::from_utf8_lossy(&r.name).into_owned())
                .unwrap_or_default();
            if name.is_empty() || m.width == 0 || m.height == 0 {
                continue;
            }
            outputs.push((
                Output {
                    name,
                    x: m.x as i32,
                    y: m.y as i32,
                    w: m.width as i32,
                    h: m.height as i32,
                    focused: false,
                },
                m.primary,
            ));
        }
        Some(outputs)
    }
}

/// Polls the window's Composite pixmap at ≤ ~15 fps and reports a frame
/// when the crop's bytes hash differently from the last reported one.
struct Stream {
    conn: RustConnection,
    win: u32,
    /// Id for the window's pixmap, named afresh for every frame: under
    /// XWayland each presented frame is a new pixmap, and one named
    /// earlier keeps showing the old frame.
    pixmap: u32,
    /// Window size at open; a resize ends the stream.
    size: (u16, u16),
    /// Crop in window px (= logical px: X has no per-window scale).
    rect: (u32, u32, u32, u32),
    last_hash: Option<u64>,
    next_fetch_at: Instant,
    frames_seen: u64,
    process_time: Duration,
}

impl Stream {
    fn open(win: &Window, local_rect: (u32, u32, u32, u32)) -> Result<Self> {
        let id = u32::from_str_radix(&win.identifier, 16).map_err(|_| anyhow!("not an X window"))?;
        let (conn, _) = x11rb::connect(None).map_err(|e| anyhow!("connecting to the X server: {e}"))?;
        // NameWindowPixmap needs Composite 0.2.
        let version = reply(conn.composite_query_version(0, 4)).map_err(|_| anyhow!("X server lacks Composite"))?;
        if (version.major_version, version.minor_version) < (0, 2) {
            bail!("X server's Composite is too old");
        }
        let geometry = reply(conn.get_geometry(id))?;
        let attrs = reply(conn.get_window_attributes(id))?;
        check_pixel_layout(&conn, geometry.depth, attrs.visual)?;
        let (ww, wh) = (geometry.width as u32, geometry.height as u32);
        let (x, y, w, h) = local_rect;
        let rect = (x.min(ww), y.min(wh), w.min(ww.saturating_sub(x)), h.min(wh.saturating_sub(y)));
        if rect.2 == 0 || rect.3 == 0 {
            bail!("capture rect is outside the window");
        }
        // Automatic redirection keeps the window's contents in off-screen
        // storage (already the case under a compositing manager) without
        // changing what is on screen. BadMatch below = not viewable.
        check(conn.composite_redirect_window(id, composite::Redirect::AUTOMATIC))?;
        let pixmap = conn.generate_id().map_err(|_| anyhow!("X id allocation failed"))?;
        check(conn.composite_name_window_pixmap(id, pixmap))?;
        check(conn.free_pixmap(pixmap))?;
        eprintln!("translate: x11: stream open buffer={ww}x{wh} scale=1.000");
        Ok(Self {
            conn,
            win: id,
            pixmap,
            size: (geometry.width, geometry.height),
            rect,
            last_hash: None,
            next_fetch_at: Instant::now(),
            frames_seen: 0,
            process_time: Duration::ZERO,
        })
    }

    /// The crop's current bytes (BGRX), or None when the window can't be
    /// read as opened: closed, unmapped or resized.
    fn fetch(&mut self) -> Result<Option<Vec<u8>>> {
        let (x, y, w, h) = self.rect;
        // Pipelined: one round trip.
        let geometry = self.conn.get_geometry(self.win).map_err(connection)?;
        let attrs = self.conn.get_window_attributes(self.win).map_err(connection)?;
        // A failed naming (window gone or unmapped) shows as a failed read.
        self.conn.composite_name_window_pixmap(self.win, self.pixmap).map_err(connection)?.ignore_error();
        let image = self
            .conn
            .get_image(ImageFormat::Z_PIXMAP, self.pixmap, x as i16, y as i16, w as u16, h as u16, !0)
            .map_err(connection)?;
        self.conn.free_pixmap(self.pixmap).map_err(connection)?.ignore_error();
        let (geometry, attrs, image) = (geometry.reply(), attrs.reply(), image.reply());
        for failed in [geometry.as_ref().err(), attrs.as_ref().err(), image.as_ref().err()].into_iter().flatten() {
            if let ReplyError::ConnectionError(e) = failed {
                bail!("X connection: {e}");
            }
        }
        let (Ok(geometry), Ok(attrs), Ok(image)) = (geometry, attrs, image) else { return Ok(None) };
        if (geometry.width, geometry.height) != self.size || attrs.map_state != MapState::VIEWABLE {
            return Ok(None);
        }
        Ok(Some(image.data))
    }
}

impl FrameStream for Stream {
    fn next_event(&mut self, max_wait: Duration, should_continue: &dyn Fn() -> bool) -> Result<FrameEvent> {
        let deadline = Instant::now() + max_wait;
        loop {
            if !should_continue() {
                return Ok(FrameEvent::Unchanged);
            }
            let now = Instant::now();
            if now < self.next_fetch_at {
                if now >= deadline {
                    return Ok(FrameEvent::Unchanged);
                }
                std::thread::sleep((self.next_fetch_at.min(deadline) - now).min(POLL_SLICE));
                continue;
            }
            self.next_fetch_at = now + FRAME_INTERVAL;
            let Some(data) = self.fetch()? else { return Ok(FrameEvent::Stopped) };
            let started = Instant::now();
            self.frames_seen += 1;
            let hash = xxhash_rust::xxh3::xxh3_64(&data);
            if self.last_hash == Some(hash) {
                self.process_time += started.elapsed();
                if Instant::now() >= deadline {
                    return Ok(FrameEvent::Unchanged);
                }
                continue;
            }
            self.last_hash = Some(hash);
            let img = bgrx_to_rgba(&data, self.rect.2, self.rect.3)?;
            self.process_time += started.elapsed();
            return Ok(FrameEvent::Changed(img));
        }
    }

    fn scale(&self) -> f32 {
        1.0
    }

    fn stats(&self) -> (u64, Duration) {
        (self.frames_seen, self.process_time)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _ = self.conn.composite_unredirect_window(self.win, composite::Redirect::AUTOMATIC);
        let _ = self.conn.flush();
    }
}

/// GetImage hands back the server's native layout; only the one every
/// current server uses is decoded: 32 bits per pixel, little-endian,
/// 8-bit channels with red on top (BGRX in memory).
fn check_pixel_layout(conn: &RustConnection, depth: u8, visual: u32) -> Result<()> {
    let setup = conn.setup();
    let bpp = setup.pixmap_formats.iter().find(|f| f.depth == depth).map(|f| f.bits_per_pixel);
    if bpp != Some(32) || setup.image_byte_order != ImageOrder::LSB_FIRST {
        bail!("unsupported X pixel format (depth {depth}, {bpp:?} bits per pixel)");
    }
    let masks = setup
        .roots
        .iter()
        .flat_map(|r| &r.allowed_depths)
        .flat_map(|d| &d.visuals)
        .find(|v| v.visual_id == visual)
        .map(|v| (v.red_mask, v.green_mask, v.blue_mask));
    if masks != Some((0xFF_0000, 0xFF00, 0xFF)) {
        bail!("unsupported X visual (channel masks {masks:x?})");
    }
    Ok(())
}

fn bgrx_to_rgba(data: &[u8], w: u32, h: u32) -> Result<RgbaImage> {
    let len = w as usize * h as usize * 4;
    if data.len() < len {
        bail!("short image from the X server ({} of {len} bytes)", data.len());
    }
    let mut out = Vec::with_capacity(len);
    for px in data[..len].chunks_exact(4) {
        out.extend_from_slice(&[px[2], px[1], px[0], 255]);
    }
    RgbaImage::from_raw(w, h, out).ok_or_else(|| anyhow!("image buffer size mismatch"))
}

fn connection(e: ConnectionError) -> anyhow::Error {
    anyhow!("X connection: {e}")
}

/// The error kind only: x11rb's own text includes the resource id.
fn scrub(e: ReplyError) -> anyhow::Error {
    match e {
        ReplyError::ConnectionError(e) => connection(e),
        ReplyError::X11Error(e) => anyhow!("X error: {:?}", e.error_kind),
    }
}

fn reply<R: TryParse>(cookie: Result<Cookie<'_, RustConnection, R>, ConnectionError>) -> Result<R> {
    cookie.map_err(connection)?.reply().map_err(scrub)
}

fn check(cookie: Result<VoidCookie<'_, RustConnection>, ConnectionError>) -> Result<()> {
    cookie.map_err(connection)?.check().map_err(scrub)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topmost_substantial_overlap_wins() {
        // Bottom to top. A sliver of a window above doesn't steal the pick…
        assert_eq!(pick_topmost(&[1000, 10]), Some(0));
        // …but one covering at least half as much does.
        assert_eq!(pick_topmost(&[1000, 500]), Some(1));
        assert_eq!(pick_topmost(&[400, 1000, 499]), Some(1));
        assert_eq!(pick_topmost(&[1000, 1000, 1000]), Some(2));
        assert_eq!(pick_topmost(&[]), None);
        assert_eq!(pick_topmost(&[0, 0]), None);
    }

    #[test]
    fn decodes_bgrx() {
        let img = bgrx_to_rgba(&[1, 2, 3, 0, 4, 5, 6, 99], 2, 1).unwrap();
        assert_eq!(img.as_raw(), &[3, 2, 1, 255, 6, 5, 4, 255]);
        assert!(bgrx_to_rgba(&[0; 4], 2, 1).is_err());
    }
}
