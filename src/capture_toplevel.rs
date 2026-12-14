// Per-toplevel capture via ext-image-copy-capture-v1. Captures the game
// window's buffer directly, bypassing the composited output (so our own
// layer-shell overlay is never in the buffer).
//
// Selection: hyprctl clients -j gives us each window's global rect; we
// pick the visible one with the largest overlap with the user's drag
// region. The window's `stableId` is matched against the identifier event
// from ext-foreign-toplevel-list-v1.

use crate::capture::{decode_rect, make_shm, pick_shm_format, pump};
use anyhow::{Result, anyhow, bail};
use image::RgbaImage;
use std::os::fd::{AsFd, OwnedFd};
use std::time::{Duration, Instant};
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_shm::{self, WlShm};
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_client::backend::ObjectId;
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum};
use wayland_protocols::ext::foreign_toplevel_list::v1::client::{
    ext_foreign_toplevel_handle_v1::{self, ExtForeignToplevelHandleV1},
    ext_foreign_toplevel_list_v1::{self, ExtForeignToplevelListV1},
};
use wayland_protocols::ext::image_capture_source::v1::client::{
    ext_foreign_toplevel_image_capture_source_manager_v1::ExtForeignToplevelImageCaptureSourceManagerV1,
    ext_image_capture_source_v1::ExtImageCaptureSourceV1,
};
use wayland_protocols::ext::image_copy_capture::v1::client::{
    ext_image_copy_capture_frame_v1::{self, ExtImageCopyCaptureFrameV1, FailureReason},
    ext_image_copy_capture_manager_v1::{ExtImageCopyCaptureManagerV1, Options},
    ext_image_copy_capture_session_v1::{self, ExtImageCopyCaptureSessionV1},
};
use xxhash_rust::xxh3::Xxh3;

/// Minimum spacing between frame requests (~15 fps). Hyprland renders the
/// window for every capture request, changed or not, so this bounds both
/// our hashing and the compositor's copy cost.
const FRAME_INTERVAL: Duration = Duration::from_micros(66_667);
/// Longest single poll, so `should_continue` is checked often.
const POLL_SLICE: Duration = Duration::from_millis(100);
/// Consecutive buffer_constraints failures tolerated before giving up.
const MAX_CONSTRAINT_RETRIES: u32 = 10;

/// Geometry of a Hyprland client window in global logical coords.
/// `identifier` is the ext-foreign-toplevel identifier; `class` and
/// `initial_title` only key the per-game dub cast. Never log any of them
/// (no Debug derive on purpose).
#[derive(Clone)]
pub struct HyprWindow {
    pub identifier: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub class: String,
    pub initial_title: String,
}

fn hyprctl_json(what: &str) -> Result<serde_json::Value> {
    let out = std::process::Command::new("hyprctl").args([what, "-j"]).output()?;
    if !out.status.success() {
        bail!("hyprctl {what} exit {}", out.status);
    }
    Ok(serde_json::from_slice(&out.stdout)?)
}

/// Parse one `hyprctl clients -j` entry. Hyprland 0.56 reports the
/// foreign-toplevel identifier as `stableId`; older versions used the
/// bare-hex `address`.
fn window_from_json(c: &serde_json::Value) -> Option<HyprWindow> {
    let at = c.get("at")?.as_array()?;
    let size = c.get("size")?.as_array()?;
    if at.len() != 2 || size.len() != 2 {
        return None;
    }
    let identifier = c
        .get("stableId")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| c.get("address").and_then(|v| v.as_str()).map(strip_0x))
        .filter(|s| !s.is_empty())?
        .to_string();
    let (w, h) = (size[0].as_i64()? as i32, size[1].as_i64()? as i32);
    if w <= 0 || h <= 0 {
        return None;
    }
    let string = |k: &str| c.get(k).and_then(|v| v.as_str()).unwrap_or_default().to_string();
    Some(HyprWindow {
        identifier,
        x: at[0].as_i64()? as i32,
        y: at[1].as_i64()? as i32,
        w,
        h,
        class: string("class"),
        initial_title: string("initialTitle"),
    })
}

fn strip_0x(s: &str) -> &str {
    s.strip_prefix("0x").unwrap_or(s)
}

/// Find the on-screen Hyprland window with the largest overlap with
/// `(x, y, w, h)`. Hidden/unmapped windows and windows on workspaces not
/// currently shown are skipped; the topmost (fullscreen > floating > tiled)
/// substantially overlapping window wins, then overlap, then recent focus.
pub fn pick_window_for_region(x: i32, y: i32, w: u32, h: u32) -> Result<HyprWindow> {
    let clients = hyprctl_json("clients")?;
    let clients = clients.as_array().ok_or_else(|| anyhow!("hyprctl clients json not array"))?;
    let monitors = hyprctl_json("monitors")?;

    // Shown workspaces: each monitor's active one plus its open special
    // workspace (id 0 = none).
    let mut visible: Vec<i64> = Vec::new();
    for m in monitors.as_array().into_iter().flatten() {
        for key in ["activeWorkspace", "specialWorkspace"] {
            let id = m.get(key).and_then(|ws| ws.get("id")).and_then(|v| v.as_i64());
            if let Some(id) = id.filter(|&id| id != 0) {
                visible.push(id);
            }
        }
    }

    let flag = |c: &serde_json::Value, k: &str, default: bool| {
        c.get(k).and_then(|v| v.as_bool()).unwrap_or(default)
    };
    // Candidates: (window, overlap, stacking layer, focusHistoryID).
    let mut cands: Vec<(HyprWindow, i64, u8, i64)> = Vec::new();
    for c in clients {
        if flag(c, "hidden", false) || !flag(c, "mapped", true) {
            continue;
        }
        let ws = c.get("workspace").and_then(|ws| ws.get("id")).and_then(|v| v.as_i64());
        if !flag(c, "pinned", false) && !ws.is_some_and(|id| visible.contains(&id)) {
            continue;
        }
        let Some(win) = window_from_json(c) else { continue };
        let iw = ((x + w as i32).min(win.x + win.w) - x.max(win.x)).max(0) as i64;
        let ih = ((y + h as i32).min(win.y + win.h) - y.max(win.y)).max(0) as i64;
        let area = iw * ih;
        if area <= 0 {
            continue;
        }
        // Hyprland draws fullscreen over floating over tiled, so the window
        // the user sees in the region is the highest layer covering it.
        let fullscreen = c
            .get("fullscreen")
            .is_some_and(|v| v.as_bool().unwrap_or(false) || v.as_i64().unwrap_or(0) > 0);
        let layer = if fullscreen { 2 } else if flag(c, "floating", false) { 1 } else { 0 };
        let focus = c.get("focusHistoryID").and_then(|v| v.as_i64()).unwrap_or(i64::MAX);
        cands.push((win, area, layer, focus));
    }
    // Among windows covering at least half as much of the region as the
    // best one: top layer first, then overlap, then most recently focused.
    let max_area = cands.iter().map(|c| c.1).max().unwrap_or(0);
    let best = cands
        .into_iter()
        .filter(|c| c.1 * 2 >= max_area)
        .min_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)).then(a.3.cmp(&b.3)))
        .map(|c| (c.0, c.1, c.3));
    best.map(|(w, _, _)| w)
        .ok_or_else(|| anyhow!("no visible window overlaps region {x},{y} {w}x{h}"))
}

/// The focused Hyprland window (`hyprctl activewindow -j`; `{}` when
/// nothing has focus).
pub fn focused_window() -> Result<HyprWindow> {
    let c = hyprctl_json("activewindow")?;
    window_from_json(&c).ok_or_else(|| anyhow!("no focused window"))
}

/// Intersect a global logical region with `win`, returning it in
/// window-local logical px, or None if they don't overlap.
pub fn window_local_rect(
    win: &HyprWindow,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
) -> Option<(u32, u32, u32, u32)> {
    let x0 = x.max(win.x);
    let y0 = y.max(win.y);
    let x1 = (x + w as i32).min(win.x + win.w);
    let y1 = (y + h as i32).min(win.y + win.h);
    (x1 > x0 && y1 > y0).then(|| {
        ((x0 - win.x) as u32, (y0 - win.y) as u32, (x1 - x0) as u32, (y1 - y0) as u32)
    })
}

struct ToplevelEntry {
    handle: ExtForeignToplevelHandleV1,
    identifier: Option<String>,
    done: bool,
    closed: bool,
}

/// One committed batch of session buffer constraints.
struct Constraints {
    w: u32,
    h: u32,
    formats: Vec<wl_shm::Format>,
}

#[derive(Default)]
struct State {
    shm: Option<WlShm>,
    toplevel_list: Option<ExtForeignToplevelListV1>,
    source_mgr: Option<ExtForeignToplevelImageCaptureSourceManagerV1>,
    capture_mgr: Option<ExtImageCopyCaptureManagerV1>,
    toplevels: Vec<ToplevelEntry>,
    /// Set once we've picked our toplevel; later arrivals are destroyed.
    list_stopped: bool,

    // Constraint events accumulate here until `done` commits them.
    pending_size: (u32, u32),
    pending_formats: Vec<wl_shm::Format>,
    constraints: Option<Constraints>,
    session_stopped: bool,

    /// Frame in flight; events from any other (destroyed) frame are ignored.
    current_frame: Option<ObjectId>,
    frame_ready: bool,
    frame_failed: Option<FailureReason>,
}

impl Dispatch<WlRegistry, ()> for State {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wayland_client::protocol::wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        use wayland_client::protocol::wl_registry::Event;
        if let Event::Global { name, interface, version } = event {
            match interface.as_str() {
                "wl_shm" => {
                    state.shm = Some(registry.bind::<WlShm, _, _>(name, version.min(1), qh, ()));
                }
                "ext_foreign_toplevel_list_v1" => {
                    state.toplevel_list = Some(registry.bind::<ExtForeignToplevelListV1, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    ));
                }
                "ext_foreign_toplevel_image_capture_source_manager_v1" => {
                    state.source_mgr = Some(
                        registry.bind::<ExtForeignToplevelImageCaptureSourceManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ),
                    );
                }
                "ext_image_copy_capture_manager_v1" => {
                    state.capture_mgr = Some(registry.bind::<ExtImageCopyCaptureManagerV1, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    ));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<WlShm, ()> for State {
    fn event(_: &mut Self, _: &WlShm, _: wl_shm::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}
impl Dispatch<WlShmPool, ()> for State {
    fn event(_: &mut Self, _: &WlShmPool, _: wayland_client::protocol::wl_shm_pool::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}
impl Dispatch<WlBuffer, ()> for State {
    fn event(_: &mut Self, _: &WlBuffer, _: wayland_client::protocol::wl_buffer::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}

impl Dispatch<ExtForeignToplevelListV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &ExtForeignToplevelListV1,
        event: ext_foreign_toplevel_list_v1::Event,
        _: &(),
        _: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let ext_foreign_toplevel_list_v1::Event::Toplevel { toplevel } = event {
            if state.list_stopped {
                // Raced our stop request; we'll never use it.
                toplevel.destroy();
            } else {
                state.toplevels.push(ToplevelEntry {
                    handle: toplevel,
                    identifier: None,
                    done: false,
                    closed: false,
                });
            }
        }
    }

    wayland_client::event_created_child!(State, ExtForeignToplevelListV1, [
        ext_foreign_toplevel_list_v1::EVT_TOPLEVEL_OPCODE => (ExtForeignToplevelHandleV1, ()),
    ]);
}

impl Dispatch<ExtForeignToplevelHandleV1, ()> for State {
    fn event(
        state: &mut Self,
        handle: &ExtForeignToplevelHandleV1,
        event: ext_foreign_toplevel_handle_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let id = handle.id();
        let Some(entry) = state.toplevels.iter_mut().find(|e| e.handle.id() == id) else {
            return;
        };
        use ext_foreign_toplevel_handle_v1::Event;
        match event {
            Event::Identifier { identifier } => entry.identifier = Some(identifier),
            Event::Done => entry.done = true,
            Event::Closed => entry.closed = true,
            _ => {} // title / app_id: deliberately not stored
        }
    }
}

impl Dispatch<ExtForeignToplevelImageCaptureSourceManagerV1, ()> for State {
    fn event(
        _: &mut Self,
        _: &ExtForeignToplevelImageCaptureSourceManagerV1,
        _: wayland_protocols::ext::image_capture_source::v1::client::ext_foreign_toplevel_image_capture_source_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {}
}

impl Dispatch<ExtImageCaptureSourceV1, ()> for State {
    fn event(
        _: &mut Self,
        _: &ExtImageCaptureSourceV1,
        _: wayland_protocols::ext::image_capture_source::v1::client::ext_image_capture_source_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {}
}

impl Dispatch<ExtImageCopyCaptureManagerV1, ()> for State {
    fn event(
        _: &mut Self,
        _: &ExtImageCopyCaptureManagerV1,
        _: wayland_protocols::ext::image_copy_capture::v1::client::ext_image_copy_capture_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {}
}

impl Dispatch<ExtImageCopyCaptureSessionV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &ExtImageCopyCaptureSessionV1,
        event: ext_image_copy_capture_session_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use ext_image_copy_capture_session_v1::Event;
        match event {
            Event::BufferSize { width, height } => state.pending_size = (width, height),
            Event::ShmFormat { format: WEnum::Value(f) } => state.pending_formats.push(f),
            Event::Done => {
                let (w, h) = std::mem::take(&mut state.pending_size);
                let formats = std::mem::take(&mut state.pending_formats);
                state.constraints = Some(Constraints { w, h, formats });
            }
            Event::Stopped => state.session_stopped = true,
            _ => {} // dmabuf constraints: we only use shm
        }
    }
}

impl Dispatch<ExtImageCopyCaptureFrameV1, ()> for State {
    fn event(
        state: &mut Self,
        frame: &ExtImageCopyCaptureFrameV1,
        event: ext_image_copy_capture_frame_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if state.current_frame.as_ref() != Some(&frame.id()) {
            return;
        }
        use ext_image_copy_capture_frame_v1::Event;
        match event {
            Event::Ready => state.frame_ready = true,
            Event::Failed { reason } => {
                state.frame_failed = Some(match reason {
                    WEnum::Value(r) => r,
                    WEnum::Unknown(_) => FailureReason::Unknown,
                });
            }
            // transform, presentation_time, damage: Hyprland reports full
            // damage every frame, so the crop hash is what detects change.
            _ => {}
        }
    }
}

pub enum FrameEvent {
    /// Crop pixels differ from the last reported crop (always the case for
    /// the first frame and after `update_local_rect`). Buffer px.
    Changed(RgbaImage),
    /// No crop change within `max_wait`, or `should_continue` went false.
    Unchanged,
    /// Session stopped (window closed) or the window was resized; re-pick
    /// and reopen.
    Stopped,
}

/// shm buffer the compositor copies frames into.
struct ShmBuffer {
    pool: WlShmPool,
    buffer: WlBuffer,
    mmap: memmap2::MmapMut,
    _fd: OwnedFd,
    w: u32,
    h: u32,
    fmt: wl_shm::Format,
}

impl ShmBuffer {
    fn destroy(self) {
        self.buffer.destroy();
        self.pool.destroy();
    }
}

/// Persistent capture session. Open once, then call `next_event()`
/// repeatedly; it requests frames at ≤ ~15 fps, hashes only the crop rows
/// straight from the shm buffer and decodes the crop only when it changed.
pub struct CaptureStream {
    conn: Connection,
    queue: EventQueue<State>,
    state: State,
    qh: QueueHandle<State>,
    capture_mgr: ExtImageCopyCaptureManagerV1,
    source_mgr: ExtForeignToplevelImageCaptureSourceManagerV1,
    list: ExtForeignToplevelListV1,
    shm: WlShm,
    source: ExtImageCaptureSourceV1,
    session: ExtImageCopyCaptureSessionV1,
    buf: Option<ShmBuffer>,
    frame: Option<ExtImageCopyCaptureFrameV1>,
    force_realloc: bool,
    need_full_damage: bool,
    constraint_failures: u32,
    next_request_at: Instant,
    last_return: Instant,
    /// Buffer px per window-logical px, per axis.
    scale_x: f32,
    scale_y: f32,
    local_rect: (u32, u32, u32, u32),
    last_hash: Option<u64>,
    /// Frames received / time spent hashing+decoding (for test-stream).
    frames_seen: u64,
    process_time: Duration,
}

impl CaptureStream {
    /// `local_rect` is in window-logical px; the window's logical size from
    /// `win` is used with the buffer size to compute `scale()`.
    pub fn open_with_window(win: &HyprWindow, local_rect: (u32, u32, u32, u32)) -> Result<Self> {
        let conn = Connection::connect_to_env()?;
        let mut queue: EventQueue<State> = conn.new_event_queue();
        let qh = queue.handle();
        let _registry = conn.display().get_registry(&qh, ());

        let mut state = State::default();
        // First roundtrip binds the globals; the second receives the
        // toplevel list's initial burst, sent right after the bind.
        queue.roundtrip(&mut state)?;
        queue.roundtrip(&mut state)?;

        let source_mgr = state.source_mgr.clone().ok_or_else(|| {
            anyhow!("compositor lacks ext_foreign_toplevel_image_capture_source_manager_v1")
        })?;
        let capture_mgr = state
            .capture_mgr
            .clone()
            .ok_or_else(|| anyhow!("compositor lacks ext_image_copy_capture_manager_v1"))?;
        let shm = state.shm.clone().ok_or_else(|| anyhow!("no wl_shm"))?;
        let list = state
            .toplevel_list
            .clone()
            .ok_or_else(|| anyhow!("compositor lacks ext_foreign_toplevel_list_v1"))?;

        // The list is complete by now; allow two more roundtrips for a
        // toplevel that was mid-map, then fail fast.
        let mut extra = 0;
        let handle = loop {
            let found = state.toplevels.iter().find(|t| {
                t.done && !t.closed && t.identifier.as_deref() == Some(win.identifier.as_str())
            });
            if let Some(t) = found {
                break t.handle.clone();
            }
            if extra == 2 {
                bail!("no matching toplevel (saw {} toplevels)", state.toplevels.len());
            }
            extra += 1;
            queue.roundtrip(&mut state)?;
        };

        let source = source_mgr.create_source(&handle, &qh, ());
        // Discovery done: stop new-toplevel events, drop the other handles.
        list.stop();
        state.list_stopped = true;
        state.toplevels.retain(|t| {
            let keep = t.handle.id() == handle.id();
            if !keep {
                t.handle.destroy();
            }
            keep
        });
        let session = capture_mgr.create_session(&source, Options::empty(), &qh, ());

        // From here on, Drop releases everything on the error paths.
        let mut stream = Self {
            conn,
            queue,
            state,
            qh,
            capture_mgr,
            source_mgr,
            list,
            shm,
            source,
            session,
            buf: None,
            frame: None,
            force_realloc: false,
            need_full_damage: true,
            constraint_failures: 0,
            next_request_at: Instant::now(),
            last_return: Instant::now(),
            scale_x: 1.0,
            scale_y: 1.0,
            local_rect,
            last_hash: None,
            frames_seen: 0,
            process_time: Duration::ZERO,
        };

        let deadline = Instant::now() + Duration::from_secs(3);
        while stream.state.constraints.is_none() {
            if stream.state.session_stopped {
                bail!("session stopped before constraints arrived");
            }
            let now = Instant::now();
            if now >= deadline {
                bail!("timed out waiting for session constraints");
            }
            pump(&mut stream.queue, &mut stream.state, (deadline - now).min(POLL_SLICE))?;
        }
        stream.ensure_buffer()?;

        let (bw, bh) = stream.buf.as_ref().map(|b| (b.w, b.h)).unwrap_or((0, 0));
        if win.w > 0 && win.h > 0 {
            stream.scale_x = bw as f32 / win.w as f32;
            stream.scale_y = bh as f32 / win.h as f32;
        }
        eprintln!(
            "translate: capture_toplevel: stream open buffer={bw}x{bh} scale={:.3}",
            stream.scale_x
        );
        Ok(stream)
    }

    /// Change the crop (window-logical px). The next frame reports Changed.
    #[allow(dead_code)] // contract API; the worker currently reopens instead
    pub fn update_local_rect(&mut self, local_rect: (u32, u32, u32, u32)) {
        if local_rect != self.local_rect {
            self.local_rect = local_rect;
            self.last_hash = None;
        }
    }

    /// Buffer px per window-logical px (x axis; y matches up to rounding).
    /// Fixed for the stream's lifetime.
    pub fn scale(&self) -> f32 {
        self.scale_x
    }

    /// Wait up to `max_wait` for the crop's pixels to change. Frames are
    /// requested at most every FRAME_INTERVAL; ones whose crop hashes the
    /// same as the last reported crop are skipped without decoding.
    pub fn next_event(
        &mut self,
        max_wait: Duration,
        should_continue: &dyn Fn() -> bool,
    ) -> Result<FrameEvent> {
        // A frame left in flight while the caller was busy may hold pixels
        // from long ago; drop it and ask for a fresh one.
        if self.frame.is_some() && self.last_return.elapsed() > FRAME_INTERVAL {
            self.drop_frame();
            self.need_full_damage = true;
            self.next_request_at = Instant::now();
        }
        let ev = self.wait_for_change(Instant::now() + max_wait, should_continue);
        self.last_return = Instant::now();
        ev
    }

    fn wait_for_change(
        &mut self,
        deadline: Instant,
        should_continue: &dyn Fn() -> bool,
    ) -> Result<FrameEvent> {
        loop {
            // A resize invalidates scale and local rect (and maybe the
            // window position): report Stopped so the caller re-picks.
            if self.size_changed() {
                self.drop_frame();
                return Ok(FrameEvent::Stopped);
            }
            // Only read the buffer after `ready`: until then the
            // compositor may be writing into it.
            if self.state.frame_ready {
                self.drop_frame();
                self.frames_seen += 1;
                self.constraint_failures = 0;
                let t0 = Instant::now();
                let changed = self.crop_if_changed();
                self.process_time += t0.elapsed();
                if let Some(img) = changed? {
                    return Ok(FrameEvent::Changed(img));
                }
            } else if let Some(reason) = self.state.frame_failed {
                self.drop_frame();
                self.need_full_damage = true;
                match reason {
                    FailureReason::BufferConstraints => {
                        // New constraints precede this; realloc and retry
                        // (still throttled).
                        self.constraint_failures += 1;
                        if self.constraint_failures > MAX_CONSTRAINT_RETRIES {
                            bail!("frame capture keeps failing on buffer constraints");
                        }
                        self.force_realloc = true;
                    }
                    FailureReason::Stopped => return Ok(FrameEvent::Stopped),
                    other => bail!("frame capture failed ({other:?})"),
                }
            }
            if self.state.session_stopped || self.state.toplevels.iter().any(|t| t.closed) {
                return Ok(FrameEvent::Stopped);
            }
            let now = Instant::now();
            if self.frame.is_none() && now >= self.next_request_at {
                self.ensure_buffer()?;
                self.request_frame()?;
                self.next_request_at = now + FRAME_INTERVAL;
            }
            if !should_continue() || now >= deadline {
                return Ok(FrameEvent::Unchanged);
            }
            let mut wake = deadline.min(now + POLL_SLICE);
            if self.frame.is_none() {
                wake = wake.min(self.next_request_at);
            }
            pump(&mut self.queue, &mut self.state, wake.saturating_duration_since(now))?;
        }
    }

    /// Committed constraints no longer match the allocated buffer's size.
    fn size_changed(&self) -> bool {
        match (&self.buf, &self.state.constraints) {
            (Some(b), Some(c)) => (b.w, b.h) != (c.w, c.h),
            _ => false,
        }
    }

    fn drop_frame(&mut self) {
        if let Some(f) = self.frame.take() {
            f.destroy();
        }
        self.state.current_frame = None;
        self.state.frame_ready = false;
        self.state.frame_failed = None;
    }

    /// (Re)allocate the shm buffer if the committed constraints no longer
    /// match it (or a frame failed on constraints). After open, size
    /// changes never get here: `wait_for_change` reports Stopped first.
    fn ensure_buffer(&mut self) -> Result<()> {
        let c = self
            .state
            .constraints
            .as_ref()
            .ok_or_else(|| anyhow!("no session constraints"))?;
        let fmt = pick_shm_format(&c.formats).ok_or_else(|| {
            anyhow!("no supported shm format among {} advertised", c.formats.len())
        })?;
        if c.w == 0 || c.h == 0 {
            bail!("session buffer_size unset");
        }
        let (w, h) = (c.w, c.h);
        let fits = self.buf.as_ref().is_some_and(|b| b.w == w && b.h == h && b.fmt == fmt);
        if fits && !self.force_realloc {
            return Ok(());
        }
        if let Some(old) = self.buf.take() {
            old.destroy();
            eprintln!("translate: capture_toplevel: buffer reallocated {w}x{h}");
        }
        let stride = w as usize * 4;
        let size = stride * h as usize;
        let (fd, mmap) = make_shm(size)?;
        let pool = self.shm.create_pool(fd.as_fd(), size as i32, &self.qh, ());
        let buffer = pool.create_buffer(0, w as i32, h as i32, stride as i32, fmt, &self.qh, ());
        self.buf = Some(ShmBuffer { pool, buffer, mmap, _fd: fd, w, h, fmt });
        self.force_realloc = false;
        self.need_full_damage = true;
        Ok(())
    }

    fn request_frame(&mut self) -> Result<()> {
        let buf = self.buf.as_ref().ok_or_else(|| anyhow!("no capture buffer"))?;
        let frame = self.session.create_frame(&self.qh, ());
        self.state.current_frame = Some(frame.id());
        self.state.frame_ready = false;
        self.state.frame_failed = None;
        frame.attach_buffer(&buf.buffer);
        // The buffer keeps the previous frame, so only a fresh buffer
        // needs full damage; the compositor adds its own damage on top.
        if self.need_full_damage {
            frame.damage_buffer(0, 0, buf.w as i32, buf.h as i32);
            self.need_full_damage = false;
        }
        frame.capture();
        self.frame = Some(frame);
        self.queue.flush()?;
        Ok(())
    }

    /// Crop rect in buffer px: round(local × scale), clamped to the buffer.
    fn crop_rect(&self, bw: u32, bh: u32) -> Option<(u32, u32, u32, u32)> {
        let (lx, ly, lw, lh) = self.local_rect;
        let px = |v: u32, s: f32, max: u32| ((v as f32 * s).round() as u32).min(max);
        let x0 = px(lx, self.scale_x, bw);
        let y0 = px(ly, self.scale_y, bh);
        let x1 = px(lx.saturating_add(lw), self.scale_x, bw);
        let y1 = px(ly.saturating_add(lh), self.scale_y, bh);
        (x1 > x0 && y1 > y0).then(|| (x0, y0, x1 - x0, y1 - y0))
    }

    /// Hash the crop rows in place; decode them only if the hash moved.
    fn crop_if_changed(&mut self) -> Result<Option<RgbaImage>> {
        let buf = self.buf.as_ref().ok_or_else(|| anyhow!("frame ready without buffer"))?;
        let (cx, cy, cw, ch) = self
            .crop_rect(buf.w, buf.h)
            .ok_or_else(|| anyhow!("local_rect doesn't overlap toplevel buffer"))?;
        let stride = buf.w as usize * 4;
        let row_len = cw as usize * 4;
        let mut hasher = Xxh3::new();
        hasher.update(&cw.to_le_bytes());
        hasher.update(&ch.to_le_bytes());
        for r in cy as usize..(cy + ch) as usize {
            let start = r * stride + cx as usize * 4;
            hasher.update(&buf.mmap[start..start + row_len]);
        }
        let hash = hasher.digest();
        if self.last_hash == Some(hash) {
            return Ok(None);
        }
        let img = decode_rect(&buf.mmap, stride, (cx, cy, cw, ch), buf.fmt, false)?;
        self.last_hash = Some(hash);
        Ok(Some(img))
    }
}

impl Drop for CaptureStream {
    fn drop(&mut self) {
        self.drop_frame();
        if let Some(b) = self.buf.take() {
            b.destroy();
        }
        self.session.destroy();
        self.source.destroy();
        for t in self.state.toplevels.drain(..) {
            t.handle.destroy();
        }
        self.list.destroy();
        self.source_mgr.destroy();
        self.capture_mgr.destroy();
        let _ = self.conn.flush();
    }
}

/// `translate test-stream X,Y WxH [seconds]`: pick the window under a
/// global logical region, stream it and print one line per event. Prints
/// geometry, sizes, timings and hashes only.
pub fn debug_stream_cli(args: &[String]) -> Result<()> {
    const USAGE: &str = "usage: translate test-stream X,Y WxH [seconds]";
    let args: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .skip_while(|a| *a == "test-stream")
        .collect();
    let [pos, size, rest @ ..] = args.as_slice() else { bail!(USAGE) };
    let pair = |s: &str, sep: &[char]| -> Option<(String, String)> {
        let (a, b) = s.split_once(sep)?;
        Some((a.trim().to_string(), b.trim().to_string()))
    };
    let (gx, gy) = pair(pos, &[','])
        .and_then(|(a, b)| Some((a.parse::<i32>().ok()?, b.parse::<i32>().ok()?)))
        .ok_or_else(|| anyhow!(USAGE))?;
    let (gw, gh) = pair(size, &['x', 'X'])
        .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
        .ok_or_else(|| anyhow!(USAGE))?;
    let secs: f64 = match rest.first() {
        Some(s) => s
            .parse()
            .ok()
            .filter(|v: &f64| v.is_finite() && *v > 0.0)
            .ok_or_else(|| anyhow!(USAGE))?,
        None => 10.0,
    };

    let win = pick_window_for_region(gx, gy, gw, gh)?;
    let local = window_local_rect(&win, gx, gy, gw, gh)
        .ok_or_else(|| anyhow!("region doesn't overlap the picked window"))?;
    println!(
        "window @ {},{} {}x{}; local rect {},{} {}x{}",
        win.x, win.y, win.w, win.h, local.0, local.1, local.2, local.3
    );
    let t_open = Instant::now();
    let mut stream = CaptureStream::open_with_window(&win, local)?;
    println!(
        "open {:.1} ms; scale {:.3}",
        t_open.elapsed().as_secs_f64() * 1e3,
        stream.scale()
    );

    let start = Instant::now();
    let end = start + Duration::from_secs_f64(secs);
    let mut last = start;
    let mut last_frames = 0;
    let (mut changed, mut unchanged) = (0u32, 0u32);
    loop {
        let ev = stream.next_event(Duration::from_secs(1), &|| Instant::now() < end)?;
        let now = Instant::now();
        let dt = (now - last).as_secs_f64() * 1e3;
        let frames = stream.frames_seen - last_frames;
        last = now;
        last_frames = stream.frames_seen;
        match ev {
            FrameEvent::Changed(img) => {
                changed += 1;
                let hash = xxhash_rust::xxh3::xxh3_64(img.as_raw());
                println!(
                    "changed   crop={}x{} dt={dt:.1}ms frames={frames} hash={hash:016x}",
                    img.width(),
                    img.height()
                );
            }
            FrameEvent::Unchanged => {
                unchanged += 1;
                println!("unchanged dt={dt:.1}ms frames={frames}");
            }
            FrameEvent::Stopped => {
                println!("stopped   dt={dt:.1}ms (window closed or resized)");
                break;
            }
        }
        if now >= end {
            break;
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let frames = stream.frames_seen;
    println!(
        "{changed} changed, {unchanged} unchanged; {frames} frames in {elapsed:.1}s \
         ({:.1} fps), {:.3} ms/frame hash+decode",
        frames as f64 / elapsed,
        stream.process_time.as_secs_f64() * 1e3 / frames.max(1) as f64
    );
    Ok(())
}
