// What the overlay asks the window manager / compositor: which windows
// and monitors exist, which window has focus, when either changes, and
// the pixels of a window or screen region. Everything compositor-specific
// sits behind `Platform`; the rest of the crate only sees the types here.
//
// Backends: Hyprland (hyprctl + its event socket), Sway (its IPC socket),
// any other wlroots-style compositor (no window list), all three with the
// Wayland capture protocols for pixels; and X11 (EWMH, RandR, Composite;
// any window manager, or XWayland inside a Wayland session). `choose`
// says which one a session gets. On Windows there is one backend, Win32.
// The overlay surface is overlay.rs's: layer-shell, or a plain window it
// drives through `surface`.

#[cfg(unix)]
mod hyprland;
pub mod surface;
#[cfg(unix)]
mod sway;
#[cfg(unix)]
mod wayland;
#[cfg(windows)]
pub mod win32;
#[cfg(unix)]
pub mod x11;

use anyhow::{Result, anyhow, bail};
use image::RgbaImage;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Quiet time after a monitor event before reporting it (events come in
/// bursts, and the backend's queries should reflect them by then).
const MONITOR_SETTLE: Duration = Duration::from_millis(300);
/// Debounce for focus changes (alt-tab passes through windows).
const FOCUS_SETTLE: Duration = Duration::from_millis(150);
/// How often a watcher wakes to check its deadlines.
const EVENT_TICK: Duration = Duration::from_millis(50);

/// A client window in global logical coords. `identifier` is the handle
/// the backend's capture opens it by (Wayland: the ext-foreign-toplevel
/// identifier; X11: the window id); `class` and `initial_title` only key
/// the per-game dub cast. Never log any of them (no Debug derive on
/// purpose).
#[derive(Clone)]
pub struct Window {
    pub identifier: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub class: String,
    pub initial_title: String,
}

impl Window {
    /// Intersect a global logical region with this window, returning it
    /// in window-local logical px, or None if they don't overlap.
    pub fn local_rect(&self, x: i32, y: i32, w: u32, h: u32) -> Option<(u32, u32, u32, u32)> {
        let x0 = x.max(self.x);
        let y0 = y.max(self.y);
        let x1 = (x + w as i32).min(self.x + self.w);
        let y1 = (y + h as i32).min(self.y + self.h);
        (x1 > x0 && y1 > y0).then(|| {
            ((x0 - self.x) as u32, (y0 - self.y) as u32, (x1 - x0) as u32, (y1 - y0) as u32)
        })
    }
}

/// An enabled monitor in global logical coords.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub focused: bool,
}

/// Something changed; the listener re-queries what it needs. Carries no
/// window data, so there is nothing in an event to leak.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// A monitor was added or removed, or the list may be stale.
    OutputsChanged,
    /// Focus settled on a (possibly different) window.
    FocusChanged,
}

pub enum FrameEvent {
    /// Crop pixels differ from the last reported crop (always the case for
    /// the first frame). Buffer px.
    Changed(RgbaImage),
    /// No crop change within `max_wait`, or `should_continue` went false.
    Unchanged,
    /// Session stopped (window closed) or the window was resized; re-pick
    /// and reopen.
    Stopped,
}

/// A persistent capture of one window, cropped to a window-local rect.
/// Open once, then call `next_event()` repeatedly.
pub trait FrameStream {
    /// Wait up to `max_wait` for the crop's pixels to change; frames whose
    /// crop equals the last reported one are skipped.
    fn next_event(&mut self, max_wait: Duration, should_continue: &dyn Fn() -> bool) -> Result<FrameEvent>;

    /// Buffer px per window-logical px. Fixed for the stream's lifetime.
    fn scale(&self) -> f32;

    /// Frames received and time spent hashing + decoding (test-stream).
    fn stats(&self) -> (u64, Duration);
}

/// All methods block (a backend may spawn a process or wait on a socket):
/// call them from helper threads, never the UI thread.
pub trait Platform: Send + Sync {
    /// For logs and the dev tools.
    fn name(&self) -> &'static str;

    /// The on-screen window the user sees in the global logical region
    /// `(x, y, w, h)`: visible, topmost, largest overlap.
    fn window_for_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<Window>;

    /// The window with keyboard focus; an error when nothing has it.
    fn focused_window(&self) -> Result<Window>;

    /// Enabled monitors.
    fn outputs(&self) -> Result<Vec<Output>>;

    /// Names of the monitors showing one of this process's overlay
    /// surfaces (layer-shell `namespace`).
    fn overlay_outputs(&self, namespace: &str) -> Result<Vec<String>>;

    /// Deliver events to `sink` on the calling thread until it returns
    /// false. Returns at once where the backend has nothing to watch.
    /// Bursts are debounced; while the event source is unavailable,
    /// `OutputsChanged` ticks at a slow poll instead.
    fn watch(&self, sink: &mut dyn FnMut(Event) -> bool);

    /// Stream `win`'s own pixels (never the overlay drawn above it),
    /// cropped to `local_rect` in window-logical px.
    fn open_stream(&self, win: &Window, local_rect: (u32, u32, u32, u32)) -> Result<Box<dyn FrameStream>>;

    /// One shot of the composited screen in a global logical region; the
    /// fallback when a window can't be streamed. Buffer px.
    fn capture_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<RgbaImage>;

    /// Let the user drag out a screen region. Returns it as `X,Y WxH` in
    /// global logical px (what `set-region` takes), or None if cancelled.
    fn select_region(&self) -> Result<Option<String>>;

    /// Put `text` on the clipboard, marked sensitive so clipboard managers
    /// don't keep it. The text never goes through argv or into an error.
    fn copy_sensitive(&self, text: &str) -> Result<()>;
}

/// The backends, by the name `TRANSLATE_BACKEND` and the logs use.
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Hyprland,
    Sway,
    Wayland,
    X11,
}

#[cfg(unix)]
impl Backend {
    fn parse(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "hyprland" => Self::Hyprland,
            "sway" => Self::Sway,
            "wayland" | "wlroots" => Self::Wayland,
            "x11" | "xwayland" => Self::X11,
            _ => return None,
        })
    }
}

/// What the generic backend needs from a Wayland compositor: a layer
/// surface to draw on and screencopy to read the screen. (Per-window
/// capture alone is no use without knowing where the windows are.)
#[cfg(unix)]
fn can_overlay(interfaces: &[String]) -> bool {
    let has = |name: &str| interfaces.iter().any(|i| i == name);
    has("zwlr_layer_shell_v1") && has("zwlr_screencopy_manager_v1")
}

/// Pick the backend for a session from its environment. `interfaces` is
/// asked (at most once) for the Wayland compositor's protocol list. The
/// second value is a note worth logging, if any.
///
/// `TRANSLATE_BACKEND` overrides everything. Otherwise: Hyprland and Sway
/// by their own env vars; X11 without a Wayland display; on Wayland, any
/// compositor with layer-shell and screencopy; and on one without them
/// (GNOME, KDE, COSMIC), X11 through XWayland when there is an X
/// display, which works for games that are X11 clients themselves.
#[cfg(unix)]
fn choose(
    env: &dyn Fn(&str) -> Option<String>,
    interfaces: &dyn Fn() -> Option<Vec<String>>,
) -> (Backend, Option<String>) {
    let set = |key: &str| env(key).is_some_and(|v| !v.is_empty());
    let mut note = None;
    if let Some(name) = env("TRANSLATE_BACKEND").filter(|v| !v.is_empty()) {
        match Backend::parse(&name) {
            Some(backend) => return (backend, None),
            None => note = Some("TRANSLATE_BACKEND is not one of hyprland, sway, wayland, x11; ignoring it".to_string()),
        }
    }
    let backend = if set("HYPRLAND_INSTANCE_SIGNATURE") {
        Backend::Hyprland
    } else if !set("WAYLAND_DISPLAY") {
        if set("DISPLAY") { Backend::X11 } else { Backend::Wayland }
    } else if set("SWAYSOCK") {
        Backend::Sway
    } else {
        match interfaces() {
            Some(list) if !can_overlay(&list) && set("DISPLAY") => {
                note.get_or_insert_with(|| {
                    "this compositor has no layer-shell or no screencopy protocol; using X11 through XWayland \
                     (only X11 game windows can be captured)"
                        .to_string()
                });
                Backend::X11
            }
            _ => Backend::Wayland,
        }
    };
    (backend, note)
}

/// The backend for this session (see `choose`). The first call decides.
#[cfg(unix)]
pub fn get() -> &'static dyn Platform {
    static PLATFORM: OnceLock<Box<dyn Platform>> = OnceLock::new();
    PLATFORM
        .get_or_init(|| {
            let env = |key: &str| std::env::var(key).ok();
            let (backend, note) = choose(&env, &|| wayland::interfaces().ok());
            if let Some(note) = note {
                eprintln!("translate: {note}");
            }
            match backend {
                Backend::Hyprland => Box::new(hyprland::Hyprland) as Box<dyn Platform>,
                Backend::Sway => Box::new(sway::Sway::new()),
                Backend::Wayland => Box::new(wayland::Wayland),
                Backend::X11 => Box::new(x11::X11::new()),
            }
        })
        .as_ref()
}

/// The backend for this session.
#[cfg(windows)]
pub fn get() -> &'static dyn Platform {
    static PLATFORM: OnceLock<Box<dyn Platform>> = OnceLock::new();
    PLATFORM.get_or_init(|| Box::new(win32::Win32::new())).as_ref()
}

/// Index of the window the user sees, given each candidate's overlap with
/// the region in stacking order (bottom to top): the topmost one covering
/// at least half as much as the best.
pub(crate) fn pick_topmost(areas: &[i64]) -> Option<usize> {
    let max = areas.iter().copied().max().filter(|&a| a > 0)?;
    areas.iter().rposition(|&a| a * 2 >= max)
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

    let win = get().window_for_region(gx, gy, gw, gh)?;
    let local = win
        .local_rect(gx, gy, gw, gh)
        .ok_or_else(|| anyhow!("region doesn't overlap the picked window"))?;
    println!(
        "window @ {},{} {}x{}; local rect {},{} {}x{}",
        win.x, win.y, win.w, win.h, local.0, local.1, local.2, local.3
    );
    let t_open = Instant::now();
    let mut stream = get().open_stream(&win, local)?;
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
        let frames = stream.stats().0 - last_frames;
        last = now;
        last_frames = stream.stats().0;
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
    let (frames, process_time) = stream.stats();
    println!(
        "{changed} changed, {unchanged} unchanged; {frames} frames in {elapsed:.1}s \
         ({:.1} fps), {:.3} ms/frame hash+decode",
        frames as f64 / elapsed,
        process_time.as_secs_f64() * 1e3 / frames.max(1) as f64
    );
    Ok(())
}

/// `translate test-platform [--at X,Y] [--shot X,Y WxH] [--watch SECONDS]`:
/// what the backend reports. Prints the backend name, monitors, and the
/// geometry of the focused window (and of the window under X,Y); with
/// --shot, the size and hash of a screen-region capture; with --watch, one
/// line per event. No classes, titles, ids or pixels.
pub fn debug_platform_cli(args: &[String]) -> Result<()> {
    const USAGE: &str = "usage: translate test-platform [--at X,Y] [--shot X,Y WxH] [--watch SECONDS]";
    let mut at: Option<(i32, i32)> = None;
    let mut shot: Option<(i32, i32, u32, u32)> = None;
    let mut watch: Option<f64> = None;
    let mut rest = args.iter().map(String::as_str).skip_while(|a| *a == "test-platform");
    while let Some(a) = rest.next() {
        match a {
            "--at" => {
                let (x, y) = rest.next().and_then(|v| v.split_once(',')).ok_or_else(|| anyhow!(USAGE))?;
                at = Some((x.trim().parse().map_err(|_| anyhow!(USAGE))?, y.trim().parse().map_err(|_| anyhow!(USAGE))?));
            }
            "--shot" => {
                let (x, y) = rest.next().and_then(|v| v.split_once(',')).ok_or_else(|| anyhow!(USAGE))?;
                let (w, h) = rest.next().and_then(|v| v.split_once(['x', 'X'])).ok_or_else(|| anyhow!(USAGE))?;
                let int = |v: &str| v.trim().parse::<i32>().map_err(|_| anyhow!(USAGE));
                let size = |v: &str| v.trim().parse::<u32>().map_err(|_| anyhow!(USAGE));
                shot = Some((int(x)?, int(y)?, size(w)?, size(h)?));
            }
            "--watch" => {
                let secs: f64 = rest.next().and_then(|v| v.parse().ok()).ok_or_else(|| anyhow!(USAGE))?;
                if !secs.is_finite() || secs <= 0.0 {
                    bail!(USAGE);
                }
                watch = Some(secs);
            }
            _ => bail!(USAGE),
        }
    }
    let p = get();
    println!("backend {}", p.name());
    match p.outputs() {
        Ok(list) => {
            for o in list {
                let focused = if o.focused { " focused" } else { "" };
                println!("output {} @ {},{} {}x{}{focused}", o.name, o.x, o.y, o.w, o.h);
            }
        }
        Err(e) => println!("outputs: error: {e:#}"),
    }
    let geometry = |w: &Window| format!("@ {},{} {}x{}", w.x, w.y, w.w, w.h);
    match p.focused_window() {
        Ok(w) => println!("focused window {}", geometry(&w)),
        Err(e) => println!("focused window: {e:#}"),
    }
    if let Some((x, y)) = at {
        match p.window_for_region(x, y, 1, 1) {
            Ok(w) => println!("window under {x},{y} {}", geometry(&w)),
            Err(e) => println!("window under {x},{y}: {e:#}"),
        }
    }
    if let Some((x, y, w, h)) = shot {
        match p.capture_region(x, y, w, h) {
            Ok(img) => {
                let hash = xxhash_rust::xxh3::xxh3_64(img.as_raw());
                println!("shot {x},{y} {w}x{h}: {}x{} hash={hash:016x}", img.width(), img.height());
            }
            Err(e) => println!("shot {x},{y} {w}x{h}: {e:#}"),
        }
    }
    if let Some(secs) = watch {
        let start = Instant::now();
        let end = start + Duration::from_secs_f64(secs);
        // The sink only runs when an event arrives, so the deadline is
        // enforced from a second thread.
        let (tx, rx) = std::sync::mpsc::channel::<Event>();
        std::thread::spawn(move || {
            get().watch(&mut |event| tx.send(event).is_ok());
        });
        loop {
            let now = Instant::now();
            if now >= end {
                break;
            }
            match rx.recv_timeout(end - now) {
                Ok(event) => println!("{:7.2}s {event:?}", start.elapsed().as_secs_f64()),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    println!("watch ended (nothing to watch on this backend)");
                    break;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn the_session_environment_picks_the_backend() {
        let wlroots = || Some(vec!["zwlr_layer_shell_v1".to_string(), "zwlr_screencopy_manager_v1".to_string()]);
        let gnome = || Some(vec!["wl_compositor".to_string(), "xdg_wm_base".to_string()]);
        let kde = || Some(vec!["zwlr_layer_shell_v1".to_string(), "ext_data_control_manager_v1".to_string()]);
        let pick = |vars: &[(&str, &str)], interfaces: &dyn Fn() -> Option<Vec<String>>| {
            let env = |key: &str| vars.iter().find(|(k, _)| *k == key).map(|(_, v)| v.to_string());
            choose(&env, interfaces).0
        };
        const W: (&str, &str) = ("WAYLAND_DISPLAY", "wayland-1");
        const X: (&str, &str) = ("DISPLAY", ":0");
        // Plain X11 session.
        assert_eq!(pick(&[X], &|| None), Backend::X11);
        // Hyprland and Sway by their own variables, XWayland or not.
        assert_eq!(pick(&[W, X, ("HYPRLAND_INSTANCE_SIGNATURE", "abc")], &wlroots), Backend::Hyprland);
        assert_eq!(pick(&[W, X, ("SWAYSOCK", "/run/sway.sock")], &wlroots), Backend::Sway);
        // Another wlroots-style compositor.
        assert_eq!(pick(&[W, X], &wlroots), Backend::Wayland);
        // No layer-shell / capture: X11 through XWayland, if there is one.
        assert_eq!(pick(&[W, X], &gnome), Backend::X11);
        assert_eq!(pick(&[W, X], &kde), Backend::X11);
        assert_eq!(pick(&[W], &gnome), Backend::Wayland);
        // Can't ask the compositor: assume it can.
        assert_eq!(pick(&[W, X], &|| None), Backend::Wayland);
        // The override wins; a typo doesn't.
        assert_eq!(pick(&[W, X, ("HYPRLAND_INSTANCE_SIGNATURE", "abc"), ("TRANSLATE_BACKEND", "x11")], &wlroots), Backend::X11);
        assert_eq!(pick(&[X, ("TRANSLATE_BACKEND", "Wayland")], &|| None), Backend::Wayland);
        assert_eq!(pick(&[X, ("TRANSLATE_BACKEND", "kde")], &|| None), Backend::X11);
        let env = |key: &str| (key == "TRANSLATE_BACKEND").then(|| "kde".to_string());
        assert!(choose(&env, &|| None).1.is_some());
    }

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
    fn local_rect_clips_to_the_window() {
        let win = Window {
            identifier: String::new(),
            x: 100,
            y: 50,
            w: 800,
            h: 600,
            class: String::new(),
            initial_title: String::new(),
        };
        assert_eq!(win.local_rect(100, 50, 800, 600), Some((0, 0, 800, 600)));
        assert_eq!(win.local_rect(0, 0, 300, 200), Some((0, 0, 200, 150)));
        assert_eq!(win.local_rect(850, 600, 500, 500), Some((750, 550, 50, 50)));
        assert_eq!(win.local_rect(900, 0, 10, 10), None);
        assert_eq!(win.local_rect(0, 0, 100, 50), None);
    }
}
