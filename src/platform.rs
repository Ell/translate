// What the overlay asks the window manager / compositor: which windows
// and monitors exist, which window has focus, and when either changes.
// Everything compositor-specific sits behind `Platform`; the rest of the
// crate only sees the types here.
//
// Backends: Hyprland (hyprctl + its event socket). Screen capture and the
// overlay surface itself are Wayland protocols (capture*.rs, overlay.rs)
// and are not part of this interface.

mod hyprland;

use anyhow::Result;

/// A client window in global logical coords. `identifier` is the handle
/// the capture backend opens it by (on Wayland: the ext-foreign-toplevel
/// identifier); `class` and `initial_title` only key the per-game dub
/// cast. Never log any of them (no Debug derive on purpose).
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

/// All methods block (a backend may spawn a process or wait on a socket):
/// call them from helper threads, never the UI thread.
pub trait Platform: Send + Sync {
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
}

/// The backend for this session. Only Hyprland exists so far: elsewhere
/// its queries fail (callers already treat that as "unknown") and `watch`
/// returns at once. Session detection goes here with the second backend.
pub fn get() -> &'static dyn Platform {
    &hyprland::Hyprland
}
