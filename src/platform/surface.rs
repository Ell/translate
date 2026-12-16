// The overlay's window, as far as the OS is concerned: what kind of surface
// it is, and the calls overlay.rs makes on it by its raw handle (the X
// window id or the HWND, from `iced::window::raw_id`). overlay.rs calls
// these instead of a backend directly. Rects are (x, y, w, h) in window px.

/// What the overlay is drawn on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A Wayland layer surface (iced_layershell).
    #[cfg_attr(windows, allow(dead_code))]
    Layer,
    /// A plain top-level window (X11 override-redirect, Win32).
    Window,
}

/// The overlay surface this session's backend needs.
#[cfg(unix)]
pub fn kind() -> Kind {
    if super::get().name() == "x11" { Kind::Window } else { Kind::Layer }
}

#[cfg(windows)]
pub fn kind() -> Kind {
    Kind::Window
}

/// Show only `visible` of the window and let only `input` take the
/// pointer. Empty `visible` = nothing of the window shows.
#[cfg(unix)]
pub fn set_shape(raw: u64, visible: &[(i32, i32, i32, i32)], input: &[(i32, i32, i32, i32)]) {
    super::x11::set_shape(raw as u32, visible, input);
}

/// Put the window back on top of the stack.
#[cfg(unix)]
pub fn raise(raw: u64) {
    super::x11::raise(raw as u32);
}

/// The pointer in screen px.
#[cfg(unix)]
pub fn pointer() -> Option<(i32, i32)> {
    super::x11::pointer()
}

#[cfg(windows)]
pub use super::win32::surface::{dpi_scale, place, pointer, prepare, raise, set_shape};
