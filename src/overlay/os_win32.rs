// The windowed overlay on Windows where it differs from X11. Twin of
// overlay/os_unix.rs.
//
// One space for everything: physical px of the virtual desktop. The
// process is per-monitor DPI aware, and iced's scale factor is the inverse
// of the window's monitor scale, so iced's logical px are physical px too
// (as WINIT_X11_SCALE_FACTOR=1 does on X11). The window is moved and sized
// with SetWindowPos in physical px, never through winit's logical px.

use super::{App, Message, NAMESPACE};
use crate::{config, hotkeys};
use crate::platform::surface;
use iced::window::Id as WindowId;
use iced::{Event, Subscription, Task};
use std::sync::atomic::{AtomicU32, Ordering};

/// The overlay window's monitor scale (1.0 at 96 DPI), as f32 bits. One
/// overlay window at a time, so one value.
static DPI: AtomicU32 = AtomicU32::new(0x3f80_0000); // 1.0

fn dpi() -> f32 {
    f32::from_bits(DPI.load(Ordering::Relaxed))
}

fn set_dpi(scale: f32) {
    if scale.is_finite() && scale > 0.0 {
        DPI.store(scale.to_bits(), Ordering::Relaxed);
    }
}

/// The windowed daemon. It draws with tiny-skia unless ICED_BACKEND says
/// otherwise: GDI presentation is what window regions and layered windows
/// are made for, and it keeps the overlay off the GPU the game uses.
pub(super) fn run_windowed() -> iced::Result {
    if std::env::var_os("ICED_BACKEND").is_none() {
        // SAFETY: Windows guards its environment block with a lock, so a
        // concurrent read elsewhere sees the old or the new value. The
        // marker tells launched windows (settings) to drop our default.
        unsafe {
            std::env::set_var("ICED_BACKEND", "tiny-skia");
            std::env::set_var(super::RENDERER_DEFAULTED, "1");
        }
    }
    iced::daemon(App::new, App::update, App::view)
        .title(|_: &App, _| NAMESPACE.to_string())
        .style(App::style)
        .subscription(App::subscription)
        .scale_factor(|_: &App, _| 1.0 / dpi())
        .run()
}

/// Monitor scale changes of a window, as `IcedEvent`s.
pub(super) fn window_events() -> Subscription<Message> {
    iced::event::listen_with(|event, _status, id| {
        matches!(event, Event::Window(iced::window::Event::Rescaled(_))).then_some(Message::IcedEvent(id, event))
    })
}

/// Register the global hotkeys of `hotkeys`. Problems are counted only.
pub(super) fn apply_hotkeys(hotkeys: &config::Hotkeys) {
    let (binds, problems) = hotkeys::binds(hotkeys);
    if !problems.is_empty() {
        eprintln!("translate: {} hotkey entries could not be read", problems.len());
    }
    hotkeys::apply(binds);
}

/// The combos the system refused (taken by another program), for
/// `status --json` and the settings window.
pub(super) fn extend_status(status: &mut serde_json::Value) {
    status["hotkeys_failed"] = serde_json::json!(hotkeys::failed());
}

impl App {
    /// The window `id` is known by its HWND now: put it where it belongs,
    /// then subclass and show it on the UI thread. The shape is applied by
    /// `update` before that runs, so only the shape ever shows.
    pub(super) fn window_ready(&mut self, id: WindowId, raw: u64) -> Task<Message> {
        self.place_raw(raw);
        // After the move: the scale of the monitor it is on now.
        set_dpi(surface::dpi_scale(raw));
        iced::window::run(id, move |_| surface::prepare(raw)).discard()
    }

    /// Apply the current geometry to window `id` (both, always: one call).
    pub(super) fn place_window(&self, _id: WindowId, _size: bool, _position: bool) -> Task<Message> {
        if let Some(raw) = self.xid {
            self.place_raw(raw);
        }
        Task::none()
    }

    /// Window `id` moved to a monitor with another scale. winit has
    /// resized it for the new scale by then: size it back.
    pub(super) fn rescaled(&mut self, id: WindowId, scale: f32) -> Task<Message> {
        if Some(id) == self.surface {
            set_dpi(scale);
            if let Some(raw) = self.xid {
                self.place_raw(raw);
            }
        }
        Task::none()
    }

    fn place_raw(&self, raw: u64) {
        let (gx, gy, gw, gh) = self.global_rect();
        surface::place(raw, gx, gy, gw as i32, gh as i32);
    }
}
