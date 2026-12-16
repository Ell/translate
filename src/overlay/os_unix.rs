// The windowed overlay (X11) where it differs from Windows. Twin of
// overlay/os_win32.rs. The code here is what overlay.rs did inline before.

use super::{App, Message, NAMESPACE};
use crate::config;
use iced::window::Id as WindowId;
use iced::{Point, Subscription, Task};

/// The windowed daemon (X11).
pub(super) fn run_windowed() -> iced::Result {
    iced::daemon(App::new, App::update, App::view)
        .title(|_: &App, _| NAMESPACE.to_string())
        .style(App::style)
        .subscription(App::subscription)
        .run()
}

/// Window events overlay.rs needs beyond the mouse. None here.
pub(super) fn window_events() -> Subscription<Message> {
    Subscription::none()
}

/// Global hotkeys are a Windows thing (Hyprland binds call the CLI).
pub(super) fn apply_hotkeys(_hotkeys: &config::Hotkeys) {}

/// Fields only Windows adds to the status JSON. None here.
pub(super) fn extend_status(_status: &mut serde_json::Value) {}

impl App {
    /// The window `id` is known by its raw handle now. The shape is
    /// applied by `update` next.
    pub(super) fn window_ready(&mut self, _id: WindowId, _raw: u64) -> Task<Message> {
        Task::none()
    }

    /// Apply the current size and/or position to window `id`.
    pub(super) fn place_window(&self, id: WindowId, size: bool, position: bool) -> Task<Message> {
        let mut tasks: Vec<Task<Message>> = Vec::new();
        let (gx, gy, gw, gh) = self.global_rect();
        if size {
            tasks.push(iced::window::resize(id, iced::Size::new(gw as f32, gh as f32)));
        }
        if position {
            tasks.push(iced::window::move_to(id, Point::new(gx as f32, gy as f32)));
        }
        Task::batch(tasks)
    }

    /// Window `id` moved to a monitor with another scale. Not reached here
    /// (WINIT_X11_SCALE_FACTOR=1).
    pub(super) fn rescaled(&mut self, _id: WindowId, _scale: f32) -> Task<Message> {
        Task::none()
    }
}
