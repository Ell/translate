// Twin of overlay/layer.rs where there is no layer shell (Windows): the
// overlay is always a plain window there, so none of these is reached.

use super::{Message, OverlayMode};
use crate::platform::Output;
use iced::Task;
use iced::window::Id as WindowId;

pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
    Ok(())
}

pub(super) fn size_change(_id: WindowId, _size: (u32, u32)) -> Task<Message> {
    Task::none()
}

pub(super) fn margin_change(_id: WindowId, _margin: (i32, i32, i32, i32)) -> Task<Message> {
    Task::none()
}

pub(super) fn click_through(_id: WindowId) -> Task<Message> {
    Task::none()
}

pub(super) fn new_surface(_id: WindowId, _size: (u32, u32), _margin: (i32, i32, i32, i32), _output: Option<&Output>) -> Task<Message> {
    Task::none()
}

pub(super) fn remove(_id: WindowId) -> Task<Message> {
    Task::none()
}

pub(super) fn input_region(_id: WindowId, _mode: OverlayMode, _w: i32, _h: i32, _boxes: Vec<(i32, i32, i32, i32)>) -> Task<Message> {
    Task::none()
}
