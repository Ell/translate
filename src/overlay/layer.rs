// The layer-shell (Wayland) side of the overlay: the iced_layershell
// daemon and the actions it takes as messages. Windows has no layer
// shell; overlay/no_layer.rs is the twin there.

use super::{App, Message, NAMESPACE, OverlayMode, cfg};
use crate::platform::Output;
use iced::Task;
use iced::window::Id as WindowId;
use iced_layershell::actions::ActionCallback;
use iced_layershell::daemon;
use iced_layershell::reexport::{Anchor, KeyboardInteractivity, Layer, NewLayerShellSettings, OutputOption};
use iced_layershell::settings::{LayerShellSettings, StartMode};

pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
    daemon(App::new, namespace, App::update, App::view)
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

fn namespace() -> String {
    String::from(NAMESPACE)
}

pub(super) fn size_change(id: WindowId, size: (u32, u32)) -> Task<Message> {
    Task::done(Message::SizeChange { id, size })
}

/// (top, right, bottom, left) from the output's edges.
pub(super) fn margin_change(id: WindowId, margin: (i32, i32, i32, i32)) -> Task<Message> {
    Task::done(Message::MarginChange { id, margin })
}

/// An empty input region: surface `id` stops taking the pointer.
pub(super) fn click_through(id: WindowId) -> Task<Message> {
    Task::done(Message::SetInputRegion {
        id,
        callback: ActionCallback::new(|_| {}),
    })
}

/// Open layer surface `id` on `output`.
pub(super) fn new_surface(id: WindowId, size: (u32, u32), margin: (i32, i32, i32, i32), output: Option<&Output>) -> Task<Message> {
    let settings = NewLayerShellSettings {
        size: Some(size),
        layer: Layer::Overlay,
        anchor: Anchor::Top | Anchor::Left,
        // Ignore bars' exclusive zones: margins are from the output edge.
        exclusive_zone: Some(-1),
        margin: Some(margin),
        // Never take keyboard focus from the game.
        keyboard_interactivity: KeyboardInteractivity::None,
        output_option: output
            .map_or(OutputOption::None, |o| OutputOption::OutputName(o.name.clone())),
        events_transparent: false,
        namespace: Some(NAMESPACE.to_string()),
    };
    Task::done(Message::NewLayerShell { settings, id })
}

pub(super) fn remove(id: WindowId) -> Task<Message> {
    Task::done(Message::RemoveWindow(id))
}

/// The frame's `hit_border` ring takes the pointer, plus `boxes` (rects
/// inside the surface: boxes whose text is being selected).
pub(super) fn input_region(id: WindowId, mode: OverlayMode, w: i32, h: i32, boxes: Vec<(i32, i32, i32, i32)>) -> Task<Message> {
    let hb = cfg().overlay.hit_border as i32;
    Task::done(Message::SetInputRegion {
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
    })
}
