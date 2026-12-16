// StatusNotifierItem tray: ksni blocking on its own thread, showing the
// menu model from tray.rs.

use super::{Item, TrayState, activate, menu, status_text};
use crate::shortcuts;
use ksni::blocking::TrayMethods;
use ksni::menu::{CheckmarkItem, RadioGroup, RadioItem, StandardItem, SubMenu};
use ksni::MenuItem;

impl ksni::Tray for TrayState {
    fn id(&self) -> String {
        "translate-overlay".into()
    }
    fn title(&self) -> String {
        "Translate".into()
    }
    fn icon_name(&self) -> String {
        // Falls back to "applications-other" if the user's icon theme
        // doesn't ship "translate" or "preferences-desktop-locale".
        "preferences-desktop-locale".into()
    }
    /// Status line, then the user's Hyprland shortcuts (plain text).
    fn tool_tip(&self) -> ksni::ToolTip {
        let status = status_text(self);
        ksni::ToolTip {
            title: "translate".into(),
            // Plain text: tray hosts differ in markup support.
            description: format!("{status}\n\n{}", shortcuts::tooltip_text(&shortcuts::entries(), &[])),
            ..Default::default()
        }
    }
    fn menu(&self) -> Vec<MenuItem<Self>> {
        menu(self).into_iter().map(render).collect()
    }
}

fn render(item: Item) -> MenuItem<TrayState> {
    match item {
        Item::Check { label, checked, enabled, action } => CheckmarkItem {
            label,
            checked,
            enabled,
            activate: Box::new(move |tray: &mut TrayState| activate(tray, &action)),
            ..Default::default()
        }
        .into(),
        Item::Button { label, icon, enabled, action } => StandardItem {
            label,
            icon_name: icon.into(),
            enabled,
            activate: Box::new(move |tray: &mut TrayState| activate(tray, &action)),
            ..Default::default()
        }
        .into(),
        Item::Separator => MenuItem::Separator,
        Item::Submenu { label, items } => SubMenu {
            label,
            submenu: items.into_iter().map(render).collect(),
            ..Default::default()
        }
        .into(),
        Item::Radio { selected, options } => {
            let (items, actions): (Vec<RadioItem>, Vec<_>) = options
                .into_iter()
                .map(|(label, enabled, action)| (RadioItem { label, enabled, ..Default::default() }, action))
                .unzip();
            RadioGroup {
                selected,
                select: Box::new(move |tray: &mut TrayState, i: usize| {
                    if let Some(action) = actions.get(i) {
                        activate(tray, action);
                    }
                }),
                options: items,
            }
            .into()
        }
    }
}

pub(super) struct Handle(ksni::blocking::Handle<TrayState>);

pub(super) fn spawn(state: TrayState) -> Option<Handle> {
    match state.spawn() {
        Ok(handle) => {
            eprintln!("translate: tray published on session D-Bus");
            Some(Handle(handle))
        }
        Err(e) => {
            let dbus = std::env::var("DBUS_SESSION_BUS_ADDRESS")
                .unwrap_or_else(|_| "(unset!)".into());
            eprintln!(
                "translate: tray spawn failed: {e:#}\n  DBUS_SESSION_BUS_ADDRESS = {dbus}"
            );
            None
        }
    }
}

impl Handle {
    pub(super) fn update(&self, f: impl FnOnce(&mut TrayState) + Send + 'static) {
        let _ = self.0.update(f);
    }

    pub(super) fn is_closed(&self) -> bool {
        self.0.is_closed()
    }

    /// Dropping a ksni Handle doesn't stop its service loop: the old icon
    /// would stay registered next to a new one. Shut it down, waiting
    /// briefly so the two don't overlap.
    pub(super) fn shutdown(self) {
        let awaiter = self.0.shutdown();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            awaiter.wait();
            let _ = tx.send(());
        });
        let _ = rx.recv_timeout(std::time::Duration::from_millis(500));
    }
}
