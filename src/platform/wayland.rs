// Wayland pieces every compositor backend shares: the monitor list and
// the compositor's protocol list straight from the registry, region
// selection through `slurp`, the clipboard through `wl-copy`.
//
// `Wayland` is also the backend of last resort for a compositor with
// wlr-layer-shell and wlr-screencopy but no window IPC we know: the
// overlay and one-shot captures of the composited screen work, per-window
// capture and focus tracking don't.

use super::{Event, FrameStream, MONITOR_SETTLE, Output, Platform, Window};
use crate::{capture, capture_toplevel};
use anyhow::{Result, anyhow, bail};
use std::time::Duration;
use wayland_client::protocol::wl_output::{self, WlOutput};
use wayland_client::protocol::wl_registry::{self, WlRegistry};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle, WEnum};
use wayland_protocols::xdg::xdg_output::zv1::client::{
    zxdg_output_manager_v1::{self, ZxdgOutputManagerV1},
    zxdg_output_v1::{self, ZxdgOutputV1},
};

/// How often the generic backend re-reads the monitor list (it has no
/// event source to wait on).
const OUTPUT_POLL: Duration = Duration::from_secs(5);

/// One wl_output as the registry describes it.
#[derive(Default)]
struct Head {
    name: Option<String>,
    /// Compositor-space position and size (xdg-output), when known.
    logical_pos: Option<(i32, i32)>,
    logical_size: Option<(i32, i32)>,
    /// wl_output's own idea: position, current mode in physical px,
    /// integer scale, and whether the transform turns it on its side.
    pos: (i32, i32),
    mode: (i32, i32),
    scale: i32,
    sideways: bool,
}

#[derive(Default)]
struct Registry {
    interfaces: Vec<String>,
    xdg: Option<ZxdgOutputManagerV1>,
    heads: Vec<(WlOutput, Head)>,
}

impl Dispatch<WlRegistry, ()> for Registry {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let wl_registry::Event::Global { name, interface, version } = event else { return };
        match interface.as_str() {
            "wl_output" => {
                let index = state.heads.len();
                let output = registry.bind::<WlOutput, _, _>(name, version.min(4), qh, index);
                state.heads.push((output, Head { scale: 1, ..Head::default() }));
            }
            "zxdg_output_manager_v1" => {
                state.xdg = Some(registry.bind::<ZxdgOutputManagerV1, _, _>(name, version.min(3), qh, ()));
            }
            _ => {}
        }
        state.interfaces.push(interface);
    }
}

impl Dispatch<WlOutput, usize> for Registry {
    fn event(
        state: &mut Self,
        _: &WlOutput,
        event: wl_output::Event,
        index: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some((_, head)) = state.heads.get_mut(*index) else { return };
        match event {
            wl_output::Event::Geometry { x, y, transform, .. } => {
                use wl_output::Transform as T;
                head.pos = (x, y);
                head.sideways = matches!(
                    transform,
                    WEnum::Value(T::_90 | T::_270 | T::Flipped90 | T::Flipped270)
                );
            }
            wl_output::Event::Mode { flags, width, height, .. } => {
                if matches!(flags, WEnum::Value(f) if f.contains(wl_output::Mode::Current)) {
                    head.mode = (width, height);
                }
            }
            wl_output::Event::Scale { factor } => head.scale = factor.max(1),
            wl_output::Event::Name { name } => head.name = Some(name),
            _ => {}
        }
    }
}

impl Dispatch<ZxdgOutputManagerV1, ()> for Registry {
    fn event(
        _: &mut Self,
        _: &ZxdgOutputManagerV1,
        _: zxdg_output_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZxdgOutputV1, usize> for Registry {
    fn event(
        state: &mut Self,
        _: &ZxdgOutputV1,
        event: zxdg_output_v1::Event,
        index: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some((_, head)) = state.heads.get_mut(*index) else { return };
        match event {
            zxdg_output_v1::Event::LogicalPosition { x, y } => head.logical_pos = Some((x, y)),
            zxdg_output_v1::Event::LogicalSize { width, height } => head.logical_size = Some((width, height)),
            // wl_output's name (v4) is the same string; older compositors
            // only send this one.
            zxdg_output_v1::Event::Name { name } => head.name = Some(name),
            _ => {}
        }
    }
}

fn read_registry() -> Result<Registry> {
    let conn = Connection::connect_to_env().map_err(|e| anyhow!("connecting to the Wayland display: {e}"))?;
    let mut queue: EventQueue<Registry> = conn.new_event_queue();
    let qh = queue.handle();
    let _registry = conn.display().get_registry(&qh, ());
    let mut state = Registry::default();
    let mut roundtrip = |state: &mut Registry| {
        queue.roundtrip(state).map(drop).map_err(|e| anyhow!("Wayland roundtrip: {e}"))
    };
    roundtrip(&mut state)?; // globals
    if let Some(xdg) = state.xdg.clone() {
        for (index, (output, _)) in state.heads.iter().enumerate() {
            xdg.get_xdg_output(output, &qh, index);
        }
    }
    roundtrip(&mut state)?; // output and xdg-output properties
    Ok(state)
}

/// The interfaces the compositor advertises (`wl_compositor`,
/// `zwlr_layer_shell_v1`, ...).
pub fn interfaces() -> Result<Vec<String>> {
    Ok(read_registry()?.interfaces)
}

/// Enabled monitors in compositor (logical) coords. None of them is
/// marked focused: the registry doesn't say.
pub fn outputs() -> Result<Vec<Output>> {
    let registry = read_registry()?;
    let mut outputs = Vec::new();
    for (index, (_, head)) in registry.heads.into_iter().enumerate() {
        // Without xdg-output: wl_output's position, and its mode turned
        // and divided by the scale.
        let (mw, mh) = if head.sideways { (head.mode.1, head.mode.0) } else { head.mode };
        let (w, h) = head.logical_size.unwrap_or((mw / head.scale, mh / head.scale));
        if w <= 0 || h <= 0 {
            continue; // advertised but not lit
        }
        let (x, y) = head.logical_pos.unwrap_or(head.pos);
        let name = head.name.unwrap_or_else(|| format!("output-{index}"));
        outputs.push(Output { name, x, y, w, h, focused: false });
    }
    Ok(outputs)
}

/// `slurp -d`, whose output format is set-region's.
pub fn select_region() -> Result<Option<String>> {
    let out = match std::process::Command::new("slurp").arg("-d").output() {
        Ok(out) => out,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            bail!("slurp not found (install the slurp package)")
        }
        Err(e) => bail!("slurp: {e}"),
    };
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        if stderr.contains("selection cancelled") || out.stderr.is_empty() {
            return Ok(None);
        }
        bail!("slurp exited {}: {}", out.status, stderr.trim());
    }
    let region = String::from_utf8_lossy(&out.stdout).trim().to_string();
    Ok((!region.is_empty()).then_some(region))
}

/// `wl-copy --sensitive`; the text goes through stdin.
pub fn copy_sensitive(text: &str) -> Result<()> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("wl-copy")
        .arg("--sensitive")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => anyhow!("wl-copy not found (install wl-clipboard)"),
            _ => anyhow!("wl-copy: {e}"),
        })?;
    let written = child.stdin.take().map(|mut stdin| stdin.write_all(text.as_bytes()));
    // wl-copy reads all of stdin, forks a clipboard server and exits.
    let status = child.wait().map_err(|e| anyhow!("wl-copy: {e}"))?;
    match written {
        Some(Err(e)) => bail!("writing to wl-copy: {e}"),
        _ if !status.success() => bail!("wl-copy exited {status}"),
        _ => Ok(()),
    }
}

/// Report `OutputsChanged` whenever the monitor list differs from the last
/// look, until `sink` says stop. For backends without monitor events.
pub fn poll_outputs(sink: &mut dyn FnMut(Event) -> bool) {
    let mut last = outputs().ok();
    loop {
        std::thread::sleep(OUTPUT_POLL);
        let now = outputs().ok();
        if now != last {
            last = now;
            std::thread::sleep(MONITOR_SETTLE);
            if !sink(Event::OutputsChanged) {
                return;
            }
        }
    }
}

pub struct Wayland;

impl Platform for Wayland {
    fn name(&self) -> &'static str {
        "wayland"
    }

    fn window_for_region(&self, _: i32, _: i32, _: u32, _: u32) -> Result<Window> {
        bail!("no window list on this compositor")
    }

    fn focused_window(&self) -> Result<Window> {
        bail!("no window list on this compositor")
    }

    /// The first monitor counts as the focused one.
    fn outputs(&self) -> Result<Vec<Output>> {
        let mut outputs = outputs()?;
        if let Some(first) = outputs.first_mut() {
            first.focused = true;
        }
        Ok(outputs)
    }

    /// Unknown here; empty means "can't tell".
    fn overlay_outputs(&self, _: &str) -> Result<Vec<String>> {
        Ok(Vec::new())
    }

    fn watch(&self, sink: &mut dyn FnMut(Event) -> bool) {
        poll_outputs(sink);
    }

    fn open_stream(&self, win: &Window, local_rect: (u32, u32, u32, u32)) -> Result<Box<dyn FrameStream>> {
        Ok(Box::new(capture_toplevel::CaptureStream::open_with_window(win, local_rect)?))
    }

    fn capture_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<image::RgbaImage> {
        capture::capture_region(x, y, w, h)
    }

    fn select_region(&self) -> Result<Option<String>> {
        select_region()
    }

    fn copy_sensitive(&self, text: &str) -> Result<()> {
        copy_sensitive(text)
    }
}
