// Screencopy via zwlr_screencopy_manager_v1 on its own wl_display
// connection. Blocking; run on a worker thread.

use anyhow::{Result, anyhow, bail};
use image::RgbaImage;
use memmap2::MmapOptions;
use nix::sys::memfd::{MFdFlags, memfd_create};
use std::ffi::CStr;
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::time::{Duration, Instant};
use wayland_client::backend::WaylandError;
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_output::{self, WlOutput};
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_shm::{self, WlShm};
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols::xdg::xdg_output::zv1::client::{
    zxdg_output_manager_v1::ZxdgOutputManagerV1,
    zxdg_output_v1::{self, ZxdgOutputV1},
};
use wayland_protocols_wlr::screencopy::v1::client::zwlr_screencopy_frame_v1::{
    self, ZwlrScreencopyFrameV1,
};
use wayland_protocols_wlr::screencopy::v1::client::zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1;

#[derive(Debug, Clone, Copy)]
struct OutputInfo {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

#[derive(Default)]
struct State {
    shm: Option<WlShm>,
    screencopy: Option<ZwlrScreencopyManagerV1>,
    xdg_output_manager: Option<ZxdgOutputManagerV1>,
    outputs: Vec<(WlOutput, OutputInfo)>,
    xdg_outputs: Vec<(ZxdgOutputV1, usize)>,
    frame: FrameState,
}

#[derive(Default)]
struct FrameState {
    /// Every advertised shm buffer option: (format, width, height, stride).
    shm_options: Vec<(wl_shm::Format, u32, u32, u32)>,
    /// v3+: all buffer options have been sent.
    buffer_done: bool,
    y_invert: bool,
    failed: bool,
    ready: bool,
}

impl Dispatch<WlRegistry, ()> for State {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wayland_client::protocol::wl_registry::Event,
        _: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        use wayland_client::protocol::wl_registry::Event;
        if let Event::Global { name, interface, version } = event {
            match interface.as_str() {
                "wl_shm" => {
                    let shm = registry.bind::<WlShm, _, _>(name, version.min(1), qh, ());
                    state.shm = Some(shm);
                }
                "zwlr_screencopy_manager_v1" => {
                    let mgr = registry.bind::<ZwlrScreencopyManagerV1, _, _>(
                        name,
                        version.min(3),
                        qh,
                        (),
                    );
                    state.screencopy = Some(mgr);
                }
                "zxdg_output_manager_v1" => {
                    let mgr = registry.bind::<ZxdgOutputManagerV1, _, _>(
                        name,
                        version.min(3),
                        qh,
                        (),
                    );
                    state.xdg_output_manager = Some(mgr);
                }
                "wl_output" => {
                    let output =
                        registry.bind::<WlOutput, _, _>(name, version.min(4), qh, name);
                    state.outputs.push((
                        output,
                        OutputInfo { x: 0, y: 0, width: 0, height: 0 },
                    ));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<WlShm, ()> for State {
    fn event(
        _state: &mut Self,
        _proxy: &WlShm,
        _event: wl_shm::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlShmPool, ()> for State {
    fn event(
        _: &mut Self,
        _: &WlShmPool,
        _: wayland_client::protocol::wl_shm_pool::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlBuffer, ()> for State {
    fn event(
        _: &mut Self,
        _: &WlBuffer,
        _: wayland_client::protocol::wl_buffer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlOutput, u32> for State {
    fn event(
        state: &mut Self,
        output: &WlOutput,
        event: wl_output::Event,
        data: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let id = output.id();
        let Some((_, info)) = state
            .outputs
            .iter_mut()
            .find(|(o, _)| o.id() == id || o.data::<u32>() == Some(data))
        else {
            return;
        };
        match event {
            wl_output::Event::Geometry { x, y, .. } => {
                info.x = x;
                info.y = y;
            }
            wl_output::Event::Mode { width, height, .. } => {
                info.width = width;
                info.height = height;
            }
            _ => {}
        }
    }
}

impl Dispatch<ZxdgOutputManagerV1, ()> for State {
    fn event(
        _: &mut Self,
        _: &ZxdgOutputManagerV1,
        _: wayland_protocols::xdg::xdg_output::zv1::client::zxdg_output_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZxdgOutputV1, usize> for State {
    fn event(
        state: &mut Self,
        _: &ZxdgOutputV1,
        event: zxdg_output_v1::Event,
        idx: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some((_, info)) = state.outputs.get_mut(*idx) else {
            return;
        };
        match event {
            zxdg_output_v1::Event::LogicalPosition { x, y } => {
                info.x = x;
                info.y = y;
            }
            zxdg_output_v1::Event::LogicalSize { width, height } => {
                info.width = width;
                info.height = height;
            }
            _ => {}
        }
    }
}

impl Dispatch<ZwlrScreencopyManagerV1, ()> for State {
    fn event(
        _: &mut Self,
        _: &ZwlrScreencopyManagerV1,
        _: wayland_protocols_wlr::screencopy::v1::client::zwlr_screencopy_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrScreencopyFrameV1, ()> for State {
    fn event(
        state: &mut Self,
        _frame: &ZwlrScreencopyFrameV1,
        event: zwlr_screencopy_frame_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use zwlr_screencopy_frame_v1::Event;
        match event {
            Event::Buffer { format, width, height, stride } => {
                if let wayland_client::WEnum::Value(fmt) = format {
                    state.frame.shm_options.push((fmt, width, height, stride));
                }
            }
            Event::BufferDone => {
                state.frame.buffer_done = true;
            }
            Event::Flags { flags } => {
                if let wayland_client::WEnum::Value(f) = flags {
                    state.frame.y_invert = f.contains(zwlr_screencopy_frame_v1::Flags::YInvert);
                }
            }
            Event::Ready { .. } => {
                state.frame.ready = true;
            }
            Event::Failed => {
                state.frame.failed = true;
            }
            _ => {}
        }
    }
}

/// Capture a screen rectangle in global compositor coordinates.
pub fn capture_region(x: i32, y: i32, width: u32, height: u32) -> Result<RgbaImage> {
    let conn = Connection::connect_to_env()?;
    let display = conn.display();
    let mut queue: EventQueue<State> = conn.new_event_queue();
    let qh = queue.handle();
    let _registry = display.get_registry(&qh, ());

    let mut state = State::default();
    queue.roundtrip(&mut state)?;
    queue.roundtrip(&mut state)?;

    // xdg_output gives real layout coords on Hyprland; wl_output.geometry
    // reports 0,0 there.
    if let Some(mgr) = state.xdg_output_manager.clone() {
        let pairs: Vec<(WlOutput, usize)> = state
            .outputs
            .iter()
            .enumerate()
            .map(|(i, (o, _))| (o.clone(), i))
            .collect();
        for (output, idx) in pairs {
            let xo = mgr.get_xdg_output(&output, &qh, idx);
            state.xdg_outputs.push((xo, idx));
        }
    }
    queue.roundtrip(&mut state)?;
    queue.roundtrip(&mut state)?;

    let shm = state.shm.clone().ok_or_else(|| anyhow!("no wl_shm"))?;
    let mgr = state
        .screencopy
        .clone()
        .ok_or_else(|| anyhow!("compositor lacks zwlr_screencopy_manager_v1"))?;

    eprintln!(
        "translate: capture region={x},{y} {width}x{height} — discovered {} output(s):",
        state.outputs.len()
    );
    for (_, o) in &state.outputs {
        eprintln!(
            "  output @ {},{} {}x{}",
            o.x, o.y, o.width, o.height
        );
    }

    let target_output = pick_output(&state.outputs, x, y, width as i32, height as i32)
        .ok_or_else(|| {
            anyhow!(
                "no output overlaps region {x},{y} {width}x{height} \
                 (detected {} outputs — see log above)",
                state.outputs.len()
            )
        })?;
    let local_x = x - target_output.1.x;
    let local_y = y - target_output.1.y;
    eprintln!(
        "translate: capturing from output @ {},{} {}x{} (local {},{})",
        target_output.1.x, target_output.1.y, target_output.1.width, target_output.1.height,
        local_x, local_y
    );

    let frame = mgr.capture_output_region(
        0,
        &target_output.0,
        local_x,
        local_y,
        width as i32,
        height as i32,
        &qh,
        (),
    );

    // v3 frames list every buffer option then send buffer_done; older
    // versions send a single shm `buffer` event.
    let all_options = frame.version() >= 3;
    let params_known =
        |f: &FrameState| if all_options { f.buffer_done } else { !f.shm_options.is_empty() };
    let start = Instant::now();
    while !params_known(&state.frame) && !state.frame.failed {
        if start.elapsed() > Duration::from_secs(2) {
            bail!("timed out waiting for screencopy buffer params");
        }
        pump(&mut queue, &mut state, Duration::from_millis(100))?;
    }
    if state.frame.failed {
        bail!("screencopy frame failed before buffer");
    }

    let options = &state.frame.shm_options;
    let formats: Vec<wl_shm::Format> = options.iter().map(|o| o.0).collect();
    let &(fmt, fw, fh, stride) = pick_shm_format(&formats)
        .and_then(|f| options.iter().find(|o| o.0 == f))
        .ok_or_else(|| anyhow!("no supported shm format among {} advertised", formats.len()))?;
    let size = (stride as usize) * (fh as usize);

    let (fd, mmap) = make_shm(size)?;
    let pool = shm.create_pool(fd.as_fd(), size as i32, &qh, ());
    let buffer = pool.create_buffer(0, fw as i32, fh as i32, stride as i32, fmt, &qh, ());

    frame.copy(&buffer);

    while !state.frame.ready && !state.frame.failed {
        if start.elapsed() > Duration::from_secs(2) {
            bail!("timed out waiting for screencopy ready");
        }
        pump(&mut queue, &mut state, Duration::from_millis(100))?;
    }
    if state.frame.failed {
        bail!("screencopy frame failed");
    }

    let img = decode_rect(
        &mmap[..size],
        stride as usize,
        (0, 0, fw, fh),
        fmt,
        state.frame.y_invert,
    )?;

    buffer.destroy();
    pool.destroy();
    frame.destroy();
    Ok(img)
}

fn pick_output(
    outputs: &[(WlOutput, OutputInfo)],
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) -> Option<&(WlOutput, OutputInfo)> {
    let fully = outputs.iter().find(|(_, o)| {
        x >= o.x && y >= o.y && x + w <= o.x + o.width && y + h <= o.y + o.height
    });
    if fully.is_some() {
        return fully;
    }
    // Largest-overlap fallback for regions straddling outputs.
    let mut best: Option<(&(WlOutput, OutputInfo), i64)> = None;
    for o_pair in outputs {
        let o = &o_pair.1;
        if o.width <= 0 || o.height <= 0 {
            continue;
        }
        let ox0 = o.x;
        let oy0 = o.y;
        let ox1 = o.x + o.width;
        let oy1 = o.y + o.height;
        let ix0 = x.max(ox0);
        let iy0 = y.max(oy0);
        let ix1 = (x + w).min(ox1);
        let iy1 = (y + h).min(oy1);
        let iw = (ix1 - ix0).max(0) as i64;
        let ih = (iy1 - iy0).max(0) as i64;
        let area = iw * ih;
        if area == 0 {
            continue;
        }
        if best.map(|(_, a)| area > a).unwrap_or(true) {
            best = Some((o_pair, area));
        }
    }
    best.map(|(p, _)| p)
}

/// Flush, dispatch anything already queued, otherwise wait up to `timeout`
/// for the socket to become readable and dispatch what arrives. Errors
/// (instead of spinning) when the compositor hangs up.
pub(crate) fn pump<S>(queue: &mut EventQueue<S>, state: &mut S, timeout: Duration) -> Result<()> {
    queue.flush()?;
    if queue.dispatch_pending(state)? > 0 {
        return Ok(());
    }
    let Some(guard) = queue.prepare_read() else {
        // Events landed between flush and prepare_read.
        queue.dispatch_pending(state)?;
        return Ok(());
    };
    let mut pfd = libc::pollfd {
        fd: guard.connection_fd().as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let ms = timeout.as_millis().clamp(1, i32::MAX as u128) as i32;
    let ret = unsafe { libc::poll(&mut pfd, 1, ms) };
    if ret < 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            return Ok(());
        }
        return Err(err.into());
    }
    if pfd.revents & libc::POLLIN != 0 {
        match guard.read() {
            Ok(_) => {}
            Err(WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e.into()),
        }
    } else {
        drop(guard);
    }
    if pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0 {
        bail!("wayland connection hung up");
    }
    queue.dispatch_pending(state)?;
    Ok(())
}

pub(crate) fn make_shm(size: usize) -> Result<(OwnedFd, memmap2::MmapMut)> {
    let name = CStr::from_bytes_with_nul(b"translate-capture\0").unwrap();
    // CLOEXEC: don't leak the (tens of MB) buffer into hyprctl/settings children.
    let fd = memfd_create(name, MFdFlags::MFD_CLOEXEC)?;
    nix::unistd::ftruncate(&fd, size as i64)?;
    let mmap = unsafe { MmapOptions::new().len(size).map_mut(fd.as_raw_fd())? };
    Ok((fd, mmap))
}

/// shm formats we can decode, most preferred first. All are 4 bytes/px.
const SHM_PREFERENCE: [wl_shm::Format; 8] = [
    wl_shm::Format::Xrgb8888,
    wl_shm::Format::Argb8888,
    wl_shm::Format::Xbgr8888,
    wl_shm::Format::Abgr8888,
    wl_shm::Format::Xrgb2101010,
    wl_shm::Format::Argb2101010,
    wl_shm::Format::Xbgr2101010,
    wl_shm::Format::Abgr2101010,
];

pub(crate) fn pick_shm_format(advertised: &[wl_shm::Format]) -> Option<wl_shm::Format> {
    SHM_PREFERENCE.iter().copied().find(|f| advertised.contains(f))
}

/// Decode the `(x, y, w, h)` sub-rectangle of a 4-byte-per-pixel shm
/// buffer into RGBA8 (alpha forced opaque). Row-slice based; `flip_y`
/// reads rows bottom-up (screencopy y_invert).
pub(crate) fn decode_rect(
    src: &[u8],
    stride: usize,
    (x, y, w, h): (u32, u32, u32, u32),
    fmt: wl_shm::Format,
    flip_y: bool,
) -> Result<RgbaImage> {
    if !SHM_PREFERENCE.contains(&fmt) {
        bail!("unsupported shm format {:?}", fmt);
    }
    let row_len = w as usize * 4;
    let x0 = x as usize * 4;
    if h > 0 && (y as usize + h as usize - 1) * stride + x0 + row_len > src.len() {
        bail!("crop {x},{y} {w}x{h} exceeds shm buffer");
    }
    let mut out = vec![0u8; row_len * h as usize];
    for (i, dst) in out.chunks_exact_mut(row_len.max(1)).enumerate() {
        let r = if flip_y { y as usize + h as usize - 1 - i } else { y as usize + i };
        let start = r * stride + x0;
        convert_row(fmt, &src[start..start + row_len], dst);
    }
    RgbaImage::from_raw(w, h, out).ok_or_else(|| anyhow!("decode buffer size mismatch"))
}

fn convert_row(fmt: wl_shm::Format, src: &[u8], dst: &mut [u8]) {
    use wl_shm::Format as F;
    let px = dst.chunks_exact_mut(4).zip(src.chunks_exact(4));
    match fmt {
        // Little-endian: bytes are B, G, R, X (resp. R, G, B, X).
        F::Argb8888 | F::Xrgb8888 => {
            px.for_each(|(d, s)| d.copy_from_slice(&[s[2], s[1], s[0], 255]))
        }
        F::Abgr8888 | F::Xbgr8888 => {
            px.for_each(|(d, s)| d.copy_from_slice(&[s[0], s[1], s[2], 255]))
        }
        // 2:10:10:10, keep the top 8 bits of each channel.
        F::Argb2101010 | F::Xrgb2101010 => px.for_each(|(d, s)| {
            let v = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            d.copy_from_slice(&[(v >> 22) as u8, (v >> 12) as u8, (v >> 2) as u8, 255]);
        }),
        F::Abgr2101010 | F::Xbgr2101010 => px.for_each(|(d, s)| {
            let v = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            d.copy_from_slice(&[(v >> 2) as u8, (v >> 12) as u8, (v >> 22) as u8, 255]);
        }),
        _ => unreachable!("checked in decode_rect"),
    }
}
