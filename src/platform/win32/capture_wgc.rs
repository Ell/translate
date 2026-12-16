// Windows.Graphics.Capture (Windows 10 1903 and later): a window's own
// pixels from DWM, so whatever is drawn above it (the overlay) is never in
// the frame. A free-threaded frame pool is polled with TryGetNextFrame at
// ~15 fps; no callbacks, so no COM objects of our own. The crop is copied
// into a small staging texture and read back on the CPU.
//
// A frame's origin is the window's extended frame bounds (as for OBS's
// capture), which is also where `Window` geometry starts, so window-local
// rects map 1:1 onto frame px.
//
// A failure makes that one stream use PrintWindow (`fall_back`). Only
// when the API itself is missing does the rest of the process stay on
// PrintWindow.

use super::super::{FrameEvent, FrameStream};
use super::{FRAME_INTERVAL, POLL_SLICE, bgra_to_rgba, clip_local, crop_rows, failed, toplevel};
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::time::{Duration, Instant};
use windows::Foundation::TimeSpan;
use windows::Graphics::Capture::{
    Direct3D11CaptureFramePool, GraphicsCaptureAccess, GraphicsCaptureAccessKind, GraphicsCaptureItem,
    GraphicsCaptureSession,
};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::SizeInt32;
use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE, D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE,
    D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING, D3D11CreateDevice, ID3D11Device,
    ID3D11DeviceContext, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{IDXGIAdapter, IDXGIDevice};
use windows::Win32::System::WinRT::Direct3D11::{CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::core::Interface;

/// Set once WGC turned out to be missing: every later stream uses GDI.
static BROKEN: AtomicBool = AtomicBool::new(false);
/// A window whose WGC stream failed while running (0 = none): its next
/// stream is a GDI one, so a failure that repeats can't loop.
static GDI_ONCE: AtomicIsize = AtomicIsize::new(0);

/// The error context that marks WGC itself as missing on this system.
#[derive(Debug)]
struct Unavailable;

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("window capture is not available here")
    }
}

/// Whether to try WGC for window `id`: not when it is missing, not right
/// after it failed on this window, and not when `TRANSLATE_CAPTURE=gdi`
/// asks for PrintWindow.
pub(super) fn wanted(id: isize) -> bool {
    if GDI_ONCE.compare_exchange(id, 0, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        return false;
    }
    !BROKEN.load(Ordering::Relaxed) && !gdi_requested(std::env::var("TRANSLATE_CAPTURE").ok().as_deref())
}

fn gdi_requested(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("gdi"))
}

/// After a failure this stream uses PrintWindow. Only a missing API keeps
/// the whole process on it (said once).
pub(super) fn fall_back(e: &anyhow::Error) {
    if e.downcast_ref::<Unavailable>().is_some() {
        if !BROKEN.swap(true, Ordering::Relaxed) {
            eprintln!("translate: win32: using PrintWindow from now on: {e:#}");
        }
    } else {
        eprintln!("translate: win32: window capture failed, using PrintWindow for this stream: {e:#}");
    }
}

/// HRESULTs that mean the capture API or a part of it is not there at
/// all, rather than that one try failed.
fn api_missing(code: windows::core::HRESULT) -> bool {
    matches!(
        code.0 as u32,
        0x8004_0154 // REGDB_E_CLASSNOTREG
            | 0x8004_0111 // CLASS_E_CLASSNOTAVAILABLE
            | 0x8000_4001 // E_NOTIMPL
            | 0x8000_4002 // E_NOINTERFACE
            | 0x8007_007E // the DLL is missing
            | 0x8007_007F // the function is missing
    )
}

/// `failed`, marked as Unavailable when the code says the API is missing.
fn wgc_failed(what: &str, e: &windows::core::Error) -> anyhow::Error {
    let err = failed(what, e);
    if api_missing(e.code()) { err.context(Unavailable) } else { err }
}

/// Ask once per process for capture without the yellow border. Windows 11
/// draws the border even with IsBorderRequired(false) until this was
/// asked. Unpackaged programs get it without a prompt. Waits up to
/// BORDER_WAIT for the answer. Older systems lack the class: no border
/// opt-out there anyway.
fn request_borderless() {
    static ASKED: OnceLock<()> = OnceLock::new();
    ASKED.get_or_init(|| {
        const BORDER_WAIT: Duration = Duration::from_secs(2);
        let Ok(op) = GraphicsCaptureAccess::RequestAccessAsync(GraphicsCaptureAccessKind::Borderless) else { return };
        let deadline = Instant::now() + BORDER_WAIT;
        // 0 = Started (still running). The result is not needed.
        while matches!(op.Status(), Ok(s) if s.0 == 0) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = op.Close();
    });
}

fn d3d_device() -> Result<(ID3D11Device, ID3D11DeviceContext)> {
    let mut last = None;
    // WARP (the software rasterizer) when there is no usable GPU driver,
    // as in some VMs.
    for driver in [D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP] {
        match create_device(driver) {
            Ok(pair) => return Ok(pair),
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap_or_else(|| anyhow!("no Direct3D 11 device")))
}

fn create_device(driver: D3D_DRIVER_TYPE) -> Result<(ID3D11Device, ID3D11DeviceContext)> {
    let mut device = None;
    let mut context = None;
    // SAFETY: out-pointers to locals; BGRA support is what WGC's
    // interop needs.
    unsafe {
        D3D11CreateDevice(
            None::<&IDXGIAdapter>,
            driver,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            None,
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )
    }
    .map_err(|e| wgc_failed("creating a Direct3D 11 device", &e))?;
    match (device, context) {
        (Some(d), Some(c)) => Ok((d, c)),
        _ => bail!("creating a Direct3D 11 device returned nothing"),
    }
}

pub(super) struct Stream {
    id: isize,
    _device: ID3D11Device,
    context: ID3D11DeviceContext,
    pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    /// The crop's size, CPU readable.
    staging: ID3D11Texture2D,
    /// Capture size at open; a different content size ends the stream.
    size: SizeInt32,
    /// Crop in frame px.
    crop: (u32, u32, u32, u32),
    last_hash: Option<u64>,
    next_fetch_at: Instant,
    frames_seen: u64,
    process_time: Duration,
}

impl Stream {
    /// `size` is the window's frame-bounds size, `rect` the crop inside it.
    pub(super) fn open(id: isize, size: (i32, i32), rect: (u32, u32, u32, u32)) -> Result<Self> {
        // Either failing here means the API is not there at all.
        let supported = GraphicsCaptureSession::IsSupported()
            .map_err(|e| failed("checking for window capture", &e).context(Unavailable))?;
        if !supported {
            return Err(anyhow!("this system has no window capture").context(Unavailable));
        }
        let (device, context) = d3d_device()?;
        let dxgi: IDXGIDevice = device.cast().map_err(|e| wgc_failed("getting the DXGI device", &e))?;
        // SAFETY: wraps our own live DXGI device for WinRT.
        let inspectable = unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi) }
            .map_err(|e| wgc_failed("wrapping the Direct3D device", &e))?;
        let rt_device: IDirect3DDevice = inspectable.cast().map_err(|e| wgc_failed("wrapping the Direct3D device", &e))?;
        let interop = windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
            .map_err(|e| failed("loading window capture", &e).context(Unavailable))?;
        // SAFETY: the handle was checked to be a live window just before;
        // a stale one makes the call fail.
        let item: GraphicsCaptureItem = unsafe { interop.CreateForWindow(toplevel::hwnd(id)) }
            .map_err(|e| wgc_failed("creating the capture item", &e))?;
        let item_size = item.Size().map_err(|e| wgc_failed("reading the capture size", &e))?;
        if item_size.Width <= 0 || item_size.Height <= 0 {
            bail!("the capture size is empty");
        }
        if (item_size.Width, item_size.Height) != size {
            // Should not happen (see the top of this file). Sizes only.
            eprintln!(
                "translate: win32: capture is {}x{} but the window is {}x{}",
                item_size.Width, item_size.Height, size.0, size.1
            );
        }
        let crop = clip_local(rect, (item_size.Width, item_size.Height))
            .ok_or_else(|| anyhow!("capture rect is outside the window"))?;
        let staging = staging_texture(&device, crop.2, crop.3)?;
        let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
            &rt_device,
            DirectXPixelFormat::B8G8R8A8UIntNormalized,
            2,
            item_size,
        )
        .map_err(|e| wgc_failed("creating the frame pool", &e))?;
        let session = match pool.CreateCaptureSession(&item) {
            Ok(s) => s,
            Err(e) => {
                let _ = pool.Close();
                return Err(wgc_failed("creating the capture session", &e));
            }
        };
        // Each of these needs a newer Windows than the last; without them
        // the cursor or a yellow border may show, or frames come faster.
        let _ = session.SetIsCursorCaptureEnabled(false);
        request_borderless();
        let _ = session.SetIsBorderRequired(false);
        let _ = session.SetMinUpdateInterval(TimeSpan { Duration: FRAME_INTERVAL.as_nanos() as i64 / 100 });
        if let Err(e) = session.StartCapture() {
            let _ = session.Close();
            let _ = pool.Close();
            return Err(wgc_failed("starting the capture", &e));
        }
        eprintln!(
            "translate: win32: stream open method=wgc buffer={}x{} scale=1.000",
            item_size.Width, item_size.Height
        );
        Ok(Self {
            id,
            _device: device,
            context,
            pool,
            session,
            staging,
            size: item_size,
            crop,
            last_hash: None,
            next_fetch_at: Instant::now(),
            frames_seen: 0,
            process_time: Duration::ZERO,
        })
    }

    /// The crop of the newest frame since the last call (BGRA, packed).
    /// Ok(None) = no new frame; Err(None) = the window can't be read as
    /// opened (closed, minimized, resized).
    fn fetch(&mut self) -> Result<Option<Vec<u8>>, Option<anyhow::Error>> {
        if !toplevel::exists(self.id) || toplevel::minimized(self.id) {
            return Err(None);
        }
        // Only the newest frame matters; older ones go back to the pool.
        let mut newest = None;
        loop {
            match self.pool.TryGetNextFrame() {
                Ok(frame) => {
                    if let Some(old) = newest.replace(frame) {
                        let _ = old.Close();
                    }
                }
                // A null frame (no error code) means none is waiting.
                Err(e) if e.code().is_ok() => break,
                Err(e) => return Err(Some(wgc_failed("getting a frame", &e))),
            }
        }
        let Some(frame) = newest else { return Ok(None) };
        let result = self.read(&frame);
        let _ = frame.Close();
        result
    }

    fn read(
        &self,
        frame: &windows::Graphics::Capture::Direct3D11CaptureFrame,
    ) -> Result<Option<Vec<u8>>, Option<anyhow::Error>> {
        let content = frame.ContentSize().map_err(|e| Some(wgc_failed("reading the frame size", &e)))?;
        if (content.Width, content.Height) != (self.size.Width, self.size.Height) {
            return Err(None);
        }
        let surface = frame.Surface().map_err(|e| Some(wgc_failed("getting the frame surface", &e)))?;
        let access: IDirect3DDxgiInterfaceAccess =
            surface.cast().map_err(|e| Some(wgc_failed("getting the frame surface", &e)))?;
        // SAFETY: asks the WinRT surface for its D3D11 texture by IID.
        let texture: ID3D11Texture2D =
            unsafe { access.GetInterface() }.map_err(|e| Some(wgc_failed("getting the frame texture", &e)))?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        // SAFETY: fills our local struct.
        unsafe { texture.GetDesc(&mut desc) };
        let (x, y, w, h) = self.crop;
        if x + w > desc.Width || y + h > desc.Height {
            return Err(None);
        }
        let region = D3D11_BOX { left: x, top: y, front: 0, right: x + w, bottom: y + h, back: 1 };
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: both textures belong to our device, the box lies inside
        // the source (checked above) and matches the staging size; the
        // mapping is read before Unmap and not kept.
        unsafe {
            self.context.CopySubresourceRegion(&self.staging, 0, 0, 0, 0, &texture, 0, Some(&region));
            self.context
                .Map(&self.staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .map_err(|e| Some(wgc_failed("reading the frame", &e)))?;
            let stride = mapped.RowPitch as usize;
            let len = stride * (h as usize - 1) + w as usize * 4;
            let data = std::slice::from_raw_parts(mapped.pData as *const u8, len);
            let crop = crop_rows(data, stride, (0, 0, w, h));
            self.context.Unmap(&self.staging, 0);
            crop.map(Some).ok_or_else(|| Some(anyhow!("short frame")))
        }
    }
}

fn staging_texture(device: &ID3D11Device, w: u32, h: u32) -> Result<ID3D11Texture2D> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_STAGING,
        BindFlags: 0,
        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
        MiscFlags: 0,
    };
    let mut texture = None;
    // SAFETY: a plain texture description; the out-pointer is a local.
    unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture)) }
        .map_err(|e| wgc_failed("creating the staging texture", &e))?;
    texture.ok_or_else(|| anyhow!("creating the staging texture returned nothing"))
}

impl FrameStream for Stream {
    fn next_event(&mut self, max_wait: Duration, should_continue: &dyn Fn() -> bool) -> Result<FrameEvent> {
        let deadline = Instant::now() + max_wait;
        loop {
            if !should_continue() {
                return Ok(FrameEvent::Unchanged);
            }
            let now = Instant::now();
            if now < self.next_fetch_at {
                if now >= deadline {
                    return Ok(FrameEvent::Unchanged);
                }
                std::thread::sleep((self.next_fetch_at.min(deadline) - now).min(POLL_SLICE));
                continue;
            }
            self.next_fetch_at = now + FRAME_INTERVAL;
            let data = match self.fetch() {
                Ok(Some(data)) => data,
                Ok(None) => {
                    // DWM sends frames only when the window changed.
                    if now >= deadline {
                        return Ok(FrameEvent::Unchanged);
                    }
                    continue;
                }
                Err(None) => return Ok(FrameEvent::Stopped),
                Err(Some(e)) => {
                    // The reopen after Stopped uses PrintWindow.
                    GDI_ONCE.store(self.id, Ordering::Relaxed);
                    fall_back(&e);
                    return Ok(FrameEvent::Stopped);
                }
            };
            let started = Instant::now();
            self.frames_seen += 1;
            let hash = xxhash_rust::xxh3::xxh3_64(&data);
            if self.last_hash == Some(hash) {
                self.process_time += started.elapsed();
                if Instant::now() >= deadline {
                    return Ok(FrameEvent::Unchanged);
                }
                continue;
            }
            self.last_hash = Some(hash);
            let img = bgra_to_rgba(&data, self.crop.2 as usize * 4, self.crop.2, self.crop.3)?;
            self.process_time += started.elapsed();
            return Ok(FrameEvent::Changed(img));
        }
    }

    fn scale(&self) -> f32 {
        1.0
    }

    fn stats(&self) -> (u64, Duration) {
        (self.frames_seen, self.process_time)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _ = self.session.Close();
        let _ = self.pool.Close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_missing_api_is_for_good() {
        use windows::core::HRESULT;
        let err = |code: u32| wgc_failed("x", &windows::core::Error::from_hresult(HRESULT(code as i32)));
        assert!(err(0x8004_0154).downcast_ref::<Unavailable>().is_some());
        assert!(err(0x8000_4001).downcast_ref::<Unavailable>().is_some());
        // E_FAIL, DXGI_ERROR_DEVICE_REMOVED, E_ACCESSDENIED: this try only.
        for code in [0x8000_4005, 0x887A_0005, 0x8007_0005] {
            assert!(err(code).downcast_ref::<Unavailable>().is_none(), "{code:#x}");
        }
    }

    #[test]
    fn gdi_is_asked_for_by_name() {
        assert!(gdi_requested(Some("gdi")));
        assert!(gdi_requested(Some(" GDI ")));
        assert!(!gdi_requested(Some("wgc")));
        assert!(!gdi_requested(Some("")));
        assert!(!gdi_requested(None));
    }
}
