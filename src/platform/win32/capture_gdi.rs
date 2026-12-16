// GDI capture: BitBlt from the screen for one-shot regions, and the stream
// fallback, `PrintWindow` of one window into a DIB at ~15 fps. Works on
// every Windows version and under Wine, but some DirectX games give black
// or stale frames through PrintWindow.
//
// PrintWindow draws a window at its own DPI. A DPI-unaware window on a
// scaled monitor (Windows stretches it on screen) comes out at its smaller
// logical size, in the top-left corner. Such a window is printed at that
// size and stretched to its size on screen, so the crop lines up.

use super::super::{FrameEvent, FrameStream};
use super::{FRAME_INTERVAL, POLL_SLICE, bgra_to_rgba, crop_rows, toplevel};
use anyhow::{Result, anyhow, bail};
use image::RgbaImage;
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CAPTUREBLT, CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS,
    DeleteDC, DeleteObject, GdiFlush, GetDC, HALFTONE, HBITMAP, HDC, HGDIOBJ, ReleaseDC, SRCCOPY, SelectObject,
    SetBrushOrgEx, SetStretchBltMode, StretchBlt,
};
use windows::Win32::UI::HiDpi::{GetWindowDpiAwarenessContext, SetThreadDpiAwarenessContext};
use windows::Win32::Storage::Xps::{PRINT_WINDOW_FLAGS, PrintWindow};
use windows::Win32::UI::WindowsAndMessaging::{
    GetSystemMetrics, GetWindowRect, PW_RENDERFULLCONTENT, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN,
};

/// The screen's device context, released on drop.
struct ScreenDc(HDC);

impl ScreenDc {
    fn get() -> Result<Self> {
        // SAFETY: GetDC(None) is the whole screen; released in Drop.
        let dc = unsafe { GetDC(None) };
        if dc.is_invalid() {
            bail!("getting the screen device context failed");
        }
        Ok(Self(dc))
    }
}

impl Drop for ScreenDc {
    fn drop(&mut self) {
        // SAFETY: the DC came from GetDC(None) and is released once.
        unsafe { ReleaseDC(None, self.0) };
    }
}

/// A top-down 32-bit DIB selected into its own memory DC.
struct Dib {
    dc: HDC,
    bitmap: HBITMAP,
    old: HGDIOBJ,
    bits: *mut u8,
    w: u32,
    h: u32,
}

impl Dib {
    fn new(w: u32, h: u32) -> Result<Self> {
        if w == 0 || h == 0 || w > 32_768 || h > 32_768 {
            bail!("bad capture size {w}x{h}");
        }
        // SAFETY: a memory DC compatible with the screen; deleted in Drop
        // or below on failure.
        let dc = unsafe { CreateCompatibleDC(None) };
        if dc.is_invalid() {
            bail!("creating a memory device context failed");
        }
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w as i32,
                biHeight: -(h as i32), // negative: rows top to bottom
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `info` describes a plain 32-bit DIB; GDI allocates the
        // pixels and hands back their address in `bits`.
        let bitmap = match unsafe { CreateDIBSection(Some(dc), &info, DIB_RGB_COLORS, &mut bits, None, 0) } {
            Ok(b) if !bits.is_null() => b,
            Ok(b) => {
                // SAFETY: our own objects, freed once.
                unsafe {
                    let _ = DeleteObject(b.into());
                    let _ = DeleteDC(dc);
                }
                bail!("creating a capture bitmap failed");
            }
            Err(e) => {
                // SAFETY: our own DC, deleted once.
                let _ = unsafe { DeleteDC(dc) };
                return Err(super::failed("creating a capture bitmap", &e));
            }
        };
        // SAFETY: both are ours; the old object is put back in Drop.
        let old = unsafe { SelectObject(dc, bitmap.into()) };
        Ok(Self { dc, bitmap, old, bits: bits as *mut u8, w, h })
    }

    fn stride(&self) -> usize {
        self.w as usize * 4
    }

    /// The pixels, once GDI has finished drawing into them.
    fn data(&self) -> &[u8] {
        // SAFETY: drawing calls may be batched; this makes them land first.
        let _ = unsafe { GdiFlush() };
        // SAFETY: the DIB holds w*h*4 bytes at `bits` for as long as the
        // bitmap lives, which is as long as `self`.
        unsafe { std::slice::from_raw_parts(self.bits, self.stride() * self.h as usize) }
    }
}

impl Drop for Dib {
    fn drop(&mut self) {
        // SAFETY: our own DC and bitmap, each freed once, the bitmap after
        // it is deselected.
        unsafe {
            SelectObject(self.dc, self.old);
            let _ = DeleteObject(self.bitmap.into());
            let _ = DeleteDC(self.dc);
        }
    }
}

/// The virtual desktop: all monitors, (x, y, w, h).
fn virtual_screen() -> (i32, i32, i32, i32) {
    // SAFETY: plain metric queries.
    unsafe {
        (
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
            GetSystemMetrics(SM_CXVIRTUALSCREEN),
            GetSystemMetrics(SM_CYVIRTUALSCREEN),
        )
    }
}

/// A global region clipped to the virtual desktop, or None when off screen.
fn clip_to_screen((x, y, w, h): (i32, i32, u32, u32), (sx, sy, sw, sh): (i32, i32, i32, i32)) -> Option<(i32, i32, u32, u32)> {
    let x0 = x.max(sx);
    let y0 = y.max(sy);
    let x1 = x.saturating_add(w.min(i32::MAX as u32) as i32).min(sx + sw);
    let y1 = y.saturating_add(h.min(i32::MAX as u32) as i32).min(sy + sh);
    (x1 > x0 && y1 > y0).then(|| (x0, y0, (x1 - x0) as u32, (y1 - y0) as u32))
}

pub(super) fn capture_region(x: i32, y: i32, w: u32, h: u32) -> Result<RgbaImage> {
    let (x0, y0, cw, ch) =
        clip_to_screen((x, y, w, h), virtual_screen()).ok_or_else(|| anyhow!("region {x},{y} {w}x{h} is off screen"))?;
    let screen = ScreenDc::get()?;
    let dib = Dib::new(cw, ch)?;
    // SAFETY: both DCs are valid for the call; the DIB is cw x ch.
    unsafe { BitBlt(dib.dc, 0, 0, cw as i32, ch as i32, Some(screen.0), x0, y0, SRCCOPY | CAPTUREBLT) }
        .map_err(|e| super::failed("copying the screen", &e))?;
    bgra_to_rgba(dib.data(), dib.stride(), cw, ch)
}

/// Where a window-local crop (relative to the frame bounds) sits in a
/// PrintWindow image (which starts at the window rect, invisible resize
/// borders included). None when it doesn't fit.
fn crop_in_window_image(
    window_rect: (i32, i32, i32, i32),
    frame: (i32, i32, i32, i32),
    (x, y, w, h): (u32, u32, u32, u32),
) -> Option<(u32, u32, u32, u32)> {
    let dx = frame.0.checked_sub(window_rect.0)?;
    let dy = frame.1.checked_sub(window_rect.1)?;
    if dx < 0 || dy < 0 {
        return None;
    }
    let (cx, cy) = (x as i64 + dx as i64, y as i64 + dy as i64);
    let fits = cx + w as i64 <= window_rect.2 as i64 && cy + h as i64 <= window_rect.3 as i64;
    (fits && w > 0 && h > 0).then_some((cx as u32, cy as u32, w, h))
}

/// The window's size as the window itself sees it (its DPI awareness).
/// Smaller than its rect on screen when Windows stretches it.
fn own_size(id: isize) -> Option<(u32, u32)> {
    let h = toplevel::hwnd(id);
    let mut r = windows::Win32::Foundation::RECT::default();
    // SAFETY: switches this thread to the window's DPI awareness for one
    // query and back. A stale handle gives an invalid context, which the
    // switch refuses, and then the query fails too.
    let ok = unsafe {
        let old = SetThreadDpiAwarenessContext(GetWindowDpiAwarenessContext(h));
        let ok = GetWindowRect(h, &mut r).is_ok();
        if !old.is_invalid() {
            SetThreadDpiAwarenessContext(old);
        }
        ok
    };
    let (w, h) = (r.right - r.left, r.bottom - r.top);
    (ok && w > 0 && h > 0).then_some((w as u32, h as u32))
}

/// Polls PrintWindow at <= ~15 fps and reports a frame when the crop's
/// bytes hash differently from the last reported one.
pub(super) struct Stream {
    id: isize,
    dib: Dib,
    /// Frame-bounds size at open; a resize ends the stream.
    size: (i32, i32),
    /// Crop in window-image px.
    crop: (u32, u32, u32, u32),
    /// The window printed at its own size, when Windows stretches it on
    /// screen. Stretched into `dib` before the crop.
    small: Option<Dib>,
    last_hash: Option<u64>,
    next_fetch_at: Instant,
    frames_seen: u64,
    process_time: Duration,
}

impl Stream {
    pub(super) fn open(id: isize, size: (i32, i32), rect: (u32, u32, u32, u32)) -> Result<Self> {
        let (wr, frame) = Self::geometry(id).ok_or_else(|| anyhow!("the window is gone"))?;
        if (frame.2, frame.3) != size {
            bail!("the window changed size while opening");
        }
        let crop = crop_in_window_image(wr, frame, rect).ok_or_else(|| anyhow!("capture rect is outside the window"))?;
        let dib = Dib::new(wr.2 as u32, wr.3 as u32)?;
        let small = match own_size(id) {
            Some((w, h)) if (w, h) != (dib.w, dib.h) => Some(Dib::new(w, h)?),
            _ => None,
        };
        eprintln!(
            "translate: win32: stream open method=gdi buffer={}x{} scale=1.000{}",
            wr.2,
            wr.3,
            if small.is_some() { " stretched" } else { "" }
        );
        Ok(Self {
            id,
            dib,
            size,
            crop,
            small,
            last_hash: None,
            next_fetch_at: Instant::now(),
            frames_seen: 0,
            process_time: Duration::ZERO,
        })
    }

    /// Window rect and frame bounds, both (x, y, w, h).
    fn geometry(id: isize) -> Option<((i32, i32, i32, i32), (i32, i32, i32, i32))> {
        let wr = toplevel::rect_xywh(toplevel::window_rect(id)?);
        let frame = toplevel::frame_bounds(id).map(toplevel::rect_xywh).unwrap_or(wr);
        Some((wr, frame))
    }

    /// The crop's current bytes (BGRA), or None when the window can't be
    /// read as opened: closed, minimized or resized.
    fn fetch(&mut self) -> Result<Option<Vec<u8>>> {
        if !toplevel::exists(self.id) || toplevel::minimized(self.id) {
            return Ok(None);
        }
        let Some((wr, frame)) = Self::geometry(self.id) else { return Ok(None) };
        if (frame.2, frame.3) != self.size || (wr.2 as u32, wr.3 as u32) != (self.dib.w, self.dib.h) {
            return Ok(None);
        }
        let target = self.small.as_ref().unwrap_or(&self.dib);
        // SAFETY: a valid window handle (or a stale one, which fails) and
        // our own DC with a bitmap the window's size.
        let ok = unsafe { PrintWindow(toplevel::hwnd(self.id), target.dc, PRINT_WINDOW_FLAGS(PW_RENDERFULLCONTENT)) };
        if !ok.as_bool() {
            if !toplevel::exists(self.id) {
                return Ok(None);
            }
            bail!("PrintWindow failed");
        }
        if let Some(small) = &self.small {
            let (dw, dh) = (self.dib.w as i32, self.dib.h as i32);
            // SAFETY: both DCs are ours with their bitmaps selected; the
            // rects are the bitmaps' own sizes. HALFTONE needs the brush
            // origin set after it.
            let ok = unsafe {
                SetStretchBltMode(self.dib.dc, HALFTONE);
                let _ = SetBrushOrgEx(self.dib.dc, 0, 0, None);
                StretchBlt(self.dib.dc, 0, 0, dw, dh, Some(small.dc), 0, 0, small.w as i32, small.h as i32, SRCCOPY)
            };
            if !ok.as_bool() {
                bail!("stretching the window image failed");
            }
        }
        crop_rows(self.dib.data(), self.dib.stride(), self.crop)
            .map(Some)
            .ok_or_else(|| anyhow!("capture rect is outside the window image"))
    }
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
            let Some(data) = self.fetch()? else { return Ok(FrameEvent::Stopped) };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_are_clipped_to_the_virtual_desktop() {
        // Two monitors side by side, the left one at negative x.
        let screen = (-1920, 0, 3840, 1080);
        assert_eq!(clip_to_screen((100, 100, 400, 300), screen), Some((100, 100, 400, 300)));
        assert_eq!(clip_to_screen((-2000, -50, 200, 100), screen), Some((-1920, 0, 120, 50)));
        assert_eq!(clip_to_screen((1800, 1000, 400, 300), screen), Some((1800, 1000, 120, 80)));
        assert_eq!(clip_to_screen((1920, 0, 10, 10), screen), None);
        assert_eq!(clip_to_screen((0, 0, u32::MAX, u32::MAX), screen), Some((0, 0, 1920, 1080)));
    }

    #[test]
    fn crop_moves_by_the_invisible_border() {
        // Windows 10 style: 7 px resize borders left, right and bottom.
        let wr = (93, 50, 814, 607);
        let frame = (100, 50, 800, 600);
        assert_eq!(crop_in_window_image(wr, frame, (0, 0, 800, 600)), Some((7, 0, 800, 600)));
        assert_eq!(crop_in_window_image(wr, frame, (10, 20, 30, 40)), Some((17, 20, 30, 40)));
        // No DWM (Wine, or a borderless game): the two are the same.
        assert_eq!(crop_in_window_image(frame, frame, (10, 20, 30, 40)), Some((10, 20, 30, 40)));
        assert_eq!(crop_in_window_image(frame, frame, (790, 0, 20, 10)), None);
        assert_eq!(crop_in_window_image(frame, wr, (0, 0, 10, 10)), None);
    }
}
