// Windows backend: Win32 for windows, monitors, focus, the region selector
// and the clipboard; Windows.Graphics.Capture for a window's own pixels,
// with GDI (`PrintWindow`) as the fallback. Coordinates are physical
// pixels of the virtual desktop (the process is per-monitor DPI aware).
//
// HWNDs, pids, titles, classes and exe names never reach a log or an
// error: failures carry the API's error code only.

mod capture_gdi;
mod capture_wgc;
mod clipboard;
mod monitors;
mod select;
pub mod surface;
mod toplevel;

use super::{EVENT_TICK, Event, FOCUS_SETTLE, FrameStream, MONITOR_SETTLE, Output, Platform, Window, pick_topmost};
use anyhow::{Result, anyhow, bail};
use image::RgbaImage;
use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Minimum spacing between frame fetches (~15 fps), as on X11.
const FRAME_INTERVAL: Duration = Duration::from_micros(66_667);
/// Longest single sleep in a stream, so `should_continue` is checked often.
const POLL_SLICE: Duration = Duration::from_millis(100);
/// How often `watch` compares the monitor layout (no event to listen to
/// without a window of our own).
const MONITOR_POLL: Duration = Duration::from_secs(2);

pub struct Win32 {
    /// Title of each window as first seen, as on X11: the cast key of a
    /// game must not move when its title does. Memory only; pruned to the
    /// windows that still exist.
    titles: Mutex<HashMap<isize, String>>,
}

impl Win32 {
    pub fn new() -> Self {
        Self { titles: Mutex::new(HashMap::new()) }
    }

    fn first_title(&self, id: isize, current: impl FnOnce() -> String) -> String {
        let mut titles = self.titles.lock().unwrap_or_else(PoisonError::into_inner);
        titles.entry(id).or_insert_with(current).clone()
    }

    fn forget_titles_except(&self, alive: &[isize]) {
        let mut titles = self.titles.lock().unwrap_or_else(PoisonError::into_inner);
        titles.retain(|id, _| alive.contains(id));
    }

    fn describe(&self, id: isize) -> Option<Window> {
        let (x, y, w, h) = toplevel::bounds(id)?;
        if w <= 0 || h <= 0 {
            return None;
        }
        Some(Window {
            identifier: toplevel::identifier(id),
            x,
            y,
            w,
            h,
            class: toplevel::class(id),
            initial_title: self.first_title(id, || toplevel::title(id)),
        })
    }
}

impl Platform for Win32 {
    fn name(&self) -> &'static str {
        "windows"
    }

    /// Hidden, minimized, cloaked (another virtual desktop, a suspended
    /// app), tool and click-through windows, the desktop, the taskbar and
    /// this process's own windows are skipped; among the windows covering
    /// at least half as much of the region as the best one, the topmost
    /// wins. Console windows count only when no other window is there.
    fn window_for_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<Window> {
        let stacking = toplevel::stacking();
        self.forget_titles_except(&stacking);
        let own = toplevel::own_pid();
        let mut cands: Vec<(isize, i64, bool)> = Vec::new();
        // EnumWindows goes top to bottom; pick_topmost wants bottom first.
        for &id in stacking.iter().rev() {
            let traits = toplevel::traits(id, own);
            if !toplevel::is_candidate(&traits) {
                continue;
            }
            let Some((wx, wy, ww, wh)) = toplevel::bounds(id) else { continue };
            let iw = ((x + w as i32).min(wx + ww) - x.max(wx)).max(0) as i64;
            let ih = ((y + h as i32).min(wy + wh) - y.max(wy)).max(0) as i64;
            if iw * ih > 0 {
                cands.push((id, iw * ih, toplevel::is_terminal(&traits)));
            }
        }
        // The console a command was typed in is often in front of the game
        // just then: take a terminal only when nothing else is there.
        if cands.iter().any(|c| !c.2) {
            cands.retain(|c| !c.2);
        }
        let areas: Vec<i64> = cands.iter().map(|c| c.1).collect();
        pick_topmost(&areas)
            .and_then(|i| self.describe(cands[i].0))
            .ok_or_else(|| anyhow!("no visible window overlaps region {x},{y} {w}x{h}"))
    }

    /// The foreground window, unless it is one of ours.
    fn focused_window(&self) -> Result<Window> {
        let id = toplevel::foreground_foreign().ok_or_else(|| anyhow!("no focused window"))?;
        self.describe(id).ok_or_else(|| anyhow!("no focused window"))
    }

    /// "Focused" is the monitor of the foreground window, else the one
    /// under the cursor, else the primary.
    fn outputs(&self) -> Result<Vec<Output>> {
        monitors::outputs()
    }

    fn overlay_outputs(&self, _namespace: &str) -> Result<Vec<String>> {
        bail!("no layer surfaces on Windows")
    }

    /// Polls: the foreground window every tick, the monitor layout every
    /// MONITOR_POLL. Returns only when `sink` says so.
    fn watch(&self, sink: &mut dyn FnMut(Event) -> bool) {
        let mut last_focus = toplevel::foreground_foreign();
        let mut last_layout = monitors::layout().ok();
        let mut next_layout_check = Instant::now() + MONITOR_POLL;
        let mut monitors_due: Option<Instant> = None;
        let mut focus_due: Option<Instant> = None;
        loop {
            std::thread::sleep(EVENT_TICK);
            let now = Instant::now();
            // Focus on nothing or on one of our own windows (settings,
            // the selector) is never a reason to pause.
            if let Some(focus) = toplevel::foreground_foreign() {
                if last_focus != Some(focus) {
                    last_focus = Some(focus);
                    focus_due = Some(now + FOCUS_SETTLE);
                }
            }
            if now >= next_layout_check {
                next_layout_check = now + MONITOR_POLL;
                let layout = monitors::layout().ok();
                if layout != last_layout {
                    last_layout = layout;
                    monitors_due = Some(now + MONITOR_SETTLE);
                }
            }
            if monitors_due.is_some_and(|due| now >= due) {
                monitors_due = None;
                if !sink(Event::OutputsChanged) {
                    return;
                }
            }
            if focus_due.is_some_and(|due| now >= due) {
                focus_due = None;
                if !sink(Event::FocusChanged) {
                    return;
                }
            }
        }
    }

    /// Windows.Graphics.Capture, so windows above it (the overlay
    /// included) are never in the picture. If it can't be used here
    /// (Windows 10 before 1903, Wine, a failure), `PrintWindow` from then
    /// on. `TRANSLATE_CAPTURE=gdi` asks for `PrintWindow` right away.
    fn open_stream(&self, win: &Window, local_rect: (u32, u32, u32, u32)) -> Result<Box<dyn FrameStream>> {
        let id = toplevel::parse_identifier(&win.identifier).ok_or_else(|| anyhow!("not a window handle"))?;
        if !toplevel::exists(id) {
            bail!("the window is gone");
        }
        if toplevel::minimized(id) {
            bail!("the window is minimized");
        }
        let (_, _, ww, wh) = toplevel::bounds(id).ok_or_else(|| anyhow!("the window is gone"))?;
        let rect = clip_local(local_rect, (ww, wh)).ok_or_else(|| anyhow!("capture rect is outside the window"))?;
        if capture_wgc::wanted(id) {
            match capture_wgc::Stream::open(id, (ww, wh), rect) {
                Ok(stream) => return Ok(Box::new(stream)),
                Err(e) => capture_wgc::fall_back(&e),
            }
        }
        Ok(Box::new(capture_gdi::Stream::open(id, (ww, wh), rect)?))
    }

    /// BitBlt from the screen, clipped to the virtual desktop.
    fn capture_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<RgbaImage> {
        capture_gdi::capture_region(x, y, w, h)
    }

    /// A see-through window over the whole desktop takes the drag; it never
    /// takes focus. Right click or Esc cancels, as does a drag smaller than
    /// SELECT_MIN px.
    fn select_region(&self) -> Result<Option<String>> {
        select::select_region()
    }

    /// CF_UNICODETEXT plus the formats that keep it out of clipboard
    /// history, cloud clipboard and clipboard monitors.
    fn copy_sensitive(&self, text: &str) -> Result<()> {
        clipboard::copy_sensitive(text)
    }
}

/// A window-local rect clipped to a window of `size`, or None when nothing
/// of it is inside.
fn clip_local((x, y, w, h): (u32, u32, u32, u32), (ww, wh): (i32, i32)) -> Option<(u32, u32, u32, u32)> {
    let (ww, wh) = (ww.max(0) as u32, wh.max(0) as u32);
    let rect = (x.min(ww), y.min(wh), w.min(ww.saturating_sub(x)), h.min(wh.saturating_sub(y)));
    (rect.2 > 0 && rect.3 > 0).then_some(rect)
}

/// Copy a `w`x`h` block of BGRA (or BGRX) rows `stride` bytes apart into
/// RGBA. Alpha is made opaque: GDI and DWM leave it undefined.
fn bgra_to_rgba(data: &[u8], stride: usize, w: u32, h: u32) -> Result<RgbaImage> {
    let row = w as usize * 4;
    let need = if h == 0 { 0 } else { stride * (h as usize - 1) + row };
    if stride < row || data.len() < need {
        bail!("short image ({} of {need} bytes)", data.len());
    }
    let mut out = Vec::with_capacity(row * h as usize);
    for y in 0..h as usize {
        for px in data[y * stride..y * stride + row].chunks_exact(4) {
            out.extend_from_slice(&[px[2], px[1], px[0], 255]);
        }
    }
    RgbaImage::from_raw(w, h, out).ok_or_else(|| anyhow!("image buffer size mismatch"))
}

/// The BGRA bytes of a `rect` inside a buffer of rows `stride` bytes apart,
/// packed (what gets hashed and decoded).
fn crop_rows(data: &[u8], stride: usize, (x, y, w, h): (u32, u32, u32, u32)) -> Option<Vec<u8>> {
    let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
    let mut out = Vec::with_capacity(w * h * 4);
    for row in y..y + h {
        let start = row * stride + x * 4;
        out.extend_from_slice(data.get(start..start + w * 4)?);
    }
    Some(out)
}

/// A Win32 or WinRT failure as the call and its code only (the system text
/// can be localized, and the code is what can be looked up).
fn failed(what: &str, e: &windows::core::Error) -> anyhow::Error {
    anyhow!("{what} failed (0x{:08X})", e.code().0 as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_bgra_with_stride() {
        // Two rows of one pixel, padded to 8 bytes a row.
        let data = [1, 2, 3, 0, 9, 9, 9, 9, 4, 5, 6, 7];
        let img = bgra_to_rgba(&data, 8, 1, 2).unwrap();
        assert_eq!(img.as_raw(), &[3, 2, 1, 255, 6, 5, 4, 255]);
        assert!(bgra_to_rgba(&data, 8, 1, 3).is_err());
        assert!(bgra_to_rgba(&data, 2, 1, 1).is_err());
        assert_eq!(bgra_to_rgba(&[], 4, 0, 0).unwrap().len(), 0);
    }

    #[test]
    fn crops_rows_out_of_a_buffer() {
        // 3x2 buffer, pixel value = its index.
        let data: Vec<u8> = (0..6u8).flat_map(|i| [i; 4]).collect();
        assert_eq!(crop_rows(&data, 12, (1, 0, 2, 2)).unwrap(), [[1u8; 4], [2; 4], [4; 4], [5; 4]].concat());
        assert_eq!(crop_rows(&data, 12, (2, 1, 1, 1)).unwrap(), vec![5; 4]);
        assert!(crop_rows(&data, 12, (2, 1, 2, 1)).is_none());
    }

    #[test]
    fn local_rect_is_clipped_to_the_window() {
        assert_eq!(clip_local((0, 0, 100, 50), (800, 600)), Some((0, 0, 100, 50)));
        assert_eq!(clip_local((750, 580, 100, 50), (800, 600)), Some((750, 580, 50, 20)));
        assert_eq!(clip_local((800, 0, 10, 10), (800, 600)), None);
        assert_eq!(clip_local((0, 0, 10, 10), (0, 0)), None);
    }

    /// These open a window and use the clipboard, so they only run when
    /// asked for (`--ignored`), on a desktop nobody is using (Wine on Xvfb).
    mod desktop {
        use super::super::*;
        use crate::platform::FrameEvent;
        use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, WPARAM};
        use windows::Win32::Graphics::Gdi::{CreateSolidBrush, UpdateWindow};
        use windows::Win32::System::DataExchange::{CloseClipboard, GetClipboardData, IsClipboardFormatAvailable, OpenClipboard, RegisterClipboardFormatW};
        use windows::Win32::System::LibraryLoader::GetModuleHandleW;
        use windows::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, MSG, PM_REMOVE, PeekMessageW,
            RegisterClassExW, SW_SHOWNOACTIVATE, ShowWindow, WNDCLASSEXW, WS_EX_TOPMOST, WS_POPUP,
        };
        use windows::core::w;

        unsafe extern "system" fn plain(window: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
            // SAFETY: forwards what the system gave us.
            unsafe { DefWindowProcW(window, msg, wparam, lparam) }
        }

        /// A topmost red 160x90 window of this process at (40, 40).
        fn red_window() -> HWND {
            // SAFETY: test-only window setup; the class lives as long as
            // the process, the window is destroyed by the caller.
            unsafe {
                let instance = GetModuleHandleW(None).unwrap().into();
                let class = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(plain),
                    hInstance: instance,
                    hbrBackground: CreateSolidBrush(COLORREF(0x0000_00FF)),
                    lpszClassName: w!("translate-test-red"),
                    ..Default::default()
                };
                RegisterClassExW(&class);
                let hwnd = CreateWindowExW(
                    WS_EX_TOPMOST,
                    w!("translate-test-red"),
                    w!(""),
                    WS_POPUP,
                    40,
                    40,
                    160,
                    90,
                    None,
                    None,
                    Some(instance),
                    None,
                )
                .unwrap();
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                let _ = UpdateWindow(hwnd);
                let until = Instant::now() + Duration::from_millis(500);
                let mut msg = MSG::default();
                while Instant::now() < until {
                    while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                        DispatchMessageW(&msg);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                hwnd
            }
        }

        #[test]
        #[ignore]
        fn own_window_is_skipped_but_can_be_printed_and_shot() {
            let hwnd = red_window();
            let id = hwnd.0 as isize;
            let platform = Win32::new();
            if let Ok(win) = platform.window_for_region(60, 60, 10, 10) {
                assert!(win.identifier != toplevel::identifier(id), "picked a window of this process");
            }
            let (_, _, w, h) = toplevel::bounds(id).unwrap();
            assert_eq!((w, h), (160, 90));
            let mut stream = capture_gdi::Stream::open(id, (w, h), (10, 20, 100, 50)).unwrap();
            match stream.next_event(Duration::from_secs(1), &|| true).unwrap() {
                FrameEvent::Changed(img) => {
                    assert_eq!(img.dimensions(), (100, 50));
                    assert_eq!(img.get_pixel(50, 25).0, [255, 0, 0, 255]);
                }
                _ => panic!("no first frame"),
            }
            // Same pixels: nothing new to report.
            assert!(matches!(stream.next_event(Duration::from_millis(300), &|| true).unwrap(), FrameEvent::Unchanged));
            let shot = platform.capture_region(40, 40, 160, 90).unwrap();
            assert_eq!(shot.get_pixel(80, 45).0, [255, 0, 0, 255]);
            // SAFETY: our own window.
            unsafe { DestroyWindow(hwnd).unwrap() };
            // A closed window stops the stream.
            assert!(matches!(stream.next_event(Duration::from_millis(300), &|| true).unwrap(), FrameEvent::Stopped));
        }

        #[test]
        #[ignore]
        fn copied_text_carries_the_privacy_formats() {
            Win32::new().copy_sensitive("訳 test").unwrap();
            // SAFETY: test-only clipboard read; closed below.
            unsafe {
                OpenClipboard(None).unwrap();
                for name in [w!("ExcludeClipboardContentFromMonitorProcessing"), w!("CanIncludeInClipboardHistory"), w!("CanUploadToCloudClipboard")] {
                    assert!(IsClipboardFormatAvailable(RegisterClipboardFormatW(name)).is_ok());
                }
                let data = GetClipboardData(13).unwrap(); // CF_UNICODETEXT
                let block = windows::Win32::Foundation::HGLOBAL(data.0);
                let len = GlobalSize(block) / 2;
                let ptr = GlobalLock(block) as *const u16;
                let units = std::slice::from_raw_parts(ptr, len);
                let text = String::from_utf16_lossy(&units[..units.iter().position(|&u| u == 0).unwrap()]);
                let _ = GlobalUnlock(block);
                CloseClipboard().unwrap();
                assert_eq!(text, "訳 test");
            }
        }
    }
}
