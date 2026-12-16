// The region selector: a nearly transparent window over the whole virtual
// desktop takes the drag (so the game underneath gets no clicks), and four
// thin windows draw the outline, as on X11. None of them ever takes focus,
// so the game keeps it. Esc is a hotkey of the selector's thread for that
// reason, which also keeps it from the game, like the keyboard grab on X11.
// GetAsyncKeyState is the fallback when another program holds Esc.

use super::toplevel;
use anyhow::{Result, bail};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{COLORREF, ERROR_CLASS_ALREADY_EXISTS, GetLastError, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::Graphics::Gdi::{BLACK_BRUSH, CreateSolidBrush, DeleteObject, GetStockObject, HBRUSH};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, MOD_NOREPEAT, RegisterHotKey, ReleaseCapture, SetCapture, UnregisterHotKey, VK_ESCAPE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetSystemMetrics, HWND_TOPMOST, IDC_CROSS,
    LWA_ALPHA, LoadCursorW, MA_NOACTIVATE, MSG, MsgWaitForMultipleObjects, PM_REMOVE, PeekMessageW, QS_ALLINPUT,
    RegisterClassExW, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SW_SHOWNOACTIVATE,
    SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW, SetLayeredWindowAttributes, SetWindowPos, ShowWindow, UnregisterClassW,
    WINDOW_EX_STYLE, WM_HOTKEY, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MBUTTONDOWN, WM_MOUSEACTIVATE, WM_MOUSEMOVE, WM_QUIT,
    WM_RBUTTONDOWN, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};
use windows::core::{PCWSTR, w};

/// Outline colour (as COLORREF, 0x00BBGGRR: the X11 selector's red) and
/// thickness, and the smallest drag that counts as a selection (px).
const SELECT_COLOR: u32 = 0x004D_4DF2;
const SELECT_LINE: i32 = 2;
const SELECT_MIN: i32 = 8;
/// How often Esc is checked while no message arrives.
const KEY_POLL: Duration = Duration::from_millis(15);
/// How often the selector puts itself back on top.
const RAISE_EVERY: Duration = Duration::from_millis(250);
/// Id of the Esc hotkey, on the selector's thread only.
const ESC_HOTKEY: i32 = 0x7e5c;

const COVER_CLASS: PCWSTR = w!("translate-select-cover");
const EDGE_CLASS: PCWSTR = w!("translate-select-edge");

/// One selector at a time per process (they would share window classes).
static OPEN: AtomicBool = AtomicBool::new(false);

unsafe extern "system" fn window_proc(window: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if msg == WM_MOUSEACTIVATE {
        return LRESULT(MA_NOACTIVATE as isize);
    }
    // SAFETY: forwards the arguments the system gave us.
    unsafe { DefWindowProcW(window, msg, wparam, lparam) }
}

/// The selector's windows and classes, all gone on drop.
struct Selector {
    instance: HINSTANCE,
    classes: Vec<PCWSTR>,
    cover: Option<HWND>,
    edges: Vec<HWND>,
}

impl Selector {
    /// Ok(true) when the class was new and took `brush`, Ok(false) when
    /// it was there already (the caller still owns `brush`).
    fn register(&mut self, name: PCWSTR, brush: HBRUSH, cross: bool) -> Result<bool> {
        let cursor = if cross {
            // SAFETY: a system cursor; shared, never freed.
            unsafe { LoadCursorW(None, IDC_CROSS) }.unwrap_or_default()
        } else {
            Default::default()
        };
        let class = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: self.instance,
            hCursor: cursor,
            hbrBackground: brush,
            lpszClassName: name,
            ..Default::default()
        };
        // SAFETY: a complete class description; the name is a static.
        let mut took = true;
        if unsafe { RegisterClassExW(&class) } == 0 {
            // SAFETY: plain query, right after the failing call.
            let code = unsafe { GetLastError() };
            if code != ERROR_CLASS_ALREADY_EXISTS {
                bail!("registering the selector window failed ({})", code.0);
            }
            took = false;
        }
        // From here the class owns its brush (UnregisterClassW frees it).
        self.classes.push(name);
        Ok(took)
    }

    fn create(&self, class: PCWSTR, ex: WINDOW_EX_STYLE, (x, y, w, h): (i32, i32, i32, i32)) -> Result<HWND> {
        // SAFETY: a registered class of ours; no parent, menu or params.
        unsafe { CreateWindowExW(ex, class, w!(""), WS_POPUP, x, y, w, h, None, None, Some(self.instance), None) }
            .map_err(|e| super::failed("creating the selector window", &e))
    }
}

impl Drop for Selector {
    fn drop(&mut self) {
        // SAFETY: our own windows and classes, each destroyed once; capture
        // is released whether or not we hold it.
        unsafe {
            let _ = ReleaseCapture();
            for &edge in &self.edges {
                let _ = DestroyWindow(edge);
            }
            if let Some(cover) = self.cover {
                let _ = DestroyWindow(cover);
            }
            for &class in &self.classes {
                let _ = UnregisterClassW(class, Some(self.instance));
            }
        }
        OPEN.store(false, Ordering::Release);
    }
}

/// (x, y, w, h) spanned by two corners.
fn span(a: (i32, i32), b: (i32, i32)) -> (i32, i32, i32, i32) {
    (a.0.min(b.0), a.1.min(b.1), (a.0 - b.0).abs(), (a.1 - b.1).abs())
}

/// The four outline bars of a rect: top, bottom, left, right.
fn outline((x, y, w, h): (i32, i32, i32, i32), t: i32) -> [(i32, i32, i32, i32); 4] {
    let bar = |(bx, by, bw, bh): (i32, i32, i32, i32)| (bx, by.max(y), bw.max(1), bh.max(1));
    [bar((x, y, w, t)), bar((x, y + h - t, w, t)), bar((x, y, t, h)), bar((x + w - t, y, t, h))]
}

/// The `set-region` text for a finished drag, None when it is too small.
fn picked(from: (i32, i32), to: (i32, i32)) -> Option<String> {
    let (x, y, w, h) = span(from, to);
    (w >= SELECT_MIN && h >= SELECT_MIN).then(|| format!("{x},{y} {w}x{h}"))
}

/// Esc is down, or was pressed since the last call (a quick tap can fall
/// between two polls).
fn escape_pressed() -> bool {
    // SAFETY: plain key state query.
    (unsafe { GetAsyncKeyState(VK_ESCAPE.0 as i32) } as u16) & 0x8001 != 0
}

pub(super) fn select_region() -> Result<Option<String>> {
    if OPEN.swap(true, Ordering::Acquire) {
        bail!("a region selection is already open");
    }
    // SAFETY: the module handle of this exe; never freed.
    let instance: HINSTANCE = match unsafe { GetModuleHandleW(None) } {
        Ok(module) => module.into(),
        Err(e) => {
            OPEN.store(false, Ordering::Release);
            return Err(super::failed("getting the module handle", &e));
        }
    };
    let mut sel = Selector { instance, classes: Vec::new(), cover: None, edges: Vec::new() };
    // SAFETY: a stock brush, never freed.
    let black = HBRUSH(unsafe { GetStockObject(BLACK_BRUSH) }.0);
    sel.register(COVER_CLASS, black, true)?;
    // SAFETY: a plain brush, owned by the class once registered.
    let red = unsafe { CreateSolidBrush(COLORREF(SELECT_COLOR)) };
    let took = sel.register(EDGE_CLASS, red, false);
    if !matches!(took, Ok(true)) {
        // SAFETY: the class did not take the brush, so it is still ours.
        let _ = unsafe { DeleteObject(red.into()) };
    }
    took?;

    // SAFETY: plain metric queries.
    let screen = unsafe {
        (
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
            GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1),
            GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1),
        )
    };
    let quiet = WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
    let cover = sel.create(COVER_CLASS, quiet | WS_EX_LAYERED, screen)?;
    sel.cover = Some(cover);
    for _ in 0..4 {
        let edge = sel.create(EDGE_CLASS, quiet, (-8, -8, 1, 1))?;
        sel.edges.push(edge);
    }
    // Alpha 1, not 0: a fully transparent layered window lets clicks
    // through to the game.
    // SAFETY: our own layered window.
    unsafe { SetLayeredWindowAttributes(cover, COLORREF(0), 1, LWA_ALPHA) }
        .map_err(|e| super::failed("setting up the selector window", &e))?;
    // SAFETY: our own window; shown without taking focus.
    unsafe {
        let _ = ShowWindow(cover, SW_SHOWNOACTIVATE);
        let _ = SetWindowPos(cover, Some(HWND_TOPMOST), screen.0, screen.1, screen.2, screen.3, SWP_NOACTIVATE);
    }

    // SAFETY: a hotkey of this thread, without a window. Unregistered
    // below on this same thread.
    let esc_hotkey = unsafe { RegisterHotKey(None, ESC_HOTKEY, MOD_NOREPEAT, VK_ESCAPE.0 as u32) }.is_ok();
    // An Esc pressed before the selector opened doesn't count.
    let _ = escape_pressed();
    let mut start: Option<(i32, i32)> = None;
    let mut last_raise = Instant::now();
    let result = 'select: loop {
        let mut msg = MSG::default();
        // SAFETY: drains this thread's queue into a local MSG.
        while unsafe { PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE) }.as_bool() {
            let at = (msg.pt.x, msg.pt.y);
            match msg.message {
                WM_QUIT => break 'select None,
                WM_LBUTTONDOWN if msg.hwnd == cover => {
                    start = Some(at);
                    // SAFETY: our own window; keeps the drag ours even over
                    // the outline bars.
                    unsafe { SetCapture(cover) };
                }
                WM_RBUTTONDOWN | WM_MBUTTONDOWN => break 'select None,
                WM_HOTKEY if msg.wParam.0 == ESC_HOTKEY as usize => break 'select None,
                WM_MOUSEMOVE => {
                    if let Some(from) = start {
                        for (&edge, (x, y, w, h)) in sel.edges.iter().zip(outline(span(from, at), SELECT_LINE)) {
                            // SAFETY: our own window, moved without
                            // activating it.
                            let _ = unsafe {
                                SetWindowPos(edge, Some(HWND_TOPMOST), x, y, w, h, SWP_NOACTIVATE | SWP_SHOWWINDOW)
                            };
                        }
                    }
                }
                WM_LBUTTONUP => {
                    if let Some(from) = start {
                        break 'select picked(from, at);
                    }
                }
                _ => {}
            }
            // SAFETY: a message this thread just received.
            unsafe { DispatchMessageW(&msg) };
        }
        if escape_pressed() {
            break None;
        }
        // The selector may have been closed from outside (session end).
        if !toplevel::exists(cover.0 as isize) {
            break None;
        }
        // The overlay puts itself back on top every second; the selector
        // has to stay above it to get the drag.
        if last_raise.elapsed() >= RAISE_EVERY {
            last_raise = Instant::now();
            let keep = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE;
            for &window in std::iter::once(&cover).chain(&sel.edges) {
                // SAFETY: our own window, restacked without activating it.
                let _ = unsafe { SetWindowPos(window, Some(HWND_TOPMOST), 0, 0, 0, 0, keep) };
            }
        }
        // SAFETY: no handles; wakes on input or after KEY_POLL.
        unsafe { MsgWaitForMultipleObjects(None, false, KEY_POLL.as_millis() as u32, QS_ALLINPUT) };
    };
    if esc_hotkey {
        // SAFETY: the hotkey this thread registered above.
        let _ = unsafe { UnregisterHotKey(None, ESC_HOTKEY) };
    }
    drop(sel);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drag_gives_a_region_in_any_direction() {
        assert_eq!(picked((100, 50), (400, 250)).as_deref(), Some("100,50 300x200"));
        assert_eq!(picked((400, 250), (100, 50)).as_deref(), Some("100,50 300x200"));
        // Left of the primary monitor.
        assert_eq!(picked((-1900, 10), (-1500, 300)).as_deref(), Some("-1900,10 400x290"));
        // Too small to be meant.
        assert_eq!(picked((10, 10), (17, 300)), None);
        assert_eq!(picked((10, 10), (10, 10)), None);
    }

    #[test]
    fn outline_bars_hug_the_rect() {
        let bars = outline((10, 20, 100, 50), 2);
        assert_eq!(bars, [(10, 20, 100, 2), (10, 68, 100, 2), (10, 20, 2, 50), (108, 20, 2, 50)]);
        // A zero-height drag still gives windows of at least 1 px.
        assert!(outline((10, 20, 0, 0), 2).iter().all(|b| b.2 >= 1 && b.3 >= 1));
    }
}
