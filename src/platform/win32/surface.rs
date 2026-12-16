// The overlay's HWND: styles, region, z-order, placement, DPI. All take the
// HWND as `iced::window::raw_id` gives it.
//
// winit owns the window. Its own show activates, and it rewrites
// GWL_STYLE and GWL_EXSTYLE from its flags whenever one changes. So the
// window is created hidden and shown here without activation, and a
// subclass keeps our extended styles through any rewrite and refuses
// activation by the mouse.
//
// See-through: the window region is the shape's visible rects, so the
// rest of the window does not exist on screen (any renderer, no per-pixel
// alpha). Click-through: the whole window is WS_EX_TRANSPARENT, which with
// WS_EX_LAYERED sends clicks to whatever is below in any process. A
// tracker thread clears it only while the cursor is over an input rect
// (the ring, boxes being selected), so boxes never take a game's clicks.
//
// HWNDs never reach a log: failures carry the error code only.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;
use windows::Win32::Foundation::{COLORREF, GetLastError, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    ClientToScreen, CombineRgn, CreateRectRgn, DeleteObject, HRGN, RGN_OR, SetWindowRgn,
};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_LBUTTON, VK_MBUTTON, VK_RBUTTON};
use windows::Win32::UI::Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass};
use windows::Win32::UI::WindowsAndMessaging::{
    GWL_EXSTYLE, GWL_STYLE, GetCursorPos, GetWindowLongPtrW, GetWindowRect, HWND_TOPMOST, IsWindow, LWA_ALPHA, MA_NOACTIVATE,
    PostMessageW, RegisterWindowMessageW, STYLESTRUCT, SW_SHOWNOACTIVATE, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE,
    SWP_NOOWNERZORDER, SWP_NOSIZE, SWP_NOZORDER, SetCursorPos, SetLayeredWindowAttributes, SetWindowLongPtrW, SetWindowPos,
    ShowWindow, WINDOWPOS, WM_MOUSEACTIVATE, WM_NCDESTROY, WM_STYLECHANGING, WM_WINDOWPOSCHANGING,
    WS_EX_APPWINDOW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT, WS_VISIBLE,
};
use windows::core::w;

type Rect = (i32, i32, i32, i32);

/// Extended styles the overlay always has, whatever winit writes.
const KEPT: u32 = WS_EX_LAYERED.0 | WS_EX_NOACTIVATE.0 | WS_EX_TOOLWINDOW.0;
const SUBCLASS_ID: usize = 0x7472_616e;
/// The cursor tracker's poll interval (about 60 Hz).
const TRACK_EVERY: Duration = Duration::from_millis(16);

/// What we know of one overlay window. Keyed by HWND.
#[derive(Default)]
struct Surface {
    /// Rects that take the pointer, client px.
    input: Vec<Rect>,
    /// The region as last asked for (None = never set).
    visible: Option<Vec<Rect>>,
    /// Subclassed and shown.
    prepared: bool,
    /// WS_EX_TRANSPARENT cleared (the cursor is over an input rect).
    takes_input: bool,
}

static SURFACES: LazyLock<Mutex<HashMap<isize, Surface>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static TRACKING: AtomicBool = AtomicBool::new(false);

fn surfaces() -> MutexGuard<'static, HashMap<isize, Surface>> {
    SURFACES.lock().unwrap_or_else(PoisonError::into_inner)
}

fn hwnd(raw: u64) -> HWND {
    HWND(raw as isize as *mut c_void)
}

fn key(h: HWND) -> isize {
    h.0 as isize
}

fn last_error() -> u32 {
    // SAFETY: reads this thread's last-error value.
    unsafe { GetLastError() }.0
}

/// Posted by the tracker. wparam 1 = the cursor is over an input rect.
fn hit_message() -> u32 {
    static MSG: OnceLock<u32> = OnceLock::new();
    // SAFETY: a static wide string. A registered message can't clash with
    // winit's own.
    *MSG.get_or_init(|| unsafe { RegisterWindowMessageW(w!("translate-overlay-hit")) })
}

/// Once, right after the window exists. UI thread only.
pub fn prepare(raw: u64) {
    let h = hwnd(raw);
    let _ = hit_message();
    // SAFETY: `h` is a live window owned by this thread (iced::window::run).
    let subclassed = unsafe { SetWindowSubclass(h, Some(subclass), SUBCLASS_ID, 0) }.as_bool();
    if !subclassed {
        // Shown anyway, but click-through all over: nothing would undo it.
        eprintln!("translate: overlay subclass failed (error {})", last_error());
    }
    let visible = {
        let mut all = surfaces();
        let s = all.entry(key(h)).or_default();
        // Only a subclassed window is tracked, and only its WM_NCDESTROY
        // removes the entry again.
        s.prepared = subclassed;
        s.takes_input = false;
        s.visible.clone().unwrap_or_default()
    };
    // SAFETY: as above. The subclass sees this change and adds the same bits.
    unsafe {
        let ex = GetWindowLongPtrW(h, GWL_EXSTYLE) as u32;
        SetWindowLongPtrW(h, GWL_EXSTYLE, (ex | KEPT | WS_EX_TRANSPARENT.0) as isize);
        // A layered window shows nothing until it has attributes or a bitmap.
        if let Err(e) = SetLayeredWindowAttributes(h, COLORREF(0), 255, LWA_ALPHA) {
            eprintln!("translate: overlay layered attributes failed ({})", e.code());
        }
        let _ = SetWindowPos(h, None, 0, 0, 0, 0, SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
    }
    // The shape first, so the whole window never flashes up.
    apply_region(h, &visible);
    // SAFETY: as above.
    unsafe {
        let _ = ShowWindow(h, SW_SHOWNOACTIVATE);
    }
    raise(raw);
    if subclassed {
        start_tracker();
    }
}

/// Show only `visible` of the window and let only `input` take clicks.
/// Rects are (x, y, w, h) in window px.
pub fn set_shape(raw: u64, visible: &[(i32, i32, i32, i32)], input: &[(i32, i32, i32, i32)]) {
    let h = hwnd(raw);
    {
        let mut all = surfaces();
        // Entries of windows that closed before `prepare` (no subclass to
        // remove them) go here.
        // SAFETY: IsWindow takes any value.
        all.retain(|&k, s| s.prepared || unsafe { IsWindow(Some(HWND(k as *mut c_void))) }.as_bool());
        let s = all.entry(key(h)).or_default();
        s.input = input.to_vec();
        s.visible = Some(visible.to_vec());
    }
    apply_region(h, visible);
}

/// Put the window back on top (topmost band, without activating it).
pub fn raise(raw: u64) {
    let flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER;
    // SAFETY: plain call on our window. Never shows or activates it.
    let _ = unsafe { SetWindowPos(hwnd(raw), Some(HWND_TOPMOST), 0, 0, 0, 0, flags) };
}

/// The cursor in physical screen px.
pub fn pointer() -> Option<(i32, i32)> {
    let mut p = POINT::default();
    // SAFETY: writes to a local.
    unsafe { GetCursorPos(&mut p) }.ok()?;
    Some((p.x, p.y))
}

/// Move and resize, in physical screen px.
pub fn place(raw: u64, x: i32, y: i32, w: i32, h: i32) {
    // SAFETY: plain call on our window.
    if let Err(e) = unsafe { SetWindowPos(hwnd(raw), None, x, y, w, h, SWP_NOZORDER | SWP_NOACTIVATE) } {
        eprintln!("translate: overlay placement failed ({})", e.code());
    }
}

/// The window's monitor scale (1.0 at 96 DPI).
pub fn dpi_scale(raw: u64) -> f32 {
    // SAFETY: plain query on our window.
    match unsafe { GetDpiForWindow(hwnd(raw)) } {
        0 => 1.0,
        dpi => dpi as f32 / 96.0,
    }
}

/// Client px to window px (the region is in window px). Zero for winit's
/// undecorated windows, but cheap to be sure of.
fn client_offset(h: HWND) -> (i32, i32) {
    let mut origin = POINT::default();
    let mut frame = RECT::default();
    // SAFETY: both write to locals.
    let ok = unsafe { ClientToScreen(h, &mut origin).as_bool() && GetWindowRect(h, &mut frame).is_ok() };
    if ok { (origin.x - frame.left, origin.y - frame.top) } else { (0, 0) }
}

/// Set the window region to the union of `rects` (client px). Empty =
/// nothing of the window shows or takes the pointer.
fn apply_region(h: HWND, rects: &[Rect]) {
    let (ox, oy) = client_offset(h);
    // SAFETY: GDI region calls on regions created here. Each temporary is
    // deleted. The union goes to the system on success, else is deleted.
    unsafe {
        let region = CreateRectRgn(0, 0, 0, 0);
        if region.is_invalid() {
            eprintln!("translate: overlay region failed (error {})", last_error());
            return;
        }
        for &(x, y, w, hgt) in rects {
            let part: HRGN = CreateRectRgn(x + ox, y + oy, x + ox + w, y + oy + hgt);
            if part.is_invalid() {
                continue;
            }
            CombineRgn(Some(region), Some(region), Some(part), RGN_OR);
            let _ = DeleteObject(part.into());
        }
        if SetWindowRgn(h, Some(region), true) == 0 {
            eprintln!("translate: overlay region failed (error {})", last_error());
            let _ = DeleteObject(region.into());
        }
    }
}

/// Set WS_EX_TRANSPARENT to match `takes_input`. UI thread (the subclass).
fn sync_transparent(h: HWND) {
    // SAFETY: style read and write on our own window, on its thread. The
    // subclass's WM_STYLECHANGING sets the bit from `takes_input`.
    unsafe {
        let ex = GetWindowLongPtrW(h, GWL_EXSTYLE) as u32;
        SetWindowLongPtrW(h, GWL_EXSTYLE, (ex | KEPT) as isize);
    }
}

/// The cursor is over the ring, but the window has not seen it get there
/// (it was click-through then). Tell it, or a press before the next move
/// would miss the ring. A posted WM_MOUSEMOVE is not enough: the system
/// still thinks the cursor is over the game until real input comes, so
/// winit's TrackMouseEvent answers it with WM_MOUSELEAVE at once. Setting
/// the cursor where it already is makes the system hit-test again and
/// send a real move.
fn hover_now() {
    let mut p = POINT::default();
    // SAFETY: writes to a local. The cursor does not move.
    unsafe {
        if GetCursorPos(&mut p).is_ok() {
            let _ = SetCursorPos(p.x, p.y);
        }
    }
}

unsafe extern "system" fn subclass(h: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM, _id: usize, _data: usize) -> LRESULT {
    match msg {
        WM_MOUSEACTIVATE => return LRESULT(MA_NOACTIVATE as isize),
        WM_STYLECHANGING if lparam.0 != 0 => {
            // SAFETY: for this message lparam points to the STYLESTRUCT.
            let change = unsafe { &mut *(lparam.0 as *mut STYLESTRUCT) };
            if wparam.0 as i32 == GWL_EXSTYLE.0 {
                let takes_input = surfaces().get(&key(h)).is_some_and(|s| s.takes_input);
                // winit sets WS_EX_APPWINDOW on any unowned window, and that
                // puts a button on the taskbar despite WS_EX_TOOLWINDOW.
                let mut ex = (change.styleNew | KEPT) & !WS_EX_APPWINDOW.0;
                if takes_input {
                    ex &= !WS_EX_TRANSPARENT.0;
                } else {
                    ex |= WS_EX_TRANSPARENT.0;
                }
                change.styleNew = ex;
            } else if wparam.0 as i32 == GWL_STYLE.0 {
                // winit thinks the window hidden: keep it as shown as it is.
                change.styleNew = (change.styleNew & !WS_VISIBLE.0) | (change.styleOld & WS_VISIBLE.0);
            }
        }
        WM_WINDOWPOSCHANGING if lparam.0 != 0 => {
            // SAFETY: for this message lparam points to the WINDOWPOS.
            let pos = unsafe { &mut *(lparam.0 as *mut WINDOWPOS) };
            pos.flags |= SWP_NOACTIVATE;
        }
        WM_NCDESTROY => {
            surfaces().remove(&key(h));
            // SAFETY: removes our own subclass from the window being destroyed.
            unsafe {
                let _ = RemoveWindowSubclass(h, Some(subclass), SUBCLASS_ID);
            }
        }
        // 0 = the message could not be registered: never WM_NULL.
        m if m != 0 && m == hit_message() => {
            let want = wparam.0 != 0;
            let changed = surfaces().get_mut(&key(h)).is_some_and(|s| std::mem::replace(&mut s.takes_input, want) != want);
            if changed {
                sync_transparent(h);
                if want {
                    hover_now();
                }
            }
            return LRESULT(0);
        }
        _ => {}
    }
    // SAFETY: passes the message on down the subclass chain.
    unsafe { DefSubclassProc(h, msg, wparam, lparam) }
}

fn start_tracker() {
    // Without the message the ring stays click-through: nothing to track.
    if hit_message() == 0 {
        eprintln!("translate: overlay message registration failed (error {})", last_error());
        return;
    }
    if TRACKING.swap(true, Ordering::AcqRel) {
        return;
    }
    let spawned = std::thread::Builder::new().name("translate-overlay-hit".into()).spawn(track);
    if let Err(e) = spawned {
        TRACKING.store(false, Ordering::Release);
        eprintln!("translate: spawn overlay tracker failed: {e}");
    }
}

/// Whether a mouse button is down right now. Physical buttons, so swapped
/// buttons are covered by checking all of them.
fn button_down() -> bool {
    // SAFETY: plain state queries.
    [VK_LBUTTON, VK_RBUTTON, VK_MBUTTON].iter().any(|vk| unsafe { GetAsyncKeyState(vk.0 as i32) } < 0)
}

/// Polls the cursor and tells each shown overlay whether it is over one of
/// its input rects. Nothing changes while a button is held, so a drag that
/// starts on the ring keeps the window, and one that starts on the game
/// stays with the game. Ends when no overlay is left.
fn track() {
    let mut posted: HashMap<isize, bool> = HashMap::new();
    loop {
        std::thread::sleep(TRACK_EVERY);
        let shown: Vec<(isize, Vec<Rect>)> = {
            let all = surfaces();
            if !all.values().any(|s| s.prepared) {
                // Under the lock, so a `prepare` after this starts a new one.
                TRACKING.store(false, Ordering::Release);
                return;
            }
            all.iter().filter(|(_, s)| s.prepared).map(|(k, s)| (*k, s.input.clone())).collect()
        };
        posted.retain(|k, _| shown.iter().any(|(s, _)| s == k));
        if button_down() {
            continue;
        }
        let Some((cx, cy)) = pointer() else { continue };
        for (k, input) in shown {
            let h = HWND(k as *mut c_void);
            let mut origin = POINT::default();
            // SAFETY: writes to a local. A window gone since fails here.
            if !unsafe { ClientToScreen(h, &mut origin) }.as_bool() {
                continue;
            }
            let (x, y) = (cx - origin.x, cy - origin.y);
            let over = input.iter().any(|&(rx, ry, rw, rh)| x >= rx && x < rx + rw && y >= ry && y < ry + rh);
            if posted.get(&k) != Some(&over) {
                // SAFETY: posting to a window; fails harmlessly if it is gone.
                if unsafe { PostMessageW(Some(h), hit_message(), WPARAM(over as usize), LPARAM(0)) }.is_ok() {
                    posted.insert(k, over);
                }
            }
        }
    }
}
