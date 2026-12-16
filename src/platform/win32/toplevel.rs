// Top-level windows: the stacking order, which of them count as something
// the user is looking at, their geometry and the cast-key strings. Handles
// travel as `isize` (an HWND is a pointer and not Send).

use std::ffi::c_void;
use std::path::Path;
use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute};
use windows::Win32::System::Threading::{
    GetCurrentProcessId, OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GWL_EXSTYLE, GetClassNameW, GetForegroundWindow, GetShellWindow, GetWindowLongPtrW, GetWindowRect,
    GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible,
    WS_EX_LAYERED, WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT,
};
use windows::core::BOOL;

/// Shell windows that are visible and cover the screen but are never a
/// game: the desktop, its wallpaper layer and the taskbars.
const SHELL_CLASSES: [&str; 4] = ["Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"];

/// Console windows: conhost's own, Windows Terminal's, and the hidden
/// stand-in conhost keeps for a console running in Windows Terminal.
const TERMINAL_CLASSES: [&str; 3] = ["ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "PseudoConsoleWindow"];

pub(super) fn hwnd(id: isize) -> HWND {
    HWND(id as *mut c_void)
}

/// The `Window::identifier` form of a handle: hex, like an X window id.
pub(super) fn identifier(id: isize) -> String {
    format!("{:x}", id as usize)
}

pub(super) fn parse_identifier(s: &str) -> Option<isize> {
    usize::from_str_radix(s, 16).ok().map(|v| v as isize).filter(|&v| v != 0)
}

pub(super) fn own_pid() -> u32 {
    // SAFETY: no arguments, cannot fail.
    unsafe { GetCurrentProcessId() }
}

fn pid_of(id: isize) -> u32 {
    let mut pid = 0u32;
    // SAFETY: writes one u32 we own; a stale handle gives 0.
    unsafe { GetWindowThreadProcessId(hwnd(id), Some(&mut pid)) };
    pid
}

/// Top-level windows, top to bottom.
pub(super) fn stacking() -> Vec<isize> {
    unsafe extern "system" fn push(window: HWND, list: LPARAM) -> BOOL {
        // SAFETY: `list` is the Vec passed below, alive for the whole
        // EnumWindows call, and only this thread touches it.
        let list = unsafe { &mut *(list.0 as *mut Vec<isize>) };
        list.push(window.0 as isize);
        BOOL(1)
    }
    let mut list: Vec<isize> = Vec::new();
    // SAFETY: the callback only pushes into `list`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(push), LPARAM(&mut list as *mut Vec<isize> as isize)) };
    list
}

pub(super) fn exists(id: isize) -> bool {
    // SAFETY: IsWindow accepts any value.
    unsafe { IsWindow(Some(hwnd(id))) }.as_bool()
}

pub(super) fn minimized(id: isize) -> bool {
    // SAFETY: plain query; false for a stale handle.
    unsafe { IsIconic(hwnd(id)) }.as_bool()
}

/// The foreground window, unless there is none or it belongs to this
/// process (the overlay, settings, the region selector).
pub(super) fn foreground_foreign() -> Option<isize> {
    // SAFETY: no arguments.
    let fg = unsafe { GetForegroundWindow() };
    let id = fg.0 as isize;
    (id != 0 && pid_of(id) != own_pid()).then_some(id)
}

/// What decides whether a top-level window is a capture candidate.
pub(super) struct Traits {
    pub visible: bool,
    pub minimized: bool,
    pub cloaked: bool,
    pub own: bool,
    pub shell: bool,
    pub ex_style: u32,
    pub window_class: String,
}

pub(super) fn traits(id: isize, own: u32) -> Traits {
    let w = hwnd(id);
    // SAFETY: plain queries on a handle that may have gone stale; each
    // then reports false / 0.
    let (visible, ex_style, shell) = unsafe {
        (IsWindowVisible(w).as_bool(), GetWindowLongPtrW(w, GWL_EXSTYLE) as u32, GetShellWindow() == w)
    };
    Traits {
        visible,
        minimized: minimized(id),
        cloaked: cloaked(id),
        own: pid_of(id) == own,
        shell,
        ex_style,
        window_class: window_class(id),
    }
}

/// Shown to the user right now, and not the shell or one of ours. Tool
/// windows (floating palettes, other programs' overlays) and click-through
/// layered windows (overlays drawn over a game) are not what the user
/// looks at.
pub(super) fn is_candidate(t: &Traits) -> bool {
    let click_through = WS_EX_LAYERED.0 | WS_EX_TRANSPARENT.0;
    t.visible
        && !t.minimized
        && !t.cloaked
        && !t.own
        && !t.shell
        && t.ex_style & WS_EX_TOOLWINDOW.0 == 0
        && t.ex_style & click_through != click_through
        && !SHELL_CLASSES.contains(&t.window_class.as_str())
}

/// A console window: the classic console host or Windows Terminal.
pub(super) fn is_terminal(t: &Traits) -> bool {
    TERMINAL_CLASSES.contains(&t.window_class.as_str())
}

/// Hidden by DWM though "visible": on another virtual desktop, a suspended
/// UWP app, a window the shell keeps around. False when DWM can't say.
fn cloaked(id: isize) -> bool {
    let mut value = 0u32;
    // SAFETY: DWM writes at most 4 bytes into `value`.
    let ok = unsafe { DwmGetWindowAttribute(hwnd(id), DWMWA_CLOAKED, &mut value as *mut u32 as *mut c_void, 4) };
    ok.is_ok() && value != 0
}

/// Geometry (x, y, w, h) without the invisible resize borders: DWM's
/// extended frame bounds, else the window rect. Physical px.
pub(super) fn bounds(id: isize) -> Option<(i32, i32, i32, i32)> {
    frame_bounds(id).or_else(|| window_rect(id)).map(rect_xywh)
}

pub(super) fn frame_bounds(id: isize) -> Option<RECT> {
    let mut r = RECT::default();
    let size = std::mem::size_of::<RECT>() as u32;
    // SAFETY: DWM writes one RECT into `r`.
    let ok = unsafe { DwmGetWindowAttribute(hwnd(id), DWMWA_EXTENDED_FRAME_BOUNDS, &mut r as *mut RECT as *mut c_void, size) };
    (ok.is_ok() && r.right > r.left && r.bottom > r.top).then_some(r)
}

pub(super) fn window_rect(id: isize) -> Option<RECT> {
    let mut r = RECT::default();
    // SAFETY: writes one RECT into `r`.
    unsafe { GetWindowRect(hwnd(id), &mut r) }.ok()?;
    Some(r)
}

pub(super) fn rect_xywh(r: RECT) -> (i32, i32, i32, i32) {
    (r.left, r.top, r.right - r.left, r.bottom - r.top)
}

fn window_class(id: isize) -> String {
    let mut buf = [0u16; 256];
    // SAFETY: the API writes at most buf.len() units.
    let n = unsafe { GetClassNameW(hwnd(id), &mut buf) };
    String::from_utf16_lossy(&buf[..n.max(0) as usize])
}

/// The cast-key class: the program's file stem (what the user would call
/// the game), else the window class.
pub(super) fn class(id: isize) -> String {
    exe_path(pid_of(id)).as_deref().and_then(exe_stem).unwrap_or_else(|| window_class(id))
}

fn exe_path(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    // SAFETY: the handle is closed below on every path.
    let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }.ok()?;
    let mut buf = vec![0u16; 32_768];
    let mut len = buf.len() as u32;
    // SAFETY: `len` is the buffer's size in units; the API updates it.
    let ok = unsafe {
        QueryFullProcessImageNameW(process, PROCESS_NAME_WIN32, windows::core::PWSTR(buf.as_mut_ptr()), &mut len)
    };
    // SAFETY: our own handle, closed once.
    let _ = unsafe { CloseHandle(process) };
    ok.ok()?;
    Some(String::from_utf16_lossy(&buf[..len as usize]))
}

/// "C:\Games\Foo\Foo.exe" -> "Foo".
pub(super) fn exe_stem(path: &str) -> Option<String> {
    let name = path.rsplit(['\\', '/']).next()?;
    let stem = Path::new(name).file_stem()?.to_str()?;
    (!stem.is_empty()).then(|| stem.to_string())
}

pub(super) fn title(id: isize) -> String {
    let w = hwnd(id);
    // SAFETY: plain query.
    let len = unsafe { GetWindowTextLengthW(w) }.max(0) as usize;
    if len == 0 {
        return String::new();
    }
    let mut buf = vec![0u16; len + 1];
    // SAFETY: the API writes at most buf.len() units, NUL included.
    let n = unsafe { GetWindowTextW(w, &mut buf) };
    String::from_utf16_lossy(&buf[..n.max(0) as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game() -> Traits {
        Traits {
            visible: true,
            minimized: false,
            cloaked: false,
            own: false,
            shell: false,
            ex_style: 0x100, // WS_EX_WINDOWEDGE
            window_class: "UnityWndClass".into(),
        }
    }

    #[test]
    fn only_windows_the_user_sees_are_candidates() {
        assert!(is_candidate(&game()));
        assert!(!is_candidate(&Traits { visible: false, ..game() }));
        assert!(!is_candidate(&Traits { minimized: true, ..game() }));
        assert!(!is_candidate(&Traits { cloaked: true, ..game() }));
        assert!(!is_candidate(&Traits { own: true, ..game() }));
        assert!(!is_candidate(&Traits { shell: true, ..game() }));
        assert!(!is_candidate(&Traits { ex_style: WS_EX_TOOLWINDOW.0, ..game() }));
        for class in SHELL_CLASSES {
            assert!(!is_candidate(&Traits { window_class: class.into(), ..game() }));
        }
        // A click-through overlay is skipped; a layered game window is not.
        assert!(!is_candidate(&Traits { ex_style: WS_EX_LAYERED.0 | WS_EX_TRANSPARENT.0, ..game() }));
        assert!(is_candidate(&Traits { ex_style: WS_EX_LAYERED.0, ..game() }));
    }

    #[test]
    fn identifiers_round_trip() {
        assert_eq!(identifier(0x1_02a4), "102a4");
        assert_eq!(parse_identifier("102a4"), Some(0x1_02a4));
        assert_eq!(parse_identifier(&identifier(0x7fff_ffff_0000)), Some(0x7fff_ffff_0000));
        assert_eq!(parse_identifier("0"), None);
        assert_eq!(parse_identifier("zz"), None);
    }

    #[test]
    fn exe_stem_is_the_file_name_without_extension() {
        assert_eq!(exe_stem(r"C:\Games\Foo Bar\FooBar.exe").as_deref(), Some("FooBar"));
        assert_eq!(exe_stem(r"\\?\D:\x\game.x64.exe").as_deref(), Some("game.x64"));
        assert_eq!(exe_stem("notepad.exe").as_deref(), Some("notepad"));
        assert_eq!(exe_stem(r"C:\dir\").as_deref(), None);
    }
}
