// Monitors: EnumDisplayMonitors in physical px of the virtual desktop.

use super::super::Output;
use super::toplevel;
use anyhow::{Result, bail};
use windows::Win32::Foundation::{LPARAM, POINT, RECT};
use windows::Win32::Graphics::Gdi::{
    EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITOR_DEFAULTTONULL, MONITORINFO, MONITORINFOEXW,
    MonitorFromPoint, MonitorFromWindow,
};
use windows::Win32::UI::WindowsAndMessaging::{GetCursorPos, MONITORINFOF_PRIMARY};
use windows::core::BOOL;

struct Monitor {
    handle: isize,
    output: Output,
    primary: bool,
}

fn list() -> Result<Vec<Monitor>> {
    unsafe extern "system" fn push(monitor: HMONITOR, _: HDC, _: *mut RECT, list: LPARAM) -> BOOL {
        // SAFETY: `list` is the Vec passed below, alive for the whole
        // EnumDisplayMonitors call, and only this thread touches it.
        let list = unsafe { &mut *(list.0 as *mut Vec<isize>) };
        list.push(monitor.0 as isize);
        BOOL(1)
    }
    let mut handles: Vec<isize> = Vec::new();
    // SAFETY: the callback only pushes into `handles`, which outlives the call.
    let ok = unsafe { EnumDisplayMonitors(None, None, Some(push), LPARAM(&mut handles as *mut Vec<isize> as isize)) };
    if !ok.as_bool() {
        bail!("listing monitors failed");
    }
    let mut monitors = Vec::new();
    for handle in handles {
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
        // SAFETY: cbSize says the struct is the EX variant, which it is.
        let ok = unsafe { GetMonitorInfoW(HMONITOR(handle as *mut _), &mut info as *mut MONITORINFOEXW as *mut MONITORINFO) };
        if !ok.as_bool() {
            continue;
        }
        let r = info.monitorInfo.rcMonitor;
        let (x, y, w, h) = toplevel::rect_xywh(r);
        if w <= 0 || h <= 0 {
            continue;
        }
        let len = info.szDevice.iter().position(|&c| c == 0).unwrap_or(info.szDevice.len());
        let name = device_name(&String::from_utf16_lossy(&info.szDevice[..len]));
        monitors.push(Monitor {
            handle,
            output: Output { name, x, y, w, h, focused: false },
            primary: info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY != 0,
        });
    }
    if monitors.is_empty() {
        bail!("no monitors");
    }
    Ok(monitors)
}

/// `\\.\DISPLAY1` -> `DISPLAY1`.
fn device_name(raw: &str) -> String {
    raw.strip_prefix(r"\\.\").unwrap_or(raw).to_string()
}

/// Monitors with the focused one marked: the foreground window's, else the
/// cursor's, else the primary, else the first.
pub(super) fn outputs() -> Result<Vec<Output>> {
    let monitors = list()?;
    let foreground = toplevel::foreground_foreign().map(|id| {
        // SAFETY: plain query; a stale handle gives null.
        unsafe { MonitorFromWindow(toplevel::hwnd(id), MONITOR_DEFAULTTONULL) }.0 as isize
    });
    let mut cursor = POINT::default();
    // SAFETY: writes one POINT.
    let under_cursor = unsafe { GetCursorPos(&mut cursor) }
        .ok()
        // SAFETY: plain query.
        .map(|()| unsafe { MonitorFromPoint(cursor, MONITOR_DEFAULTTONULL) }.0 as isize);
    let handles: Vec<isize> = monitors.iter().map(|m| m.handle).collect();
    let primary = monitors.iter().position(|m| m.primary);
    let focused = pick_focused(&handles, foreground, under_cursor, primary);
    Ok(monitors
        .into_iter()
        .enumerate()
        .map(|(i, m)| Output { focused: i == focused, ..m.output })
        .collect())
}

fn pick_focused(handles: &[isize], foreground: Option<isize>, cursor: Option<isize>, primary: Option<usize>) -> usize {
    let find = |h: Option<isize>| h.filter(|&h| h != 0).and_then(|h| handles.iter().position(|&m| m == h));
    find(foreground).or_else(|| find(cursor)).or(primary).unwrap_or(0)
}

/// Names and geometry, for change detection (focus left out).
pub(super) fn layout() -> Result<Vec<Output>> {
    Ok(list()?.into_iter().map(|m| m.output).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_names_lose_the_prefix() {
        assert_eq!(device_name(r"\\.\DISPLAY1"), "DISPLAY1");
        assert_eq!(device_name("WINE"), "WINE");
    }

    #[test]
    fn focus_goes_to_the_foreground_then_cursor_then_primary() {
        let handles = [10, 20, 30];
        assert_eq!(pick_focused(&handles, Some(30), Some(20), Some(0)), 2);
        assert_eq!(pick_focused(&handles, None, Some(20), Some(0)), 1);
        assert_eq!(pick_focused(&handles, Some(0), Some(99), Some(2)), 2);
        assert_eq!(pick_focused(&handles, None, None, None), 0);
    }
}
