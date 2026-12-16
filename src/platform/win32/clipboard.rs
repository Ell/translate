// The clipboard, marked sensitive: CF_UNICODETEXT plus the registered
// formats Windows and well-behaved clipboard tools read as "don't keep
// this" (clipboard history, cloud clipboard, clipboard monitors).

use anyhow::{Result, anyhow, bail};
use std::time::Duration;
use windows::Win32::Foundation::{GlobalFree, HANDLE, HGLOBAL, HWND};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, OpenClipboard, RegisterClipboardFormatW, SetClipboardData,
};
use windows::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock};
use windows::Win32::System::Ole::CF_UNICODETEXT;
use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, HWND_MESSAGE, WINDOW_EX_STYLE, WINDOW_STYLE};
use windows::core::{PCWSTR, w};

/// Another program may hold the clipboard for a moment (a clipboard
/// manager reading the last copy): try this many times, this far apart.
const OPEN_TRIES: u32 = 10;
const OPEN_RETRY: Duration = Duration::from_millis(20);

/// Each is set to a DWORD 0. For the first, being present is what counts.
const PRIVACY_FORMATS: [PCWSTR; 3] = [
    w!("ExcludeClipboardContentFromMonitorProcessing"),
    w!("CanIncludeInClipboardHistory"),
    w!("CanUploadToCloudClipboard"),
];

/// A message-only window to own the clipboard: with no owner,
/// SetClipboardData fails after EmptyClipboard.
struct Owner(HWND);

impl Owner {
    fn new() -> Result<Self> {
        // SAFETY: the system STATIC class as a message-only window; no
        // menu, instance data or params.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!(""),
                WINDOW_STYLE(0),
                0,
                0,
                0,
                0,
                Some(HWND_MESSAGE),
                None,
                None,
                None,
            )
        }
        .map_err(|e| super::failed("creating the clipboard window", &e))?;
        Ok(Self(hwnd))
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        // SAFETY: our own window, destroyed once, after the clipboard is
        // closed (the data stays on the clipboard).
        let _ = unsafe { DestroyWindow(self.0) };
    }
}

/// The open clipboard, closed on drop.
struct Open;

impl Open {
    fn new(owner: &Owner) -> Result<Self> {
        for attempt in 0..OPEN_TRIES {
            // SAFETY: our own live window as the owner.
            if unsafe { OpenClipboard(Some(owner.0)) }.is_ok() {
                return Ok(Self);
            }
            if attempt + 1 < OPEN_TRIES {
                std::thread::sleep(OPEN_RETRY);
            }
        }
        bail!("the clipboard is in use by another program")
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        // SAFETY: this thread opened the clipboard.
        let _ = unsafe { CloseClipboard() };
    }
}

/// Put `bytes` on the open clipboard as `format`. The system owns the
/// memory once SetClipboardData succeeds; before that it is ours.
fn set(format: u32, bytes: &[u8]) -> Result<()> {
    // SAFETY: a fresh movable block of the right size, freed below unless
    // the clipboard takes it.
    let block: HGLOBAL = unsafe { GlobalAlloc(GMEM_MOVEABLE, bytes.len().max(1)) }
        .map_err(|e| super::failed("allocating clipboard memory", &e))?;
    // SAFETY: locks our own block; null on failure.
    let ptr = unsafe { GlobalLock(block) } as *mut u8;
    if ptr.is_null() {
        // SAFETY: still ours.
        let _ = unsafe { GlobalFree(Some(block)) };
        bail!("locking clipboard memory failed");
    }
    // SAFETY: the block holds at least bytes.len() bytes and is locked;
    // the source doesn't overlap it.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        let _ = GlobalUnlock(block);
    }
    // SAFETY: the clipboard is open by this thread with our owner window.
    if let Err(e) = unsafe { SetClipboardData(format, Some(HANDLE(block.0))) } {
        // SAFETY: refused, so the block is still ours.
        let _ = unsafe { GlobalFree(Some(block)) };
        return Err(super::failed("setting clipboard data", &e));
    }
    Ok(())
}

/// UTF-16 with the terminating NUL, as bytes.
fn unicode_text(text: &str) -> Vec<u8> {
    text.encode_utf16().chain(std::iter::once(0)).flat_map(u16::to_le_bytes).collect()
}

pub(super) fn copy_sensitive(text: &str) -> Result<()> {
    let owner = Owner::new()?;
    let open = Open::new(&owner)?;
    // SAFETY: the clipboard is open by this thread.
    unsafe { EmptyClipboard() }.map_err(|e| super::failed("emptying the clipboard", &e))?;
    for name in PRIVACY_FORMATS {
        // SAFETY: a static NUL-terminated name.
        let format = unsafe { RegisterClipboardFormatW(name) };
        if format == 0 {
            return Err(anyhow!("registering a clipboard format failed"));
        }
        set(format, &0u32.to_le_bytes())?;
    }
    set(CF_UNICODETEXT.0 as u32, &unicode_text(text))?;
    drop(open);
    drop(owner);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_utf16_with_a_nul() {
        assert_eq!(unicode_text("A"), vec![0x41, 0, 0, 0]);
        assert_eq!(unicode_text("日"), vec![0xE5, 0x65, 0, 0]);
        assert_eq!(unicode_text(""), vec![0, 0]);
    }
}
