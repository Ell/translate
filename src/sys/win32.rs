use std::ffi::OsStr;
use std::fs::File;
use std::io;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use windows::Win32::Foundation::HWND;
use windows::Win32::System::Threading::CREATE_NO_WINDOW;
use windows::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext};
use windows::Win32::UI::WindowsAndMessaging::{
    FLASHW_TIMERNOFG, FLASHW_TRAY, FLASHWINFO, FlashWindowEx, SetForegroundWindow,
};

/// First thing in `main`: every invocation works in physical pixels.
pub fn init_process() {
    // SAFETY: plain call with a constant; fails harmlessly if a manifest
    // already set the awareness.
    let _ = unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
}

/// Create (or truncate) `path` for writing. Files under the user profile
/// inherit an ACL that only this user (and admins) can read.
pub fn private_file(path: &Path) -> io::Result<File> {
    std::fs::OpenOptions::new().write(true).create(true).truncate(true).open(path)
}

/// A helper process without a console window flashing up.
pub fn quiet_command(program: impl AsRef<OsStr>) -> Command {
    let mut cmd = Command::new(program);
    cmd.creation_flags(CREATE_NO_WINDOW.0);
    cmd
}

/// Show a folder in Explorer. Returns once it started.
pub fn open_path(path: &Path) -> io::Result<()> {
    // By full path: a bare name is also looked up next to our own exe.
    let explorer = std::env::var_os("SystemRoot")
        .map(|root| PathBuf::from(root).join("explorer.exe"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("explorer.exe"));
    let mut child = Command::new(explorer)
        .arg(path)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()?;
    std::thread::spawn(move || child.wait());
    Ok(())
}

/// The user's temp dir (per user on Windows, unlike /tmp).
pub fn runtime_dir() -> Option<PathBuf> {
    Some(std::env::temp_dir())
}

/// Bring a window this process just opened to the front. Windows refuses
/// that to a process started from the background (a hotkey, the tray, a
/// script): then flash its taskbar button until it gets clicked.
pub fn ask_foreground(hwnd: u64) {
    let hwnd = HWND(hwnd as usize as *mut _);
    // SAFETY: plain calls on a window handle, harmless if it is gone.
    unsafe {
        if !SetForegroundWindow(hwnd).as_bool() {
            let info = FLASHWINFO {
                cbSize: size_of::<FLASHWINFO>() as u32,
                hwnd,
                dwFlags: FLASHW_TRAY | FLASHW_TIMERNOFG,
                uCount: 0,
                dwTimeout: 0,
            };
            let _ = FlashWindowEx(&info);
        }
    }
}
