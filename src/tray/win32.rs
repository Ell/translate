// Notification-area icon (Shell_NotifyIconW). A hidden top-level window
// on its own thread owns the icon: it gets the icon's clicks, updates
// posted by `Handle::update`, and the TaskbarCreated broadcast (Explorer
// restarted: add the icon again). The menu is built from tray.rs's model
// each time it opens. The state lives on this thread only.

use super::{Action, Item, TrayState, activate, menu, status_text};
use std::cell::{Cell, RefCell};
use std::sync::{Arc, Mutex, PoisonError};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;
use windows::Win32::Foundation::{ERROR_CLASS_ALREADY_EXISTS, GetLastError, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateBitmap, CreateDIBSection, DIB_RGB_COLORS, DeleteObject, HGDIOBJ,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{GetDpiForWindow, GetSystemMetricsForDpi};
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_SHOWTIP, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NIM_SETVERSION, NIN_SELECT,
    NOTIFY_ICON_DATA_FLAGS, NOTIFY_ICON_MESSAGE, NOTIFYICON_VERSION_4, NOTIFYICONDATAW, Shell_NotifyIconW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, ChangeWindowMessageFilterEx, CheckMenuRadioItem, CreateIconIndirect, CreatePopupMenu,
    CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyMenu, DestroyWindow, DispatchMessageW, EndMenu,
    GetCursorPos, GetMessageW, HICON, HMENU, ICONINFO, MENU_ITEM_FLAGS, MF_BYCOMMAND, MF_CHECKED, MF_GRAYED,
    MF_POPUP, MF_SEPARATOR, MF_STRING, MSG, MSGFLT_ALLOW, PostMessageW, PostQuitMessage, RegisterClassW,
    RegisterWindowMessageW, SM_CXSMICON, SetForegroundWindow, TPM_NONOTIFY, TPM_RETURNCMD, TPM_RIGHTBUTTON,
    TrackPopupMenu, TranslateMessage, WM_APP, WM_CONTEXTMENU, WM_LBUTTONUP, WM_NULL, WM_RBUTTONUP, WNDCLASSW,
    WS_EX_TOOLWINDOW, WS_POPUP,
};
use windows::core::{HSTRING, PCWSTR, w};

/// The icon: a 64 px master, scaled to the small-icon size.
const ICON_PNG: &[u8] = include_bytes!("../../assets/tray.png");

/// The icon's clicks (uCallbackMessage).
const WM_TRAY: u32 = WM_APP + 1;
/// `Handle::update` queued a change.
const WM_UPDATE: u32 = WM_APP + 2;
/// `Handle::shutdown`: remove the icon and end the thread.
const WM_STOP: u32 = WM_APP + 3;
/// Keyboard Enter or Space on the icon (NIN_SELECT | NINF_KEY).
const NIN_KEYSELECT: u32 = NIN_SELECT | 1;
const ICON_ID: u32 = 1;

/// Said once per process: retries (TaskbarCreated, ensure-tray) stay quiet.
static NO_TRAY_LOGGED: AtomicBool = AtomicBool::new(false);
/// RegisterWindowMessageW("TaskbarCreated").
static TASKBAR_CREATED: AtomicU32 = AtomicU32::new(0);

type Update = Box<dyn FnOnce(&mut TrayState) + Send>;

pub(super) struct Handle {
    /// The hidden window, as an integer (HWND is not Send).
    hwnd: isize,
    updates: Sender<Update>,
    closed: Arc<AtomicBool>,
    done: Receiver<()>,
}

struct Tray {
    state: TrayState,
    updates: Receiver<Update>,
    hwnd: HWND,
    icon: Option<HICON>,
    /// NIM_ADD went through.
    shown: bool,
    /// NOTIFYICON_VERSION_4 accepted: clicks arrive as NIN_SELECT and
    /// WM_CONTEXTMENU, with the anchor point in wParam.
    v4: bool,
    tip: String,
}

thread_local! {
    static TRAY: RefCell<Option<Tray>> = const { RefCell::new(None) };
    static MENU_OPEN: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn spawn(state: TrayState) -> Option<Handle> {
    let (ready_tx, ready) = channel();
    let (updates, updates_rx) = channel();
    let (done_tx, done) = channel();
    let closed = Arc::new(AtomicBool::new(false));
    let closed_flag = closed.clone();
    let abandoned = Arc::new(Mutex::new(false));
    let abandoned_flag = abandoned.clone();
    let spawned = std::thread::Builder::new().name("translate-tray".into()).spawn(move || {
        run(state, updates_rx, ready_tx, &abandoned_flag);
        closed_flag.store(true, Ordering::Release);
        let _ = done_tx.send(());
    });
    if let Err(e) = spawned {
        eprintln!("translate: tray thread failed to start: {e}");
        return None;
    }
    let hwnd = match ready.recv_timeout(Duration::from_secs(5)) {
        Ok(hwnd) => hwnd,
        Err(_) => {
            // Under the lock the thread either has sent its window already
            // or sees that nobody waits and removes its icon itself.
            let mut gone = abandoned.lock().unwrap_or_else(PoisonError::into_inner);
            let late = ready.try_recv().ok().flatten();
            if late.is_none() {
                *gone = true;
                eprintln!("translate: tray did not start in time");
            }
            late
        }
    };
    hwnd.map(|hwnd| Handle { hwnd, updates, closed, done })
}

impl Handle {
    pub(super) fn update(&self, f: impl FnOnce(&mut TrayState) + Send + 'static) {
        if self.updates.send(Box::new(f)).is_ok() {
            // SAFETY: posts a plain message; a window that is gone fails harmlessly.
            let _ = unsafe { PostMessageW(Some(self.hwnd()), WM_UPDATE, WPARAM(0), LPARAM(0)) };
        }
    }

    pub(super) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Remove the icon now. Deleted from here too, so it goes even if
    /// the tray thread is busy (a menu action still talking to the
    /// daemon) when the process exits.
    pub(super) fn shutdown(self) {
        notify(NIM_DELETE, &icon_data(self.hwnd(), NOTIFY_ICON_DATA_FLAGS(0)));
        // SAFETY: posts a plain message to the tray window.
        if unsafe { PostMessageW(Some(self.hwnd()), WM_STOP, WPARAM(0), LPARAM(0)) }.is_ok() {
            let _ = self.done.recv_timeout(Duration::from_millis(500));
        }
    }

    fn hwnd(&self) -> HWND {
        HWND(self.hwnd as *mut _)
    }
}

/// The tray thread: window, icon, message loop, cleanup.
fn run(state: TrayState, updates: Receiver<Update>, ready: Sender<Option<isize>>, abandoned: &Mutex<bool>) {
    let hwnd = match create_window() {
        Ok(hwnd) => hwnd,
        Err(e) => {
            eprintln!("translate: tray window failed (HRESULT {:#010x})", e.code().0);
            let _ = ready.send(None);
            return;
        }
    };
    let icon = make_icon(hwnd);
    let tip = tip_text(&state);
    TRAY.with(|t| *t.borrow_mut() = Some(Tray { state, updates, hwnd, icon, shown: false, v4: false, tip }));
    with_tray(add_icon);
    let wanted = {
        let gone = abandoned.lock().unwrap_or_else(PoisonError::into_inner);
        !*gone && ready.send(Some(hwnd.0 as isize)).is_ok()
    };

    // Nobody waited for this thread (it came up too late): clean up only.
    if wanted {
        let mut msg = MSG::default();
        // SAFETY: standard message loop on the thread that owns the window.
        unsafe {
            while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }

    if let Some(tray) = TRAY.with(|t| t.borrow_mut().take()) {
        if tray.shown {
            notify(NIM_DELETE, &icon_data(tray.hwnd, NOTIFY_ICON_DATA_FLAGS(0)));
        }
        // SAFETY: the window and icon were created on this thread and are not used after this.
        unsafe {
            let _ = DestroyWindow(tray.hwnd);
            if let Some(icon) = tray.icon {
                let _ = DestroyIcon(icon);
            }
        }
    }
}

fn create_window() -> windows::core::Result<HWND> {
    let class = w!("translate-tray");
    // SAFETY: plain Win32 calls with valid static strings. The class is
    // registered once per process; a second spawn finds it there.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wndproc),
            hInstance: instance.into(),
            lpszClassName: class,
            ..Default::default()
        };
        if RegisterClassW(&wc) == 0 && GetLastError() != ERROR_CLASS_ALREADY_EXISTS {
            return Err(windows::core::Error::from_win32());
        }
        // Top-level (not message-only): TaskbarCreated is broadcast to top-level windows. Never shown.
        let hwnd = CreateWindowExW(
            WS_EX_TOOLWINDOW,
            class,
            w!("translate tray"),
            WS_POPUP,
            0,
            0,
            0,
            0,
            None,
            None,
            Some(instance.into()),
            None,
        )?;
        let created = RegisterWindowMessageW(w!("TaskbarCreated"));
        TASKBAR_CREATED.store(created, Ordering::Relaxed);
        // An elevated daemon would not get the broadcast otherwise.
        let _ = ChangeWindowMessageFilterEx(hwnd, created, MSGFLT_ALLOW, None);
        Ok(hwnd)
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_TRAY => {
            on_click(hwnd, wparam, lparam);
            LRESULT(0)
        }
        WM_UPDATE => {
            // Busy (a menu action is running): try again once it is done.
            if !with_tray(apply_updates) {
                // SAFETY: re-posts the same plain message to this window.
                let _ = unsafe { PostMessageW(Some(hwnd), WM_UPDATE, WPARAM(0), LPARAM(0)) };
            }
            LRESULT(0)
        }
        WM_STOP => {
            with_tray(|t| {
                if t.shown {
                    notify(NIM_DELETE, &icon_data(t.hwnd, NOTIFY_ICON_DATA_FLAGS(0)));
                    t.shown = false;
                }
            });
            // SAFETY: closes an open menu (if any) and ends this thread's loop.
            unsafe {
                if MENU_OPEN.with(Cell::get) {
                    let _ = EndMenu();
                }
                PostQuitMessage(0);
            }
            LRESULT(0)
        }
        m if m != 0 && m == TASKBAR_CREATED.load(Ordering::Relaxed) => {
            // Explorer (re)started: the old icon is gone. The DPI may have changed too.
            with_tray(|t| {
                if let Some(old) = t.icon.take() {
                    // SAFETY: our icon, no longer referenced by the shell.
                    let _ = unsafe { DestroyIcon(old) };
                }
                t.icon = make_icon(t.hwnd);
                t.shown = false;
                add_icon(t);
            });
            LRESULT(0)
        }
        // SAFETY: default handling for everything else.
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

/// Run `f` on the thread's tray state. False when it is borrowed (a
/// message dispatched while a menu action runs) or gone.
fn with_tray(f: impl FnOnce(&mut Tray)) -> bool {
    TRAY.with(|t| match t.try_borrow_mut() {
        Ok(mut guard) => match guard.as_mut() {
            Some(tray) => {
                f(tray);
                true
            }
            None => false,
        },
        Err(_) => false,
    })
}

fn apply_updates(t: &mut Tray) {
    while let Ok(update) = t.updates.try_recv() {
        update(&mut t.state);
    }
    refresh_tip(t);
}

/// "translate: active · profile x" (the status line, cut to fit).
fn tip_text(state: &TrayState) -> String {
    format!("translate: {}", status_text(state))
}

fn refresh_tip(t: &mut Tray) {
    let tip = tip_text(&t.state);
    if tip == t.tip {
        return;
    }
    t.tip = tip;
    if t.shown {
        notify(NIM_MODIFY, &tray_data(t));
    }
}

/// The full NOTIFYICONDATAW for this tray (icon, tip, callback).
fn tray_data(t: &Tray) -> NOTIFYICONDATAW {
    let mut flags = NIF_MESSAGE | NIF_TIP;
    if t.icon.is_some() {
        flags |= NIF_ICON;
    }
    if t.v4 {
        flags |= NIF_SHOWTIP;
    }
    let mut data = icon_data(t.hwnd, flags);
    data.uCallbackMessage = WM_TRAY;
    if let Some(icon) = t.icon {
        data.hIcon = icon;
    }
    let tip: Vec<u16> = t.tip.encode_utf16().collect();
    // szTip holds 127 units plus the terminator. Do not end on half a pair.
    let mut n = tip.len().min(data.szTip.len() - 1);
    if n > 0 && n < tip.len() && (0xD800..0xDC00).contains(&tip[n - 1]) {
        n -= 1;
    }
    data.szTip[..n].copy_from_slice(&tip[..n]);
    data
}

fn icon_data(hwnd: HWND, flags: NOTIFY_ICON_DATA_FLAGS) -> NOTIFYICONDATAW {
    NOTIFYICONDATAW {
        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: ICON_ID,
        uFlags: flags,
        ..Default::default()
    }
}

fn notify(message: NOTIFY_ICON_MESSAGE, data: &NOTIFYICONDATAW) -> bool {
    // SAFETY: `data` is a fully initialised NOTIFYICONDATAW with cbSize set.
    unsafe { Shell_NotifyIconW(message, data) }.as_bool()
}

fn add_icon(t: &mut Tray) {
    t.v4 = false;
    if !notify(NIM_ADD, &tray_data(t)) {
        // Plain Wine without its desktop, or Explorer not up yet.
        if !NO_TRAY_LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!("translate: no notification area. The tray icon appears when one starts.");
        }
        return;
    }
    t.shown = true;
    let mut data = icon_data(t.hwnd, NOTIFY_ICON_DATA_FLAGS(0));
    data.Anonymous.uVersion = NOTIFYICON_VERSION_4;
    t.v4 = notify(NIM_SETVERSION, &data);
    if t.v4 {
        // The standard tooltip needs NIF_SHOWTIP under version 4.
        notify(NIM_MODIFY, &tray_data(t));
    }
    eprintln!("translate: tray icon added to the notification area");
}

/// Left or right click (or keyboard select) opens the menu.
fn on_click(hwnd: HWND, wparam: WPARAM, lparam: LPARAM) {
    let event = (lparam.0 & 0xFFFF) as u32;
    let Some(v4) = TRAY.with(|t| t.try_borrow().ok().and_then(|t| t.as_ref().map(|t| t.v4))) else {
        return;
    };
    let opens = if v4 {
        matches!(event, NIN_SELECT | NIN_KEYSELECT | WM_CONTEXTMENU)
    } else {
        matches!(event, WM_LBUTTONUP | WM_RBUTTONUP)
    };
    if !opens || MENU_OPEN.with(Cell::get) {
        return;
    }
    // Version 4 gives the anchor (also right for the keyboard). Else the cursor.
    let at = if v4 {
        let (x, y) = ((wparam.0 & 0xFFFF) as u16 as i16, ((wparam.0 >> 16) & 0xFFFF) as u16 as i16);
        POINT { x: x as i32, y: y as i32 }
    } else {
        let mut p = POINT::default();
        // SAFETY: `p` is a valid out pointer.
        let _ = unsafe { GetCursorPos(&mut p) };
        p
    };
    MENU_OPEN.with(|m| m.set(true));
    show_menu(hwnd, at);
    MENU_OPEN.with(|m| m.set(false));
}

fn show_menu(hwnd: HWND, at: POINT) {
    let Some(items) = TRAY.with(|t| t.try_borrow().ok().and_then(|t| t.as_ref().map(|t| menu(&t.state)))) else {
        return;
    };
    let mut actions = Vec::new();
    let hmenu = match build_menu(&items, &mut actions) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("translate: tray menu failed (HRESULT {:#010x})", e.code().0);
            return;
        }
    };
    // SAFETY: `hmenu` is ours. The foreground switch lets the menu close
    // when the user clicks elsewhere. The WM_NULL afterwards is the
    // documented fix for a menu that would otherwise reopen.
    let picked = unsafe {
        let _ = SetForegroundWindow(hwnd);
        let id = TrackPopupMenu(hmenu, TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON, at.x, at.y, None, hwnd, None);
        let _ = PostMessageW(Some(hwnd), WM_NULL, WPARAM(0), LPARAM(0));
        let _ = DestroyMenu(hmenu);
        id.0
    };
    let Some(action) = usize::try_from(picked).ok().and_then(|id| id.checked_sub(1)).and_then(|i| actions.get(i)) else {
        return;
    };
    with_tray(|t| {
        activate(&mut t.state, action);
        refresh_tip(t);
    });
}

/// A popup menu for `items`. Command ids are indexes into `actions` plus one.
fn build_menu(items: &[Item], actions: &mut Vec<Action>) -> windows::core::Result<HMENU> {
    // SAFETY: creates a menu that the caller destroys (with its submenus).
    let menu = unsafe { CreatePopupMenu()? };
    if let Err(e) = fill_menu(menu, items, actions) {
        // SAFETY: our menu, not yet shown or attached.
        let _ = unsafe { DestroyMenu(menu) };
        return Err(e);
    }
    Ok(menu)
}

fn fill_menu(menu: HMENU, items: &[Item], actions: &mut Vec<Action>) -> windows::core::Result<()> {
    let enabled_flag = |enabled: bool| if enabled { MF_STRING } else { MF_STRING | MF_GRAYED };
    for item in items {
        match item {
            Item::Check { label, checked, enabled, action } => {
                actions.push(action.clone());
                let flags = enabled_flag(*enabled) | if *checked { MF_CHECKED } else { MENU_ITEM_FLAGS(0) };
                append(menu, flags, actions.len(), label)?;
            }
            Item::Button { label, enabled, action, .. } => {
                actions.push(action.clone());
                append(menu, enabled_flag(*enabled), actions.len(), label)?;
            }
            Item::Separator => {
                // SAFETY: appends to our menu.
                unsafe { AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null())? };
            }
            Item::Submenu { label, items } => {
                let sub = build_menu(items, actions)?;
                if let Err(e) = append(menu, MF_POPUP, sub.0 as usize, label) {
                    // SAFETY: not attached, so still ours to destroy.
                    let _ = unsafe { DestroyMenu(sub) };
                    return Err(e);
                }
            }
            Item::Radio { selected, options } => {
                let first = actions.len() + 1;
                for (label, enabled, action) in options {
                    actions.push(action.clone());
                    append(menu, enabled_flag(*enabled), actions.len(), label)?;
                }
                if !options.is_empty() {
                    let pick = first + (*selected).min(options.len() - 1);
                    // SAFETY: ids in range were just appended to this menu.
                    unsafe { CheckMenuRadioItem(menu, first as u32, actions.len() as u32, pick as u32, MF_BYCOMMAND.0)? };
                }
            }
        }
    }
    Ok(())
}

fn append(menu: HMENU, flags: MENU_ITEM_FLAGS, id: usize, label: &str) -> windows::core::Result<()> {
    // "&" marks a mnemonic in menu text: profile names keep theirs.
    let text = HSTRING::from(label.replace('&', "&&"));
    // SAFETY: appends to our menu. The string is copied by the call.
    unsafe { AppendMenuW(menu, flags, id, &text) }
}

/// The icon at the small-icon size for the window's DPI. None (no icon
/// in the tray, a blank slot) only if GDI refuses.
fn make_icon(hwnd: HWND) -> Option<HICON> {
    // SAFETY: reads metrics for our own window.
    let size = unsafe {
        let dpi = GetDpiForWindow(hwnd);
        GetSystemMetricsForDpi(SM_CXSMICON, if dpi == 0 { 96 } else { dpi })
    };
    let size = if size <= 0 { 16 } else { size.min(256) } as u32;
    let png = image::load_from_memory_with_format(ICON_PNG, image::ImageFormat::Png).ok()?.to_rgba8();
    let img = if png.width() == size && png.height() == size {
        png
    } else {
        image::imageops::resize(&png, size, size, image::imageops::FilterType::Triangle)
    };
    let icon = icon_from_rgba(img.as_raw(), size);
    if icon.is_none() {
        eprintln!("translate: tray icon image failed");
    }
    icon
}

fn icon_from_rgba(rgba: &[u8], size: u32) -> Option<HICON> {
    let side = size as i32;
    let header = BITMAPINFOHEADER {
        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: side,
        // Negative: rows top to bottom, as in the image.
        biHeight: -side,
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB.0,
        ..Default::default()
    };
    let info = BITMAPINFO { bmiHeader: header, ..Default::default() };
    let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: a 32-bit DIB of size x size, written below within its
    // bounds. The AND mask is all zero (opaque) so the alpha channel
    // alone shapes the icon. Both bitmaps are copied by
    // CreateIconIndirect and deleted here.
    unsafe {
        let color = CreateDIBSection(None, &info, DIB_RGB_COLORS, &mut bits, None, 0).ok()?;
        if bits.is_null() {
            let _ = DeleteObject(HGDIOBJ(color.0));
            return None;
        }
        let dst = std::slice::from_raw_parts_mut(bits as *mut u8, rgba.len());
        for (d, s) in dst.chunks_exact_mut(4).zip(rgba.chunks_exact(4)) {
            d.copy_from_slice(&[s[2], s[1], s[0], s[3]]);
        }
        let mask_row = size.div_ceil(16) as usize * 2;
        let mask_bits = vec![0u8; mask_row * size as usize];
        let mask = CreateBitmap(side, side, 1, 1, Some(mask_bits.as_ptr().cast()));
        let icon = CreateIconIndirect(&ICONINFO { fIcon: true.into(), xHotspot: 0, yHotspot: 0, hbmMask: mask, hbmColor: color });
        let _ = DeleteObject(HGDIOBJ(color.0));
        let _ = DeleteObject(HGDIOBJ(mask.0));
        icon.ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icon_decodes_at_tray_sizes() {
        let png = image::load_from_memory_with_format(ICON_PNG, image::ImageFormat::Png).unwrap().to_rgba8();
        assert_eq!((png.width(), png.height()), (64, 64));
        for size in [16, 20, 24, 32, 48] {
            let img = image::imageops::resize(&png, size, size, image::imageops::FilterType::Triangle);
            let icon = icon_from_rgba(img.as_raw(), size).expect("icon");
            // SAFETY: the icon was just created here.
            unsafe { DestroyIcon(icon).unwrap() };
        }
    }
}
