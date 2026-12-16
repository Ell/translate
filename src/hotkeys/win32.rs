// RegisterHotKey on a thread of its own. WM_HOTKEY goes to the thread
// that registered the key, so registering, re-registering (`apply` posts
// WM_APPLY) and receiving all happen here. A press runs its command on a
// short-lived worker, so this loop never waits on the daemon.
//
// Release is not reported by RegisterHotKey. A hold bind polls
// GetAsyncKeyState on its worker until the key or a required modifier is
// up. No keyboard hook.

use super::{ALT, Bind, CTRL, Combo, SHIFT, WIN, takes_altgr_char, wait_release};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, GetKeyboardLayout, HOT_KEY_MODIFIERS, MAPVK_VK_TO_VSC, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT,
    MOD_SHIFT, MOD_WIN, MapVirtualKeyExW, RegisterHotKey, ToUnicodeEx, UnregisterHotKey, VK_CONTROL, VK_MENU, VK_SHIFT,
};
use windows::Win32::UI::WindowsAndMessaging::{GetMessageW, MSG, PM_NOREMOVE, PeekMessageW, PostThreadMessageW, WM_APP, WM_HOTKEY};

/// Posted by `apply`: register what `Shared::pending` holds.
const WM_APPLY: u32 = WM_APP + 1;

/// How often a held key is read.
const HOLD_POLL: Duration = Duration::from_millis(15);

#[derive(Default)]
struct Shared {
    /// The hotkey thread, once started.
    thread: Option<u32>,
    pending: Option<Vec<Bind>>,
    failed: Vec<String>,
    /// Bumped by each `apply`; `applied` catches up when the thread is done.
    generation: u64,
    applied: u64,
}

static SHARED: Mutex<Option<Shared>> = Mutex::new(None);
static APPLIED: Condvar = Condvar::new();

fn shared() -> MutexGuard<'static, Option<Shared>> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Register exactly `binds`, replacing the previous set. Waits briefly
/// for the thread so `failed()` is current when this returns.
pub fn apply(binds: Vec<Bind>) {
    let mut guard = shared();
    let s = guard.get_or_insert_with(Shared::default);
    s.pending = Some(binds);
    s.generation += 1;
    let generation = s.generation;
    let thread = match s.thread {
        Some(t) => t,
        None => match start() {
            Some(t) => {
                s.thread = Some(t);
                t
            }
            None => return,
        },
    };
    // SAFETY: posts a plain message (no pointers) to our own thread's queue.
    if let Err(e) = unsafe { PostThreadMessageW(thread, WM_APPLY, Default::default(), Default::default()) } {
        eprintln!("translate: hotkeys: post failed (error {})", win32_code(&e));
        return;
    }
    let _ = APPLIED.wait_timeout_while(guard, Duration::from_millis(500), |s| {
        s.as_ref().is_some_and(|s| s.applied < generation)
    });
}

/// Combos the system refused at the last `apply` (taken by another app).
pub fn failed() -> Vec<String> {
    shared().as_ref().map(|s| s.failed.clone()).unwrap_or_default()
}

/// Start the thread; its id once its message queue exists.
fn start() -> Option<u32> {
    let (tx, rx) = std::sync::mpsc::channel();
    let spawned = std::thread::Builder::new().name("translate-hotkeys".into()).spawn(move || {
        let mut msg = MSG::default();
        // SAFETY: `msg` is a valid out pointer. Peeking creates this
        // thread's message queue, so posts from `apply` are not lost.
        unsafe {
            let _ = PeekMessageW(&mut msg, None, WM_APP, WM_APP, PM_NOREMOVE);
        }
        // SAFETY: no preconditions.
        let _ = tx.send(unsafe { GetCurrentThreadId() });
        run();
    });
    if let Err(e) = spawned {
        eprintln!("translate: hotkeys: thread failed to start: {e}");
        return None;
    }
    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(id) => Some(id),
        Err(_) => {
            eprintln!("translate: hotkeys: thread did not start");
            None
        }
    }
}

/// One registered bind. Its id is its index plus one.
struct Slot {
    bind: Bind,
    /// A hold bind's worker is running: presses wait until it is done.
    holding: Arc<AtomicBool>,
}

fn run() {
    let mut slots: Vec<Option<Slot>> = Vec::new();
    let mut msg = MSG::default();
    loop {
        // SAFETY: `msg` is a valid out pointer. No window: thread messages only.
        let got = unsafe { GetMessageW(&mut msg, None, 0, 0) };
        if got.0 <= 0 {
            if got.0 < 0 {
                eprintln!("translate: hotkeys: message loop failed (error {})", last_error());
            }
            // Free the keys and let the next `apply` start a new thread.
            for (i, slot) in slots.iter().enumerate() {
                if slot.is_some() {
                    // SAFETY: unregisters an id this thread registered.
                    let _ = unsafe { UnregisterHotKey(None, i as i32 + 1) };
                }
            }
            if let Some(s) = shared().as_mut() {
                s.thread = None;
                s.failed.clear();
            }
            return;
        }
        match msg.message {
            WM_APPLY => register(&mut slots),
            WM_HOTKEY => {
                let id = msg.wParam.0;
                if let Some(Some(slot)) = id.checked_sub(1).and_then(|i| slots.get(i)) {
                    fire(slot);
                }
            }
            _ => {}
        }
    }
}

fn register(slots: &mut Vec<Option<Slot>>) {
    let (binds, generation) = {
        let mut guard = shared();
        let s = guard.get_or_insert_with(Shared::default);
        (s.pending.take(), s.generation)
    };
    if let Some(binds) = binds {
        for (i, slot) in slots.iter().enumerate() {
            if slot.is_some() {
                // SAFETY: unregisters an id this thread registered.
                let _ = unsafe { UnregisterHotKey(None, i as i32 + 1) };
            }
        }
        slots.clear();
        let mut failed = Vec::new();
        for (i, bind) in binds.into_iter().enumerate() {
            if takes_altgr_char(bind.combo, altgr_types) {
                eprintln!("translate: hotkey {} not registered: it types a character with AltGr on this keyboard", bind.combo);
                failed.push(bind.combo.to_string());
                slots.push(None);
                continue;
            }
            // SAFETY: no window: WM_HOTKEY is posted to this thread.
            match unsafe { RegisterHotKey(None, i as i32 + 1, modifiers(bind.combo), bind.combo.vk as u32) } {
                Ok(()) => slots.push(Some(Slot { bind, holding: Arc::new(AtomicBool::new(false)) })),
                Err(e) => {
                    eprintln!("translate: hotkey {} refused (error {})", bind.combo, win32_code(&e));
                    failed.push(bind.combo.to_string());
                    slots.push(None);
                }
            }
        }
        let ok = slots.iter().filter(|s| s.is_some()).count();
        eprintln!("translate: hotkeys: {ok} registered, {} refused", failed.len());
        shared().get_or_insert_with(Shared::default).failed = failed;
    }
    shared().get_or_insert_with(Shared::default).applied = generation;
    APPLIED.notify_all();
}

/// Run a press on a worker. A hold bind runs `<command> on`, waits for
/// the release, then runs `<command> off`.
fn fire(slot: &Slot) {
    if slot.bind.hold && slot.holding.swap(true, Ordering::AcqRel) {
        return;
    }
    let bind = slot.bind.clone();
    let holding = slot.holding.clone();
    let worker = std::thread::Builder::new().name("translate-hotkey".into()).spawn(move || {
        if !bind.hold {
            run_command(&bind.command);
            return;
        }
        run_command(&format!("{} on", bind.command));
        wait_release(bind.combo, key_down, || std::thread::sleep(HOLD_POLL));
        run_command(&format!("{} off", bind.command));
        holding.store(false, Ordering::Release);
    });
    if let Err(e) = worker {
        eprintln!("translate: hotkeys: worker failed to start: {e}");
        slot.holding.store(false, Ordering::Release);
    }
}

fn run_command(command: &str) {
    #[cfg(test)]
    if let Some(record) = tests::RUNNER.get() {
        return record(command);
    }
    crate::run_command(command);
}

/// Whether `vk` with Ctrl+Alt (AltGr), and Shift if `shift`, types a
/// character or starts a dead key on this thread's keyboard layout.
fn altgr_types(vk: u16, shift: bool) -> bool {
    let mut state = [0u8; 256];
    for key in [VK_CONTROL.0, VK_MENU.0, vk] {
        state[key as usize] = 0x80;
    }
    if shift {
        state[VK_SHIFT.0 as usize] = 0x80;
    }
    let mut out = [0u16; 8];
    // SAFETY: reads this thread's layout, then translates with our own key
    // state. Flag 0x4 leaves the kernel's keyboard state (dead keys) alone.
    let n = unsafe {
        let layout = GetKeyboardLayout(0);
        let scan = MapVirtualKeyExW(vk as u32, MAPVK_VK_TO_VSC, Some(layout));
        ToUnicodeEx(vk as u32, scan, &state, &mut out, 0x4, Some(layout))
    };
    n != 0
}

fn key_down(vk: u16) -> bool {
    // SAFETY: reads key state, no pointers.
    let state = unsafe { GetAsyncKeyState(vk as i32) };
    state as u16 & 0x8000 != 0
}

fn modifiers(combo: Combo) -> HOT_KEY_MODIFIERS {
    let mut m = MOD_NOREPEAT;
    for (bit, flag) in [(CTRL, MOD_CONTROL), (ALT, MOD_ALT), (SHIFT, MOD_SHIFT), (WIN, MOD_WIN)] {
        if combo.mods & bit != 0 {
            m |= flag;
        }
    }
    m
}

fn last_error() -> u32 {
    // SAFETY: no preconditions.
    unsafe { windows::Win32::Foundation::GetLastError() }.0
}

/// The Win32 error code inside an HRESULT from a failed call.
fn win32_code(e: &windows::core::Error) -> u32 {
    e.code().0 as u32 & 0xFFFF
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;
    use std::sync::mpsc::{Receiver, Sender};
    use windows::Win32::Foundation::{LPARAM, WPARAM};

    pub(super) static RUNNER: OnceLock<fn(&str)> = OnceLock::new();
    static RAN: Mutex<Option<Sender<String>>> = Mutex::new(None);

    fn record(command: &str) {
        if let Some(tx) = RAN.lock().unwrap().as_ref() {
            let _ = tx.send(command.to_string());
        }
    }

    fn next(rx: &Receiver<String>) -> String {
        rx.recv_timeout(Duration::from_secs(2)).unwrap_or_default()
    }

    fn press(id: usize) {
        let thread = shared().as_ref().and_then(|s| s.thread).unwrap();
        // SAFETY: a plain message to the hotkey thread, as the system would post it.
        unsafe { PostThreadMessageW(thread, WM_HOTKEY, WPARAM(id), LPARAM(0)) }.unwrap();
    }

    /// One test: the thread and the registrations are process-wide.
    #[test]
    fn registers_and_runs_commands() {
        let (tx, rx) = std::sync::mpsc::channel();
        *RAN.lock().unwrap() = Some(tx);
        let _ = RUNNER.set(record);
        let combo = |s| super::super::parse(s).unwrap();
        let bind = |s, command: &str, hold| Bind { combo: combo(s), command: command.into(), hold };

        // Without an interactive desktop (a service, an SSH session) Windows
        // refuses every hotkey with 1459. Nothing to test there.
        // SAFETY: registers and then frees a test id on this thread.
        let probe = unsafe { RegisterHotKey(None, 76, modifiers(combo("Ctrl+Alt+Shift+F16")), 0x7F) };
        if probe.as_ref().is_err_and(|e| win32_code(e) == 1459) {
            eprintln!("skipped: no interactive desktop");
            return;
        }
        // SAFETY: frees the probe id, if it was registered.
        let _ = unsafe { UnregisterHotKey(None, 76) };

        apply(vec![bind("Ctrl+Alt+Shift+F13", "capture", false), bind("Ctrl+Alt+Shift+F14", "peek", true)]);
        assert_eq!(failed(), Vec::<String>::new());

        // A taken combo is refused, with the system's error code.
        // SAFETY: registers and then frees a test id on this thread.
        let taken = unsafe { RegisterHotKey(None, 77, modifiers(combo("Ctrl+Alt+Shift+F15")), 0x7E) };
        assert!(taken.is_ok());
        // SAFETY: same combo again.
        let again = unsafe { RegisterHotKey(None, 78, modifiers(combo("Ctrl+Alt+Shift+F15")), 0x7E) };
        assert_eq!(again.map_err(|e| win32_code(&e)), Err(1409));

        apply(vec![
            bind("Ctrl+Alt+Shift+F15", "toggle", false),
            bind("Ctrl+Alt+Shift+F13", "capture", false),
            bind("Ctrl+Alt+Shift+F14", "peek", true),
        ]);
        assert_eq!(failed(), vec!["Ctrl+Alt+Shift+F15".to_string()]);
        // SAFETY: frees the test id registered above.
        let _ = unsafe { UnregisterHotKey(None, 77) };

        // Ids follow the bind order. The refused one does nothing.
        press(1);
        press(2);
        assert_eq!(next(&rx), "capture");
        // No key is down here, so the hold ends at once.
        press(3);
        assert_eq!(next(&rx), "peek on");
        assert_eq!(next(&rx), "peek off");
        press(99);
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err());

        apply(Vec::new());
        assert_eq!(failed(), Vec::<String>::new());
        press(2);
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err());
    }
}
