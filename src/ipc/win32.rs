// Named-pipe transport: a byte-mode pipe per session and user, and a named
// mutex as the instance lock. Pipe handles are overlapped so reads and
// writes can really time out (std's File has no timeouts).
//
// Session 0 has no desktop. SSH runs commands there. A daemon there would
// show nothing and get no hotkeys, so none starts there, and a CLI there
// talks to the daemon of the same user in another session instead (the
// console first, then Remote Desktop). Any other
// session, local or Remote Desktop, has its own desktop and its own daemon.

use std::io::{self, Read, Write};
use std::ffi::OsStr;
use std::fs::File;
use std::marker::PhantomData;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{
    ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, ERROR_BROKEN_PIPE, ERROR_IO_PENDING, ERROR_NO_DATA,
    ERROR_OPERATION_ABORTED, ERROR_PIPE_BUSY, ERROR_PIPE_CONNECTED, GENERIC_READ, GENERIC_WRITE, GetLastError, HANDLE,
    HANDLE_FLAG_INHERIT, HLOCAL, LocalFree, SetHandleInformation, WAIT_TIMEOUT,
};
use windows::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
};
use windows::Win32::Security::{
    GetTokenInformation, LookupAccountNameW, PSECURITY_DESCRIPTOR, PSID, SECURITY_ATTRIBUTES, SID_NAME_USE, TOKEN_QUERY,
    TOKEN_USER, TokenUser,
};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED, FILE_SHARE_NONE, OPEN_EXISTING,
    PIPE_ACCESS_DUPLEX, ReadFile, SECURITY_IDENTIFICATION, SECURITY_SQOS_PRESENT, WriteFile,
};
use windows::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
use windows::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS,
    PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT, WaitNamedPipeW,
};
use windows::Win32::System::RemoteDesktop::{
    ProcessIdToSessionId, WTS_CURRENT_SERVER_HANDLE, WTS_SESSION_INFO_1W, WTSActive, WTSEnumerateSessionsExW,
    WTSFreeMemoryExW, WTSGetActiveConsoleSessionId, WTSTypeSessionInfoLevel1,
};
use windows::Win32::System::Threading::{
    CREATE_BREAKAWAY_FROM_JOB, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT, CreateEventW,
    CreateMutexW, CreateProcessW, DeleteProcThreadAttributeList, EXTENDED_STARTUPINFO_PRESENT, GetCurrentProcess,
    GetCurrentProcessId, INFINITE, InitializeProcThreadAttributeList, LPPROC_THREAD_ATTRIBUTE_LIST, OpenMutexW,
    OpenProcessToken, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, PROCESS_CREATION_FLAGS, PROCESS_INFORMATION,
    STARTF_USESTDHANDLES, STARTUPINFOEXW, STARTUPINFOW, SYNCHRONIZATION_SYNCHRONIZE, UpdateProcThreadAttribute,
    WaitForSingleObject,
};
use windows::core::{PCWSTR, PWSTR};

/// Pipe buffer size: large enough that every answer (the voice list is
/// the longest) fits without waiting for the client to read.
const BUFFER: u32 = 64 * 1024;

/// How long a client waits while every pipe instance is taken.
const BUSY_WAIT: Duration = Duration::from_secs(3);

/// Names derived from the session and user, computed once.
struct Names {
    /// This process runs in session 0, which has no desktop.
    no_desktop: bool,
    /// `\\.\pipe\translate-<session>-<hash>` of the daemon's session,
    /// nul-terminated. Pipe names are machine-wide.
    pipe: Vec<u16>,
    pipe_text: String,
    /// `Local\translate-<hash>`, nul-terminated. Local is per session.
    mutex: Vec<u16>,
    /// The same mutex seen from here: `Local\` in the daemon's own
    /// session, `Session\<id>\` from session 0.
    mutex_seen: Vec<u16>,
    /// The user's SID, for the pipe's DACL.
    sid: Option<String>,
}

fn names() -> &'static Names {
    static NAMES: OnceLock<Names> = OnceLock::new();
    NAMES.get_or_init(|| {
        let sid = user_sid();
        // Pipe names are visible to every local user: hash the identity
        // so the user name never shows up in clear.
        let who = sid.clone().or_else(|| std::env::var("USERNAME").ok()).unwrap_or_default();
        let hash = format!("{:016x}", fnv1a(who.as_bytes()));
        let mut own = 0u32;
        // SAFETY: plain query about our own process into a local.
        let _ = unsafe { ProcessIdToSessionId(GetCurrentProcessId(), &mut own) };
        let no_desktop = own == 0;
        // SAFETY: no arguments. 0xFFFFFFFF while no session is attached
        // to the console.
        let console = unsafe { WTSGetActiveConsoleSessionId() };
        let session = if !no_desktop {
            own
        } else if let Some(s) = sid.as_deref().and_then(|sid| daemon_session(sid, &hash, console)) {
            s
        } else if console != u32::MAX {
            console
        } else {
            own
        };
        let mutex_seen = if session == own {
            format!(r"Local\translate-{hash}")
        } else {
            format!(r"Session\{session}\translate-{hash}")
        };
        let pipe_text = format!(r"\\.\pipe\translate-{session}-{hash}");
        Names {
            no_desktop,
            pipe: wide(&pipe_text),
            pipe_text,
            mutex: wide(&format!(r"Local\translate-{hash}")),
            mutex_seen: wide(&mutex_seen),
            sid,
        }
    })
}

/// For a CLI in session 0: the session of this user's running daemon. The
/// console session first, then active ones (Remote Desktop), then the
/// rest. Only sessions this same user is logged on to count, and only
/// one whose instance lock exists. None if there is no such session.
fn daemon_session(sid: &str, hash: &str, console: u32) -> Option<u32> {
    let mut level = 1u32;
    let mut info: *mut WTS_SESSION_INFO_1W = std::ptr::null_mut();
    let mut count = 0u32;
    // SAFETY: out-pointers to locals. The array is freed below.
    unsafe { WTSEnumerateSessionsExW(Some(WTS_CURRENT_SERVER_HANDLE), &mut level, 0, &mut info, &mut count) }.ok()?;
    let mut found: Vec<(u8, u32)> = Vec::new();
    if !info.is_null() {
        // SAFETY: the call above returned `count` entries at `info`.
        let list = unsafe { std::slice::from_raw_parts(info, count as usize) };
        for s in list.iter().filter(|s| s.SessionId != 0 && !s.pUserName.is_null()) {
            // SAFETY: nul-terminated strings inside the array (checked
            // for null), freed only after the loop.
            let (user, domain) = unsafe {
                let domain = if s.pDomainName.is_null() { Ok(String::new()) } else { s.pDomainName.to_string() };
                (s.pUserName.to_string().unwrap_or_default(), domain.unwrap_or_default())
            };
            if user.is_empty() || account_sid(&domain, &user).as_deref() != Some(sid) {
                continue;
            }
            let rank = if s.SessionId == console { 0 } else if s.State == WTSActive { 1 } else { 2 };
            found.push((rank, s.SessionId));
        }
        // SAFETY: frees the array from WTSEnumerateSessionsExW, once.
        let _ = unsafe { WTSFreeMemoryExW(WTSTypeSessionInfoLevel1, info as *const _, count) };
    }
    found.sort();
    found.into_iter().map(|(_, id)| id).find(|&id| {
        let name = wide(&format!(r"Session\{id}\translate-{hash}"));
        // SAFETY: nul-terminated name. The handle is closed at once.
        match unsafe { OpenMutexW(SYNCHRONIZATION_SYNCHRONIZE, false, PCWSTR(name.as_ptr())) } {
            Ok(h) => {
                // SAFETY: a fresh handle, closed here.
                drop(unsafe { OwnedHandle::from_raw_handle(h.0) });
                true
            }
            Err(_) => false,
        }
    })
}

/// The string SID of the account `domain\user`, or None.
fn account_sid(domain: &str, user: &str) -> Option<String> {
    let account = wide(&if domain.is_empty() { user.to_string() } else { format!(r"{domain}\{user}") });
    let (mut sid_len, mut dom_len) = (0u32, 0u32);
    let mut kind = SID_NAME_USE::default();
    // SAFETY: size query only, no buffers.
    let _ = unsafe { LookupAccountNameW(None, PCWSTR(account.as_ptr()), None, &mut sid_len, None, &mut dom_len, &mut kind) };
    if sid_len == 0 {
        return None;
    }
    // u64 elements keep the SID aligned.
    let mut sid = vec![0u64; (sid_len as usize).div_ceil(8)];
    let mut dom = vec![0u16; dom_len.max(1) as usize];
    // SAFETY: the buffers hold the sizes the call above asked for.
    unsafe {
        LookupAccountNameW(
            None,
            PCWSTR(account.as_ptr()),
            Some(PSID(sid.as_mut_ptr().cast())),
            &mut sid_len,
            Some(PWSTR(dom.as_mut_ptr())),
            &mut dom_len,
            &mut kind,
        )
    }
    .ok()?;
    let mut text = PWSTR::null();
    // SAFETY: the SID lives in `sid`. The string is LocalAlloc'd and freed below.
    unsafe { ConvertSidToStringSidW(PSID(sid.as_mut_ptr().cast()), &mut text) }.ok()?;
    // SAFETY: nul-terminated string from the call above.
    let out = unsafe { text.to_string() }.ok();
    // SAFETY: frees the string allocated by ConvertSidToStringSidW.
    unsafe { LocalFree(Some(HLOCAL(text.0.cast()))) };
    out
}

/// For a CLI in session 0 with no daemon on the desktop: none starts here.
pub const NOT_ON_DESKTOP: &str = "daemon not running on the desktop. Start translate there first.";

/// False in session 0 (SSH), where no daemon may start.
pub fn can_start_daemon() -> bool {
    !names().no_desktop
}

/// FNV-1a: stable across builds, unlike std's hasher.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The win32 error code inside a windows-rs error (HRESULT_FROM_WIN32).
fn win32_code(e: &windows::core::Error) -> u32 {
    let hr = e.code().0 as u32;
    if hr & 0xFFFF_0000 == 0x8007_0000 { hr & 0xFFFF } else { hr }
}

fn io_error(e: windows::core::Error) -> io::Error {
    io::Error::from_raw_os_error(win32_code(&e) as i32)
}

fn raw(h: &OwnedHandle) -> HANDLE {
    HANDLE(h.as_raw_handle())
}

/// The string SID of the user running this process.
fn user_sid() -> Option<String> {
    let mut token = HANDLE::default();
    // SAFETY: pseudo handle of our own process, token handle written to a local.
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) }.ok()?;
    // SAFETY: a fresh handle we own from here on.
    let token = unsafe { OwnedHandle::from_raw_handle(token.0) };
    let mut len = 0u32;
    // SAFETY: size query only, no buffer.
    let _ = unsafe { GetTokenInformation(raw(&token), TokenUser, None, 0, &mut len) };
    if len == 0 {
        return None;
    }
    // u64 elements keep the TOKEN_USER aligned.
    let mut buf = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: the buffer holds `len` bytes.
    unsafe { GetTokenInformation(raw(&token), TokenUser, Some(buf.as_mut_ptr().cast()), len, &mut len) }.ok()?;
    // SAFETY: filled by the call above with a TOKEN_USER and the SID it points into.
    let user = unsafe { &*buf.as_ptr().cast::<TOKEN_USER>() };
    let mut text = PWSTR::null();
    // SAFETY: the SID lives in `buf`. The string is LocalAlloc'd and freed below.
    unsafe { ConvertSidToStringSidW(user.User.Sid, &mut text) }.ok()?;
    // SAFETY: nul-terminated string from the call above.
    let sid = unsafe { text.to_string() }.ok();
    // SAFETY: frees the string allocated by ConvertSidToStringSidW.
    unsafe { LocalFree(Some(HLOCAL(text.0.cast()))) };
    sid
}

/// An owner-only security descriptor for the pipe (LocalAlloc'd).
struct Security(PSECURITY_DESCRIPTOR);

// SAFETY: a pointer to memory this value owns alone and never mutates.
unsafe impl Send for Security {}
// SAFETY: as above, only read after creation.
unsafe impl Sync for Security {}

impl Security {
    /// Full access for this user and SYSTEM, nobody else.
    fn owner_only(sid: &str) -> Option<Self> {
        let sddl = wide(&format!("D:P(A;;GA;;;{sid})(A;;GA;;;SY)"));
        let mut sd = PSECURITY_DESCRIPTOR::default();
        // SAFETY: nul-terminated input, the descriptor is written to a local we own.
        unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(PCWSTR(sddl.as_ptr()), SDDL_REVISION_1, &mut sd, None)
        }
        .ok()?;
        Some(Self(sd))
    }
}

impl Drop for Security {
    fn drop(&mut self) {
        // SAFETY: allocated by ConvertStringSecurityDescriptorToSecurityDescriptorW.
        unsafe { LocalFree(Some(HLOCAL(self.0.0))) };
    }
}

/// A manual-reset event for overlapped calls.
fn event() -> io::Result<OwnedHandle> {
    // SAFETY: unnamed event with default security.
    let h = unsafe { CreateEventW(None, true, false, PCWSTR::null()) }.map_err(io_error)?;
    // SAFETY: a fresh handle we own from here on.
    Ok(unsafe { OwnedHandle::from_raw_handle(h.0) })
}

/// Run one overlapped call on `handle` and wait for it, at most
/// `timeout_ms` (INFINITE = no limit). A late call is cancelled and
/// reported as TimedOut.
fn overlapped(
    handle: HANDLE,
    event: &OwnedHandle,
    timeout_ms: u32,
    start: impl FnOnce(*mut OVERLAPPED) -> windows::core::Result<()>,
) -> io::Result<usize> {
    let mut ov = OVERLAPPED { hEvent: raw(event), ..Default::default() };
    match start(&mut ov) {
        Ok(()) => {}
        Err(e) if win32_code(&e) == ERROR_IO_PENDING.0 => {
            // SAFETY: waits on our own event.
            if unsafe { WaitForSingleObject(raw(event), timeout_ms) } == WAIT_TIMEOUT {
                // SAFETY: cancels only this call. `ov` and the buffer stay
                // alive until GetOverlappedResult below sees it finish.
                let _ = unsafe { CancelIoEx(handle, Some(&ov)) };
            }
        }
        Err(e) => return Err(io_error(e)),
    }
    let mut n = 0u32;
    // SAFETY: waits until the call (or its cancellation) is done, so no
    // pointer handed to it outlives this frame.
    match unsafe { GetOverlappedResult(handle, &ov, &mut n, true) } {
        Ok(()) => Ok(n as usize),
        Err(e) if win32_code(&e) == ERROR_OPERATION_ABORTED.0 => Err(io::ErrorKind::TimedOut.into()),
        Err(e) => Err(io_error(e)),
    }
}

fn timeout_ms(timeout: Option<Duration>) -> io::Result<u32> {
    match timeout {
        None => Ok(INFINITE),
        // Same contract as std's sockets.
        Some(d) if d.is_zero() => Err(io::Error::new(io::ErrorKind::InvalidInput, "zero timeout")),
        Some(d) => Ok(d.as_millis().clamp(1, u128::from(INFINITE - 1)) as u32),
    }
}

/// One client connection (Read + Write, with timeouts).
pub struct Conn {
    pipe: OwnedHandle,
    event: OwnedHandle,
    read_ms: AtomicU32,
    write_ms: AtomicU32,
}

impl Conn {
    fn new(pipe: OwnedHandle) -> io::Result<Self> {
        Ok(Self { pipe, event: event()?, read_ms: AtomicU32::new(INFINITE), write_ms: AtomicU32::new(INFINITE) })
    }

    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.read_ms.store(timeout_ms(timeout)?, Ordering::Relaxed);
        Ok(())
    }

    pub fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.write_ms.store(timeout_ms(timeout)?, Ordering::Relaxed);
        Ok(())
    }
}

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let h = raw(&self.pipe);
        let len = buf.len().min(u32::MAX as usize);
        let res = overlapped(h, &self.event, self.read_ms.load(Ordering::Relaxed), |ov| {
            // SAFETY: `buf` and `ov` outlive the call (overlapped waits for it).
            unsafe { ReadFile(h, Some(&mut buf[..len]), None, Some(ov)) }
        });
        match res {
            // The other end closed: end of stream.
            Err(e) if e.raw_os_error() == Some(ERROR_BROKEN_PIPE.0 as i32) => Ok(0),
            r => r,
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let h = raw(&self.pipe);
        let len = buf.len().min(u32::MAX as usize);
        overlapped(h, &self.event, self.write_ms.load(Ordering::Relaxed), |ov| {
            // SAFETY: `buf` and `ov` outlive the call (overlapped waits for it).
            unsafe { WriteFile(h, Some(&buf[..len]), None, Some(ov)) }
        })
    }

    // Writes go straight into the pipe. Closing the handle (no
    // DisconnectNamedPipe, which would drop unread data) lets the client
    // read the answer to the end.
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub fn runtime_dir() -> PathBuf {
    crate::sys::runtime_dir().unwrap_or_else(std::env::temp_dir)
}

/// Where the daemon listens, for people (`status`).
pub fn endpoint() -> String {
    names().pipe_text.clone()
}

/// True while a daemon holds the instance lock (running or still starting).
pub fn instance_locked() -> bool {
    // SAFETY: nul-terminated name. The handle is closed at once.
    match unsafe { OpenMutexW(SYNCHRONIZATION_SYNCHRONIZE, false, PCWSTR(names().mutex_seen.as_ptr())) } {
        Ok(h) => {
            // SAFETY: a fresh handle, closed here.
            drop(unsafe { OwnedHandle::from_raw_handle(h.0) });
            true
        }
        Err(_) => false,
    }
}

/// Held by the daemon for its whole life. The mutex exists as long as a
/// handle to it is open, so it goes away with the daemon process.
pub struct InstanceLock {
    _mutex: OwnedHandle,
}

/// Take the instance lock. None = another daemon holds it.
pub fn try_lock_instance() -> io::Result<Option<InstanceLock>> {
    if names().no_desktop {
        return Err(io::Error::other("this session has no desktop. Start translate on the desktop."));
    }
    // Retry briefly: a CLI's instance_locked() probe keeps the mutex
    // alive for an instant after a daemon quit.
    let mut tries = 0;
    loop {
        // SAFETY: nul-terminated name, default security, not owned.
        let h = unsafe { CreateMutexW(None, false, PCWSTR(names().mutex.as_ptr())) }.map_err(io_error)?;
        // SAFETY: reads this thread's last error, set by CreateMutexW.
        let existed = unsafe { GetLastError() } == ERROR_ALREADY_EXISTS;
        // SAFETY: a fresh handle we own from here on.
        let mutex = unsafe { OwnedHandle::from_raw_handle(h.0) };
        if !existed {
            return Ok(Some(InstanceLock { _mutex: mutex }));
        }
        drop(mutex);
        if tries >= 10 {
            return Ok(None);
        }
        tries += 1;
        thread::sleep(Duration::from_millis(20));
    }
}

/// Open a client end of the pipe `name` (nul-terminated).
fn connect_to(name: &[u16]) -> io::Result<Conn> {
    let deadline = Instant::now() + BUSY_WAIT;
    loop {
        // SAFETY: nul-terminated name. Identification level only: the
        // server cannot act as this user.
        let res = unsafe {
            CreateFileW(
                PCWSTR(name.as_ptr()),
                (GENERIC_READ | GENERIC_WRITE).0,
                FILE_SHARE_NONE,
                None,
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION,
                None,
            )
        };
        match res {
            // SAFETY: a fresh handle we own from here on.
            Ok(h) => return Conn::new(unsafe { OwnedHandle::from_raw_handle(h.0) }),
            Err(e) if win32_code(&e) == ERROR_PIPE_BUSY.0 => {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "the daemon is busy"));
                }
                // SAFETY: nul-terminated name. Returns early if an instance frees up.
                let _ = unsafe { WaitNamedPipeW(PCWSTR(name.as_ptr()), left.as_millis().max(1) as u32) };
            }
            Err(e) => return Err(io_error(e)),
        }
    }
}

pub fn connect() -> io::Result<Conn> {
    connect_to(&names().pipe)
}

/// The server side. One instance is always waiting, so a client never
/// finds the name gone while the daemon runs.
pub struct Listener {
    name: Vec<u16>,
    security: Option<Security>,
    pending: Mutex<Option<OwnedHandle>>,
}

impl Listener {
    fn new(name: Vec<u16>, security: Option<Security>) -> io::Result<Self> {
        let listener = Self { name, security, pending: Mutex::new(None) };
        // Fails if anyone else already owns the name.
        let first = listener.instance(true)?;
        *listener.pending.lock().unwrap_or_else(PoisonError::into_inner) = Some(first);
        Ok(listener)
    }

    fn instance(&self, first: bool) -> io::Result<OwnedHandle> {
        let mut open = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED;
        if first {
            open |= FILE_FLAG_FIRST_PIPE_INSTANCE;
        }
        let attrs = self.security.as_ref().map(|sd| SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd.0.0,
            bInheritHandle: false.into(),
        });
        // SAFETY: nul-terminated name; `attrs` and its descriptor outlive the call.
        let h = unsafe {
            CreateNamedPipeW(
                PCWSTR(self.name.as_ptr()),
                open,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                BUFFER,
                BUFFER,
                0,
                attrs.as_ref().map(|a| a as *const _),
            )
        };
        if h.is_invalid() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a fresh handle we own from here on.
        Ok(unsafe { OwnedHandle::from_raw_handle(h.0) })
    }

    pub fn accept(&self) -> io::Result<Conn> {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        let pipe = match pending.take() {
            Some(p) => p,
            None => self.instance(false)?,
        };
        let event = event()?;
        if let Err(e) = wait_for_client(&pipe, &event) {
            // Keep an instance up before this one closes.
            *pending = self.instance(false).ok();
            return Err(e);
        }
        // Next instance first, so the next client can connect while this
        // one is served.
        *pending = self.instance(false).ok();
        Ok(Conn { pipe, event, read_ms: AtomicU32::new(INFINITE), write_ms: AtomicU32::new(INFINITE) })
    }
}

/// Block until a client connects to this server instance.
fn wait_for_client(pipe: &OwnedHandle, event: &OwnedHandle) -> io::Result<()> {
    let h = raw(pipe);
    let mut ov = OVERLAPPED { hEvent: raw(event), ..Default::default() };
    // SAFETY: `ov` stays alive until the call is done (waited for below).
    match unsafe { ConnectNamedPipe(h, Some(&mut ov)) } {
        Ok(()) => Ok(()),
        // Connected between CreateNamedPipeW and now. Nothing was queued,
        // so there is nothing to wait for.
        Err(e) if win32_code(&e) == ERROR_PIPE_CONNECTED.0 => Ok(()),
        // Connected and closed already. What it wrote is still in the
        // pipe: reads give it, then end of stream.
        Err(e) if win32_code(&e) == ERROR_NO_DATA.0 => Ok(()),
        Err(e) if win32_code(&e) == ERROR_IO_PENDING.0 => {
            let mut n = 0u32;
            // SAFETY: waits until the call is done, so `ov` outlives it.
            unsafe { GetOverlappedResult(h, &ov, &mut n, true) }.map_err(io_error)
        }
        Err(e) => Err(io_error(e)),
    }
}

/// Start listening. The caller holds the instance lock.
pub fn bind() -> io::Result<Listener> {
    let names = names();
    let security = names.sid.as_deref().and_then(Security::owner_only);
    Listener::new(names.pipe.clone(), security)
}

/// Start the daemon: no console, its own process group (a Ctrl+C in the
/// invoking console must not reach it), and out of the caller's job if
/// allowed, so closing the terminal does not take it along. It inherits
/// the log handle and nothing else. std's Command would hand it every
/// inheritable handle of this process, the caller's pipe ends too, and a
/// caller that reads our output to the end would wait for the daemon.
pub fn spawn_daemon(exe: &Path, env: Option<(&str, &str)>, log: Option<File>) -> io::Result<()> {
    let output = match log {
        Some(f) => f,
        None => std::fs::OpenOptions::new().write(true).open("NUL")?,
    };
    let input = File::open("NUL")?;
    let inherit = [HANDLE(input.as_raw_handle()), HANDLE(output.as_raw_handle())];
    for h in inherit {
        // SAFETY: handles we opened above and close on return. Only
        // inheritable handles may go in the list.
        unsafe { SetHandleInformation(h, HANDLE_FLAG_INHERIT.0, HANDLE_FLAG_INHERIT) }.map_err(io_error)?;
    }
    let list = AttributeList::handles(&inherit)?;
    let info = STARTUPINFOEXW {
        StartupInfo: STARTUPINFOW {
            cb: size_of::<STARTUPINFOEXW>() as u32,
            dwFlags: STARTF_USESTDHANDLES,
            hStdInput: inherit[0],
            hStdOutput: inherit[1],
            hStdError: inherit[1],
            ..Default::default()
        },
        lpAttributeList: list.ptr,
    };
    let app = wide_os(exe.as_os_str());
    let block = env.map(|(k, v)| env_block(k, v));
    let flags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT;
    let mut result = Ok(());
    // A job that does not allow breakaway refuses the first try.
    for extra in [CREATE_BREAKAWAY_FROM_JOB, PROCESS_CREATION_FLAGS(0)] {
        // CreateProcessW may write to the command line: a fresh copy each try.
        let quote = u16::from(b'"');
        let mut line = vec![quote];
        line.extend(&app[..app.len() - 1]);
        line.extend([quote, 0]);
        let mut pi = PROCESS_INFORMATION::default();
        // SAFETY: every pointer is to a nul-terminated buffer, the startup
        // info, the attribute list and the handles it names, all alive
        // until this function returns.
        result = unsafe {
            CreateProcessW(
                PCWSTR(app.as_ptr()),
                Some(PWSTR(line.as_mut_ptr())),
                None,
                None,
                true,
                flags | extra,
                block.as_ref().map(|b| b.as_ptr().cast()),
                PCWSTR::null(),
                &info.StartupInfo,
                &mut pi,
            )
        };
        match &result {
            Ok(()) => {
                // SAFETY: fresh handles from CreateProcessW, closed here.
                unsafe {
                    drop(OwnedHandle::from_raw_handle(pi.hThread.0));
                    drop(OwnedHandle::from_raw_handle(pi.hProcess.0));
                }
                return Ok(());
            }
            Err(e) if win32_code(e) == ERROR_ACCESS_DENIED.0 => continue,
            Err(_) => break,
        }
    }
    result.map_err(io_error)
}

/// A process attribute list that lets a child inherit only `handles`.
struct AttributeList<'a> {
    /// u64 elements keep the list aligned. Only touched through `ptr`.
    _buf: Vec<u64>,
    ptr: LPPROC_THREAD_ATTRIBUTE_LIST,
    /// The list points into the handle array.
    _handles: PhantomData<&'a [HANDLE]>,
}

impl<'a> AttributeList<'a> {
    fn handles(handles: &'a [HANDLE]) -> io::Result<Self> {
        let mut size = 0usize;
        // SAFETY: size query only, no list.
        let _ = unsafe { InitializeProcThreadAttributeList(None, 1, None, &mut size) };
        let mut buf = vec![0u64; size.div_ceil(8)];
        let ptr = LPPROC_THREAD_ATTRIBUTE_LIST(buf.as_mut_ptr().cast());
        // SAFETY: the buffer holds `size` bytes.
        unsafe { InitializeProcThreadAttributeList(Some(ptr), 1, None, &mut size) }.map_err(io_error)?;
        // From here on Drop deletes the list.
        let list = Self { _buf: buf, ptr, _handles: PhantomData };
        // SAFETY: the list borrows `handles` for its whole life.
        unsafe {
            UpdateProcThreadAttribute(
                list.ptr,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                Some(handles.as_ptr().cast()),
                size_of_val(handles),
                None,
                None,
            )
        }
        .map_err(io_error)?;
        Ok(list)
    }
}

impl Drop for AttributeList<'_> {
    fn drop(&mut self) {
        // SAFETY: initialized in `handles`, and nothing uses it after this.
        unsafe { DeleteProcThreadAttributeList(self.ptr) };
    }
}

fn wide_os(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(std::iter::once(0)).collect()
}

/// This process's environment with `key` set to `value`, as a
/// CreateProcessW block: `k=v` strings, each nul-terminated, then a nul.
fn env_block(key: &str, value: &str) -> Vec<u16> {
    let mut block = Vec::new();
    for (k, v) in std::env::vars_os() {
        if k.to_string_lossy().eq_ignore_ascii_case(key) {
            continue;
        }
        block.extend(k.encode_wide());
        block.push(u16::from(b'='));
        block.extend(v.encode_wide());
        block.push(0);
    }
    block.extend(OsStr::new(&format!("{key}={value}")).encode_wide());
    block.extend([0, 0]);
    block
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};

    fn test_pipe(tag: &str) -> Vec<u16> {
        wide(&format!(r"\\.\pipe\translate-test-{}-{tag}", std::process::id()))
    }

    fn under_wine() -> bool {
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        // SAFETY: looks up an export of the already loaded ntdll.
        unsafe {
            GetModuleHandleW(windows::core::w!("ntdll.dll"))
                .is_ok_and(|m| GetProcAddress(m, windows::core::s!("wine_get_version")).is_some())
        }
    }

    #[test]
    fn names_hide_the_user() {
        let n = names();
        assert!(n.pipe_text.starts_with(r"\\.\pipe\translate-"));
        if let Ok(user) = std::env::var("USERNAME") {
            if !user.is_empty() {
                assert!(!n.pipe_text.to_lowercase().contains(&user.to_lowercase()));
            }
        }
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn line_round_trip() {
        let name = test_pipe("rt");
        let security = user_sid().as_deref().and_then(Security::owner_only);
        assert!(security.is_some());
        let listener = Listener::new(name.clone(), security).unwrap();
        // A second server on the same name is refused. Wine does not
        // enforce FILE_FLAG_FIRST_PIPE_INSTANCE.
        if !under_wine() {
            assert!(Listener::new(name.clone(), None).is_err());
        }
        let server = thread::spawn(move || {
            for _ in 0..2 {
                let mut conn = listener.accept().unwrap();
                conn.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                let mut line = String::new();
                BufReader::new((&mut conn).take(4096)).read_line(&mut line).unwrap();
                writeln!(conn, "ok {}", line.trim()).unwrap();
            }
        });
        for word in ["status", "dub"] {
            let mut c = connect_to(&name).unwrap();
            c.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            writeln!(c, "{word}").unwrap();
            let mut line = String::new();
            BufReader::new((&mut c).take(4096)).read_line(&mut line).unwrap();
            assert_eq!(line, format!("ok {word}\n"));
        }
        server.join().unwrap();
    }

    #[test]
    fn read_times_out() {
        let name = test_pipe("to");
        let listener = Listener::new(name.clone(), None).unwrap();
        let server = thread::spawn(move || {
            let conn = listener.accept().unwrap();
            // Hold the connection open without writing.
            thread::sleep(Duration::from_millis(600));
            drop(conn);
        });
        let mut c = connect_to(&name).unwrap();
        c.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
        let start = Instant::now();
        let err = c.read(&mut [0u8; 16]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(start.elapsed() < Duration::from_millis(550));
        server.join().unwrap();
        // The server closed: end of stream, not an error.
        c.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        assert_eq!(c.read(&mut [0u8; 16]).unwrap(), 0);
    }

    #[test]
    fn line_from_a_client_gone_before_accept() {
        let name = test_pipe("gone");
        let listener = Listener::new(name.clone(), None).unwrap();
        let mut c = connect_to(&name).unwrap();
        writeln!(c, "toggle").unwrap();
        drop(c);
        let mut conn = listener.accept().unwrap();
        conn.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut line = String::new();
        BufReader::new((&mut conn).take(4096)).read_line(&mut line).unwrap();
        assert_eq!(line, "toggle\n");
        assert_eq!(conn.read(&mut [0u8; 16]).unwrap(), 0);
    }

    #[test]
    fn no_server_is_not_found() {
        let err = connect_to(&test_pipe("none")).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }
}
