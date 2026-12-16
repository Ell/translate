// Unix-socket transport: $XDG_RUNTIME_DIR/translate.sock, and an exclusive
// flock on $XDG_RUNTIME_DIR/translate.lock as the instance lock.

use nix::errno::Errno;
use nix::fcntl::{Flock, FlockArg};
use std::fs::File;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;
use std::thread;
use std::time::Duration;

/// One client connection (Read + Write, with timeouts).
pub type Conn = UnixStream;

pub fn runtime_dir() -> PathBuf {
    crate::sys::runtime_dir().unwrap_or_else(|| PathBuf::from("/tmp"))
}

fn socket_path() -> PathBuf {
    runtime_dir().join("translate.sock")
}

/// Where the daemon listens, for people (`status`).
pub fn endpoint() -> String {
    socket_path().display().to_string()
}

fn lock_path() -> PathBuf {
    runtime_dir().join("translate.lock")
}

fn open_lock_file() -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(lock_path())
}

/// True while a daemon holds the instance lock (running or still starting).
pub fn instance_locked() -> bool {
    let Ok(f) = open_lock_file() else {
        return false;
    };
    // Probe with a SHARED lock, released again on drop: concurrent probes
    // (e.g. one waybar module per monitor polling `status --json` at the
    // same moment) never see each other as a daemon; only the daemon's
    // exclusive lock makes this fail.
    matches!(
        Flock::lock(f, FlockArg::LockSharedNonblock),
        Err((_, Errno::EWOULDBLOCK))
    )
}

/// Held by the daemon for its whole life.
pub struct InstanceLock {
    _lock: Flock<File>,
}

/// Take the instance lock. None = another daemon holds it.
pub fn try_lock_instance() -> std::io::Result<Option<InstanceLock>> {
    let mut f = open_lock_file()?;
    // Retry briefly: a CLI's instance_locked() probe holds it for an instant.
    let mut tries = 0;
    loop {
        match Flock::lock(f, FlockArg::LockExclusiveNonblock) {
            Ok(lock) => return Ok(Some(InstanceLock { _lock: lock })),
            Err((back, Errno::EWOULDBLOCK)) if tries < 10 => {
                f = back;
                tries += 1;
                thread::sleep(Duration::from_millis(20));
            }
            Err((_, Errno::EWOULDBLOCK)) => return Ok(None),
            Err((_, e)) => return Err(e.into()),
        }
    }
}

pub fn connect() -> std::io::Result<Conn> {
    UnixStream::connect(socket_path())
}

pub struct Listener(UnixListener);

impl Listener {
    pub fn accept(&self) -> std::io::Result<Conn> {
        self.0.accept().map(|(c, _)| c)
    }
}

/// Start listening. The caller holds the instance lock.
pub fn bind() -> std::io::Result<Listener> {
    let path = socket_path();
    // We hold the lock, so any socket file left here is stale.
    match std::fs::remove_file(&path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let listener = UnixListener::bind(&path).map_err(|e| {
        std::io::Error::new(e.kind(), format!("ipc bind {}: {e}", path.display()))
    })?;
    Ok(Listener(listener))
}

/// Own process group: a Ctrl-C / SIGHUP aimed at the invoking shell or
/// keybind runner must not take the daemon down with it.
pub fn detach(cmd: &mut Command) {
    cmd.process_group(0);
}
