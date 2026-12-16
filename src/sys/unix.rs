use std::ffi::OsStr;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

/// First thing in `main`. Nothing to set up here.
pub fn init_process() {}

/// Create (or truncate) `path` for writing, readable by this user only.
pub fn private_file(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
}

/// A helper process (nvidia-smi, our own subcommands).
pub fn quiet_command(program: impl AsRef<OsStr>) -> Command {
    Command::new(program)
}

/// Show a folder in the desktop's file manager. Returns once it started.
pub fn open_path(path: &Path) -> io::Result<()> {
    let mut child = Command::new("xdg-open")
        .arg(path)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()?;
    // Reap it so it doesn't linger as a zombie.
    std::thread::spawn(move || child.wait());
    Ok(())
}

/// $XDG_RUNTIME_DIR: private to this user, never the shared /tmp.
pub fn runtime_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from)
}
