// Small OS seams the rest of the crate calls instead of Unix-only std
// APIs or external tools: process setup, private files, helper commands,
// opening a folder, the per-user runtime dir.

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::*;

#[cfg(windows)]
mod win32;
#[cfg(windows)]
pub use win32::*;
