//! Game audio capture on Windows. Not there yet: `audio::start` refuses
//! first, and these fail if reached anyway. Same API as capture.rs.

use std::process::Child;

use anyhow::{Result, bail};

const UNSUPPORTED: &str = "Voice subtitles aren't supported on Windows yet.";

// audio.rs matches on these, but the stub never makes one.
#[allow(dead_code)]
#[derive(PartialEq, Eq)]
pub enum Target {
    /// Default output device: everything you hear.
    DefaultMonitor(String),
    /// A capture or output device by name.
    Device(String),
    /// One application's audio (by process).
    SinkInput(u32),
}

impl Target {
    /// For logs: never includes a device or application name.
    pub fn kind(&self) -> String {
        match self {
            Self::DefaultMonitor(_) => "default output monitor".into(),
            Self::Device(_) => "matched device".into(),
            Self::SinkInput(i) => format!("matched app stream #{i}"),
        }
    }
}

pub fn resolve(_source: &str) -> Result<Target> {
    bail!(UNSUPPORTED)
}

/// Starts recording; read little-endian f32 samples from its stdout.
pub fn spawn(_target: &Target) -> Result<Child> {
    bail!(UNSUPPORTED)
}
