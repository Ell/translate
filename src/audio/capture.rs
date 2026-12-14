//! Game audio as 16 kHz mono f32 from a `parec` child (PipeWire's pulse
//! server resamples and downmixes). Nothing is written to disk: parec
//! streams raw PCM into our pipe.

use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use super::SAMPLE_RATE;

/// Application name of the dub's playback stream (dub.rs).
const DUB_APP_NAME: &str = "translate-dub";

#[derive(PartialEq, Eq)]
pub enum Target {
    /// Default sink's monitor: everything you hear. Holds the default
    /// sink's name (empty if unknown) so a switch of output device is
    /// noticed and followed.
    DefaultMonitor(String),
    /// A source (mic or `<sink>.monitor`) by its pulse name.
    Device(String),
    /// One application's playback stream (sink input index).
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

/// `source` empty = default monitor. Otherwise a case-insensitive
/// substring of an application's playback stream (application name,
/// binary, node or media name; the newest uncorked match wins), else of a
/// source's or sink's name/description (sinks are recorded via their
/// monitor).
pub fn resolve(source: &str) -> Result<Target> {
    if source.is_empty() {
        let sink = Command::new("pactl")
            .arg("get-default-sink")
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        return Ok(Target::DefaultMonitor(sink));
    }
    let needle = source.to_lowercase();
    let hit = |v: Option<&Value>| {
        v.and_then(Value::as_str).is_some_and(|s| s.to_lowercase().contains(&needle))
    };

    let mut best: Option<(bool, u32)> = None;
    for s in pactl_list("sink-inputs")? {
        let p = s.get("properties");
        let field = |k: &str| p.and_then(|p| p.get(k));
        // Never our own dub playback (a source of "translate" would match it).
        if field("application.name").and_then(Value::as_str) == Some(DUB_APP_NAME) {
            continue;
        }
        let matched = ["application.name", "application.process.binary", "node.name", "media.name"]
            .iter()
            .any(|k| hit(field(k)));
        let Some(index) = s.get("index").and_then(Value::as_u64) else { continue };
        if matched {
            let live = !s.get("corked").and_then(Value::as_bool).unwrap_or(false);
            let cand = (live, index as u32);
            if best.is_none_or(|b| cand > b) {
                best = Some(cand);
            }
        }
    }
    if let Some((_, index)) = best {
        return Ok(Target::SinkInput(index));
    }

    for (kind, suffix) in [("sources", ""), ("sinks", ".monitor")] {
        for s in pactl_list(kind)? {
            if hit(s.get("name")) || hit(s.get("description")) {
                if let Some(name) = s.get("name").and_then(Value::as_str) {
                    return Ok(Target::Device(format!("{name}{suffix}")));
                }
            }
        }
    }
    bail!("no playing app or audio device matches [audio] source")
}

fn pactl_list(kind: &str) -> Result<Vec<Value>> {
    let out = Command::new("pactl")
        .args(["-f", "json", "list", kind])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .context("run pactl")?;
    if !out.status.success() {
        bail!("pactl list {kind} failed ({})", out.status);
    }
    match serde_json::from_slice(&out.stdout).context("pactl json")? {
        Value::Array(v) => Ok(v),
        _ => bail!("pactl list {kind}: unexpected json"),
    }
}

/// Starts recording; read little-endian f32 samples from its stdout.
pub fn spawn(target: &Target) -> Result<Child> {
    let mut cmd = Command::new("parec");
    cmd.args([
        "--raw",
        "--format=float32le",
        "--channels=1",
        "--latency-msec=60",
        "--client-name=translate",
        "--stream-name=subtitles",
    ])
    .arg(format!("--rate={SAMPLE_RATE}"));
    match target {
        Target::DefaultMonitor(sink) if !sink.is_empty() => {
            cmd.arg(format!("--device={sink}.monitor"))
        }
        Target::DefaultMonitor(_) => cmd.arg("--device=@DEFAULT_MONITOR@"),
        Target::Device(name) => cmd.arg(format!("--device={name}")),
        Target::SinkInput(i) => cmd.arg(format!("--monitor-stream={i}")),
    };
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    // SAFETY: prctl is async-signal-safe. Dies with the spawning thread
    // (the capture thread), so a crashed daemon never leaves it running.
    unsafe {
        cmd.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            Ok(())
        });
    }
    cmd.spawn().context("start parec (needs pipewire-pulse + libpulse's parec)")
}
