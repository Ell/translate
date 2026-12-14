//! PCM playback through PipeWire: one `pw-cat` child per spoken line, fed
//! raw s16le 24 kHz mono on stdin by a writer thread. Its node carries
//! application.name "translate-dub" (so audio capture can tell it apart).
//! Killing the child cuts the sound at once (non-blocking, so callable
//! from the UI thread); closing stdin lets it drain and exit on its own.
//! The child gets SIGKILL if its parent thread (the dub worker, which
//! lives as long as the daemon) dies, so it can't outlive a crash.

use std::io::Write;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{Context, Result};

pub const SAMPLE_RATE: u32 = 24_000;
pub const APP_NAME: &str = "translate-dub";

pub struct Player {
    child: Child,
    tx: Option<mpsc::Sender<Vec<u8>>>,
    writer: Option<JoinHandle<()>>,
    gain: f32,
    /// Odd trailing byte of the last chunk (samples may straddle chunks).
    carry: Option<u8>,
}

impl Player {
    /// Starts the player; `target` = sink node name (None = default sink).
    pub fn spawn(gain: f32, target: Option<&str>) -> Result<Self> {
        let rate = SAMPLE_RATE.to_string();
        let props = format!(
            "{{ application.name = \"{APP_NAME}\" node.name = \"{APP_NAME}\" \
             node.description = \"translate dub\" media.name = \"dub\" }}"
        );
        let mut cmd = Command::new("pw-cat");
        cmd.args(["--playback", "--raw", "--format", "s16", "--rate", &rate, "--channels", "1"])
            .args(["--media-role", "Game", "-P", &props]);
        if let Some(t) = target {
            cmd.args(["--target", t]);
        }
        let parent = std::process::id();
        // SAFETY: only async-signal-safe calls between fork and exec.
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong) != 0
                    || libc::getppid() as u32 != parent
                {
                    return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
                }
                Ok(())
            });
        }
        let mut child = cmd
            .arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("can't start pw-cat (PipeWire tools)")?;
        let mut stdin = child.stdin.take().context("pw-cat stdin")?;
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        // Blocking pipe writes stay off the async worker. Ends (closing
        // stdin) when the sender is dropped or pw-cat goes away.
        let writer = std::thread::Builder::new()
            .name("translate-dub-play".into())
            .spawn(move || {
                for chunk in rx {
                    if stdin.write_all(&chunk).is_err() {
                        break;
                    }
                }
            })
            .context("dub player thread")?;
        Ok(Self { child, tx: Some(tx), writer: Some(writer), gain: gain.max(0.0), carry: None })
    }

    /// Queues PCM bytes (s16le, any split), applying the volume.
    pub fn write(&mut self, bytes: &[u8]) {
        let Some(tx) = &self.tx else { return };
        let mut out = Vec::with_capacity(bytes.len() + 1);
        let mut rest = bytes;
        if let Some(lo) = self.carry.take() {
            match rest.split_first() {
                Some((&hi, tail)) => {
                    push_sample(&mut out, i16::from_le_bytes([lo, hi]), self.gain);
                    rest = tail;
                }
                None => {
                    self.carry = Some(lo);
                    return;
                }
            }
        }
        let mut pairs = rest.chunks_exact(2);
        for p in &mut pairs {
            push_sample(&mut out, i16::from_le_bytes([p[0], p[1]]), self.gain);
        }
        self.carry = pairs.remainder().first().copied();
        if !out.is_empty() {
            let _ = tx.send(out);
        }
    }

    /// No more audio: pw-cat plays what it has, then exits.
    pub fn finish(&mut self) {
        self.tx = None;
    }

    /// True once pw-cat has exited (played everything, or failed).
    pub fn done(&mut self) -> bool {
        !matches!(self.child.try_wait(), Ok(None))
    }

    /// Silences it now. Never blocks: the child is reaped on drop.
    pub fn kill(&mut self) {
        self.tx = None;
        let _ = self.child.kill();
    }
}

impl Drop for Player {
    /// Reaps the child and the writer (brief; the dub worker drops these).
    fn drop(&mut self) {
        self.kill();
        let _ = self.child.wait();
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

fn push_sample(out: &mut Vec<u8>, s: i16, gain: f32) {
    let v = if gain == 1.0 {
        s
    } else {
        (s as f32 * gain).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16
    };
    out.extend_from_slice(&v.to_le_bytes());
}
