// Hyprland: `hyprctl -j` for queries, the event socket (.socket2.sock)
// for changes, the Wayland capture protocols for pixels.

use super::{EVENT_TICK, Event, FOCUS_SETTLE, FrameStream, MONITOR_SETTLE, Output, Platform, Window};
use crate::{capture, capture_toplevel, ipc};
use anyhow::{Result, anyhow, bail};
use std::time::{Duration, Instant};

/// Fallback re-check interval when Hyprland's event socket is unavailable.
const MONITOR_POLL: Duration = Duration::from_secs(5);

pub struct Hyprland;

impl Platform for Hyprland {
    fn name(&self) -> &'static str {
        "hyprland"
    }

    /// Hidden/unmapped windows and windows on workspaces not currently
    /// shown are skipped; the topmost (fullscreen > floating > tiled)
    /// substantially overlapping window wins, then overlap, then recent
    /// focus.
    fn window_for_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<Window> {
        let clients = hyprctl_json("clients")?;
        let clients = clients.as_array().ok_or_else(|| anyhow!("hyprctl clients json not array"))?;
        let monitors = hyprctl_json("monitors")?;

        // Shown workspaces: each monitor's active one plus its open special
        // workspace (id 0 = none).
        let mut visible: Vec<i64> = Vec::new();
        for m in monitors.as_array().into_iter().flatten() {
            for key in ["activeWorkspace", "specialWorkspace"] {
                let id = m.get(key).and_then(|ws| ws.get("id")).and_then(|v| v.as_i64());
                if let Some(id) = id.filter(|&id| id != 0) {
                    visible.push(id);
                }
            }
        }

        let flag = |c: &serde_json::Value, k: &str, default: bool| {
            c.get(k).and_then(|v| v.as_bool()).unwrap_or(default)
        };
        // Candidates: (window, overlap, stacking layer, focusHistoryID).
        let mut cands: Vec<(Window, i64, u8, i64)> = Vec::new();
        for c in clients {
            if flag(c, "hidden", false) || !flag(c, "mapped", true) {
                continue;
            }
            let ws = c.get("workspace").and_then(|ws| ws.get("id")).and_then(|v| v.as_i64());
            if !flag(c, "pinned", false) && !ws.is_some_and(|id| visible.contains(&id)) {
                continue;
            }
            let Some(win) = window_from_json(c) else { continue };
            let iw = ((x + w as i32).min(win.x + win.w) - x.max(win.x)).max(0) as i64;
            let ih = ((y + h as i32).min(win.y + win.h) - y.max(win.y)).max(0) as i64;
            let area = iw * ih;
            if area <= 0 {
                continue;
            }
            // Hyprland draws fullscreen over floating over tiled, so the window
            // the user sees in the region is the highest layer covering it.
            let fullscreen = c
                .get("fullscreen")
                .is_some_and(|v| v.as_bool().unwrap_or(false) || v.as_i64().unwrap_or(0) > 0);
            let layer = if fullscreen { 2 } else if flag(c, "floating", false) { 1 } else { 0 };
            let focus = c.get("focusHistoryID").and_then(|v| v.as_i64()).unwrap_or(i64::MAX);
            cands.push((win, area, layer, focus));
        }
        // Among windows covering at least half as much of the region as the
        // best one: top layer first, then overlap, then most recently focused.
        let max_area = cands.iter().map(|c| c.1).max().unwrap_or(0);
        cands
            .into_iter()
            .filter(|c| c.1 * 2 >= max_area)
            .min_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)).then(a.3.cmp(&b.3)))
            .map(|c| c.0)
            .ok_or_else(|| anyhow!("no visible window overlaps region {x},{y} {w}x{h}"))
    }

    /// `hyprctl activewindow -j`; `{}` when nothing has focus.
    fn focused_window(&self) -> Result<Window> {
        let c = hyprctl_json("activewindow")?;
        window_from_json(&c).ok_or_else(|| anyhow!("no focused window"))
    }

    fn outputs(&self) -> Result<Vec<Output>> {
        let v = hyprctl_json("monitors")?;
        let arr = v.as_array().ok_or_else(|| anyhow!("hyprctl monitors: not an array"))?;
        let mut outputs = Vec::new();
        for m in arr {
            let int = |k: &str| m.get(k).and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let name = m.get("name").and_then(|v| v.as_str()).unwrap_or_default();
            if name.is_empty() || m.get("disabled").and_then(|v| v.as_bool()) == Some(true) {
                continue;
            }
            // width/height are the mode in pixels; layout coords are logical.
            let scale = m.get("scale").and_then(|v| v.as_f64()).filter(|s| *s > 0.0).unwrap_or(1.0);
            let mut w = (int("width") as f64 / scale).round() as i32;
            let mut h = (int("height") as f64 / scale).round() as i32;
            if int("transform") % 2 == 1 {
                std::mem::swap(&mut w, &mut h); // rotated 90/270
            }
            if w <= 0 || h <= 0 {
                continue;
            }
            outputs.push(Output {
                name: name.to_string(),
                x: int("x"),
                y: int("y"),
                w,
                h,
                focused: m.get("focused").and_then(|v| v.as_bool()).unwrap_or(false),
            });
        }
        Ok(outputs)
    }

    /// Layer surfaces are matched by namespace + our pid.
    fn overlay_outputs(&self, namespace: &str) -> Result<Vec<String>> {
        let v = hyprctl_json("layers")?;
        let monitors = v.as_object().ok_or_else(|| anyhow!("hyprctl layers: not an object"))?;
        let pid = std::process::id() as u64;
        let ours = |l: &serde_json::Value| {
            l.get("namespace").and_then(|n| n.as_str()) == Some(namespace)
                && l.get("pid").and_then(|p| p.as_u64()) == Some(pid)
        };
        Ok(monitors
            .iter()
            .filter(|(_, m)| {
                m.get("levels").and_then(|l| l.as_object()).is_some_and(|levels| {
                    levels.values().filter_map(|l| l.as_array()).flatten().any(ours)
                })
            })
            .map(|(name, _)| name.clone())
            .collect())
    }

    /// Reads the event socket; every other event line (some carry window
    /// titles) is skipped by prefix, and nothing from an event line is ever
    /// logged. Reconnects after errors; while the socket is unavailable it
    /// ticks `OutputsChanged` every MONITOR_POLL instead.
    fn watch(&self, sink: &mut dyn FnMut(Event) -> bool) {
        use std::io::{BufRead, ErrorKind};
        if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_none() {
            return; // not Hyprland: nothing to watch or poll
        }
        let mut polling = false;
        loop {
            let Some(stream) = event_socket().and_then(|p| std::os::unix::net::UnixStream::connect(p).ok())
            else {
                if !polling {
                    eprintln!(
                        "translate: hyprland event socket unavailable; re-checking monitors every {}s",
                        MONITOR_POLL.as_secs()
                    );
                    polling = true;
                }
                std::thread::sleep(MONITOR_POLL);
                if !sink(Event::OutputsChanged) {
                    return;
                }
                continue;
            };
            if polling {
                // Something may have changed while we weren't listening.
                polling = false;
                if !sink(Event::OutputsChanged) {
                    return;
                }
            }
            let _ = stream.set_read_timeout(Some(EVENT_TICK));
            let mut reader = std::io::BufReader::new(stream);
            let mut line = Vec::new(); // bytes: titles needn't be UTF-8
            // Deadlines: act once the burst of events has settled.
            let mut monitors_due: Option<Instant> = None;
            let mut focus_due: Option<Instant> = None;
            loop {
                match reader.read_until(b'\n', &mut line) {
                    Ok(0) => break, // compositor restarted
                    Ok(_) if line.ends_with(b"\n") => {
                        // monitoradded / monitoraddedv2 / monitorremoved(v2)
                        if line.starts_with(b"monitoradded") || line.starts_with(b"monitorremoved") {
                            monitors_due = Some(Instant::now() + MONITOR_SETTLE);
                        } else if line.starts_with(b"activewindowv2>>") {
                            // An empty address = focus went to nothing (a layer
                            // surface such as our overlay, or an empty
                            // workspace): never a reason to pause.
                            let addr = line[b"activewindowv2>>".len()..].trim_ascii();
                            if !addr.is_empty() && addr != b"," {
                                focus_due = Some(Instant::now() + FOCUS_SETTLE);
                            }
                        }
                        line.clear();
                    }
                    Ok(_) => {} // partial line; the rest follows
                    Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                    Err(_) => break,
                }
                let now = Instant::now();
                if monitors_due.is_some_and(|due| now >= due) {
                    monitors_due = None;
                    if !sink(Event::OutputsChanged) {
                        return;
                    }
                }
                if focus_due.is_some_and(|due| now >= due) {
                    focus_due = None;
                    if !sink(Event::FocusChanged) {
                        return;
                    }
                }
            }
            if !sink(Event::OutputsChanged) {
                return;
            }
            std::thread::sleep(MONITOR_POLL);
        }
    }

    /// ext-image-copy-capture on the toplevel `win.identifier` names.
    fn open_stream(&self, win: &Window, local_rect: (u32, u32, u32, u32)) -> Result<Box<dyn FrameStream>> {
        Ok(Box::new(capture_toplevel::CaptureStream::open_with_window(win, local_rect)?))
    }

    /// wlr-screencopy of the output(s) under the region.
    fn capture_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<image::RgbaImage> {
        capture::capture_region(x, y, w, h)
    }

    /// `slurp -d`, whose output format is set-region's.
    fn select_region(&self) -> Result<Option<String>> {
        let out = match std::process::Command::new("slurp").arg("-d").output() {
            Ok(out) => out,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                bail!("slurp not found (pacman -S slurp / apt install slurp)")
            }
            Err(e) => bail!("slurp: {e}"),
        };
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains("selection cancelled") || out.stderr.is_empty() {
                return Ok(None);
            }
            bail!("slurp exited {}: {}", out.status, stderr.trim());
        }
        let region = String::from_utf8_lossy(&out.stdout).trim().to_string();
        Ok((!region.is_empty()).then_some(region))
    }

    /// `wl-copy --sensitive`; the text goes through stdin.
    fn copy_sensitive(&self, text: &str) -> Result<()> {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut child = Command::new("wl-copy")
            .arg("--sensitive")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => anyhow!("wl-copy not found (install wl-clipboard)"),
                _ => anyhow!("wl-copy: {e}"),
            })?;
        let written = child.stdin.take().map(|mut stdin| stdin.write_all(text.as_bytes()));
        // wl-copy reads all of stdin, forks a clipboard server and exits.
        let status = child.wait().map_err(|e| anyhow!("wl-copy: {e}"))?;
        match written {
            Some(Err(e)) => bail!("writing to wl-copy: {e}"),
            _ if !status.success() => bail!("wl-copy exited {status}"),
            _ => Ok(()),
        }
    }
}

fn hyprctl_json(what: &str) -> Result<serde_json::Value> {
    let out = std::process::Command::new("hyprctl").args([what, "-j"]).output()?;
    if !out.status.success() {
        bail!("hyprctl {what} exit {}", out.status);
    }
    Ok(serde_json::from_slice(&out.stdout)?)
}

/// Parse one `hyprctl clients -j` entry. Hyprland 0.56 reports the
/// foreign-toplevel identifier as `stableId`; older versions used the
/// bare-hex `address`.
fn window_from_json(c: &serde_json::Value) -> Option<Window> {
    let at = c.get("at")?.as_array()?;
    let size = c.get("size")?.as_array()?;
    if at.len() != 2 || size.len() != 2 {
        return None;
    }
    let identifier = c
        .get("stableId")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| c.get("address").and_then(|v| v.as_str()).map(strip_0x))
        .filter(|s| !s.is_empty())?
        .to_string();
    let (w, h) = (size[0].as_i64()? as i32, size[1].as_i64()? as i32);
    if w <= 0 || h <= 0 {
        return None;
    }
    let string = |k: &str| c.get(k).and_then(|v| v.as_str()).unwrap_or_default().to_string();
    Some(Window {
        identifier,
        x: at[0].as_i64()? as i32,
        y: at[1].as_i64()? as i32,
        w,
        h,
        class: string("class"),
        initial_title: string("initialTitle"),
    })
}

fn strip_0x(s: &str) -> &str {
    s.strip_prefix("0x").unwrap_or(s)
}

fn event_socket() -> Option<std::path::PathBuf> {
    let sig = std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE")?;
    [ipc::runtime_dir().join("hypr"), std::path::PathBuf::from("/tmp/hypr")]
        .into_iter()
        .map(|dir| dir.join(&sig).join(".socket2.sock"))
        .find(|p| p.exists())
}
