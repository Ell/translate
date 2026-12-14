// Sway: windows, focus and monitors over its IPC socket ($SWAYSOCK, the
// i3 protocol), pixels through the Wayland capture protocols, the rest
// as on any wlroots compositor (wayland.rs).

use super::{EVENT_TICK, Event, FOCUS_SETTLE, FrameStream, MONITOR_SETTLE, Output, Platform, Window, wayland};
use crate::{capture, capture_toplevel};
use anyhow::{Result, anyhow, bail};
use serde_json::Value;
use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

const MAGIC: &[u8; 6] = b"i3-ipc";
/// Header: magic, payload length, message type (both u32, host order).
const HEADER: usize = MAGIC.len() + 8;
const SUBSCRIBE: u32 = 2;
const GET_OUTPUTS: u32 = 3;
const GET_TREE: u32 = 4;
/// Event replies have the top bit set; the rest numbers the event.
const EVENT_BIT: u32 = 1 << 31;
const EVENT_OUTPUT: u32 = 1;
const EVENT_WINDOW: u32 = 3;
/// A reply larger than this isn't a tree, it's a broken stream.
const MAX_PAYLOAD: usize = 64 << 20;
/// How long a query may take, and the pause before reconnecting a watcher.
const QUERY_TIMEOUT: Duration = Duration::from_secs(2);
const RECONNECT: Duration = Duration::from_secs(5);

pub struct Sway {
    /// Title each window had when first seen, by container id: Sway has
    /// no "initial title", and the cast key shouldn't follow title changes.
    titles: Mutex<HashMap<i64, String>>,
}

impl Sway {
    pub fn new() -> Self {
        Self { titles: Mutex::new(HashMap::new()) }
    }

    /// Fill in `initial_title` and forget windows that are gone.
    fn windows(&self) -> Result<Vec<View>> {
        let tree = query(GET_TREE)?;
        let mut views = Vec::new();
        collect_views(&tree, false, &mut views);
        let mut titles = self.titles.lock().unwrap_or_else(PoisonError::into_inner);
        titles.retain(|id, _| views.iter().any(|v| v.id == *id));
        for view in &mut views {
            let first = titles.entry(view.id).or_insert_with(|| std::mem::take(&mut view.title));
            view.window.initial_title = first.clone();
        }
        Ok(views)
    }
}

/// One application window from the tree.
struct View {
    id: i64,
    window: Window,
    title: String,
    visible: bool,
    focused: bool,
    /// 2 fullscreen, 1 floating, 0 tiled: what covers what.
    layer: u8,
}

/// Walk `node` and its children for application windows. `floating` =
/// inside a workspace's floating list.
fn collect_views(node: &Value, floating: bool, out: &mut Vec<View>) {
    let rect = |key: &str| -> Option<(i32, i32, i32, i32)> {
        let r = node.get(key)?;
        let n = |k: &str| r.get(k).and_then(Value::as_i64).map(|v| v as i32);
        Some((n("x")?, n("y")?, n("width")?, n("height")?))
    };
    // A view is a container that belongs to a client: it has a pid.
    if node.get("pid").and_then(Value::as_i64).is_some() {
        if let (Some(id), Some(outer)) = (node.get("id").and_then(Value::as_i64), rect("rect")) {
            // `rect` includes the borders; `window_rect` is the client's
            // surface inside it, relative to `rect`.
            let inner = rect("window_rect").filter(|r| r.2 > 0 && r.3 > 0);
            let (x, y, w, h) = match inner {
                Some((ix, iy, iw, ih)) => (outer.0 + ix, outer.1 + iy, iw, ih),
                None => outer,
            };
            let text = |v: Option<&Value>| v.and_then(Value::as_str).unwrap_or_default().to_string();
            // Wayland clients have an app_id, XWayland ones a class.
            let app_id = text(node.get("app_id"));
            let class = if app_id.is_empty() {
                text(node.get("window_properties").and_then(|p| p.get("class")))
            } else {
                app_id
            };
            let fullscreen = node.get("fullscreen_mode").and_then(Value::as_i64).unwrap_or(0) != 0;
            let is_floating = floating || node.get("type").and_then(Value::as_str) == Some("floating_con");
            out.push(View {
                id,
                window: Window {
                    identifier: text(node.get("foreign_toplevel_identifier")),
                    x,
                    y,
                    w,
                    h,
                    class,
                    initial_title: String::new(),
                },
                title: text(node.get("name")),
                // Absent on a Sway too old to say: assume shown.
                visible: node.get("visible").and_then(Value::as_bool).unwrap_or(true),
                focused: node.get("focused").and_then(Value::as_bool).unwrap_or(false),
                layer: if fullscreen { 2 } else { is_floating as u8 },
            });
        }
    }
    for (key, floats) in [("nodes", floating), ("floating_nodes", true)] {
        for child in node.get(key).and_then(Value::as_array).into_iter().flatten() {
            collect_views(child, floats, out);
        }
    }
}

/// The view the user sees in a region: of the shown views overlapping it,
/// the highest layer wins among those with at least half the best
/// overlap, then the larger overlap, then focus.
fn pick_view(views: Vec<View>, x: i32, y: i32, w: u32, h: u32) -> Option<View> {
    let area = |v: &View| -> i64 {
        v.window.local_rect(x, y, w, h).map_or(0, |(_, _, ow, oh)| ow as i64 * oh as i64)
    };
    let shown: Vec<(i64, View)> =
        views.into_iter().filter(|v| v.visible).map(|v| (area(&v), v)).filter(|(a, _)| *a > 0).collect();
    let best = shown.iter().map(|(a, _)| *a).max()?;
    shown
        .into_iter()
        .filter(|(a, _)| *a * 2 >= best)
        .max_by_key(|(a, v)| (v.layer, *a, v.focused))
        .map(|(_, v)| v)
}

fn socket() -> Result<UnixStream> {
    let path = std::env::var_os("SWAYSOCK").filter(|p| !p.is_empty()).ok_or_else(|| anyhow!("SWAYSOCK is not set"))?;
    UnixStream::connect(path).map_err(|e| anyhow!("connecting to the Sway socket: {e}"))
}

fn send(stream: &mut UnixStream, kind: u32, payload: &[u8]) -> std::io::Result<()> {
    let mut message = Vec::with_capacity(HEADER + payload.len());
    message.extend_from_slice(MAGIC);
    message.extend_from_slice(&(payload.len() as u32).to_ne_bytes());
    message.extend_from_slice(&kind.to_ne_bytes());
    message.extend_from_slice(payload);
    stream.write_all(&message)
}

/// Split one complete message off the front of `buffer`: its type and
/// payload. None while more bytes are needed; an error for a stream that
/// isn't the protocol.
fn take_message(buffer: &mut Vec<u8>) -> Result<Option<(u32, Vec<u8>)>> {
    if buffer.len() < HEADER {
        return Ok(None);
    }
    if &buffer[..MAGIC.len()] != MAGIC {
        bail!("not an i3-ipc reply");
    }
    let word = |at: usize| u32::from_ne_bytes([buffer[at], buffer[at + 1], buffer[at + 2], buffer[at + 3]]);
    let (len, kind) = (word(MAGIC.len()) as usize, word(MAGIC.len() + 4));
    if len > MAX_PAYLOAD {
        bail!("oversized i3-ipc reply");
    }
    if buffer.len() < HEADER + len {
        return Ok(None);
    }
    let payload = buffer[HEADER..HEADER + len].to_vec();
    buffer.drain(..HEADER + len);
    Ok(Some((kind, payload)))
}

/// One request, one JSON reply. Errors never quote the reply (it holds
/// window titles).
fn query(kind: u32) -> Result<Value> {
    let mut stream = socket()?;
    let _ = stream.set_read_timeout(Some(QUERY_TIMEOUT));
    let _ = stream.set_write_timeout(Some(QUERY_TIMEOUT));
    send(&mut stream, kind, b"").map_err(|e| anyhow!("writing to the Sway socket: {}", e.kind()))?;
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 16384];
    loop {
        if let Some((got, payload)) = take_message(&mut buffer)? {
            if got != kind {
                continue; // not ours (nothing is subscribed here, but be safe)
            }
            return serde_json::from_slice(&payload).map_err(|_| anyhow!("Sway reply is not JSON"));
        }
        match stream.read(&mut chunk) {
            Ok(0) => bail!("Sway closed the socket"),
            Ok(n) => buffer.extend_from_slice(&chunk[..n]),
            Err(e) => bail!("reading the Sway socket: {}", e.kind()),
        }
    }
}

impl Platform for Sway {
    fn name(&self) -> &'static str {
        "sway"
    }

    fn window_for_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<Window> {
        pick_view(self.windows()?, x, y, w, h)
            .map(|v| v.window)
            .ok_or_else(|| anyhow!("no visible window overlaps the region"))
    }

    fn focused_window(&self) -> Result<Window> {
        self.windows()?.into_iter().find(|v| v.focused).map(|v| v.window).ok_or_else(|| anyhow!("no focused window"))
    }

    fn outputs(&self) -> Result<Vec<Output>> {
        let reply = query(GET_OUTPUTS)?;
        let mut outputs = Vec::new();
        for o in reply.as_array().into_iter().flatten() {
            if o.get("active").and_then(Value::as_bool) == Some(false) {
                continue;
            }
            let rect = o.get("rect");
            let n = |k: &str| rect.and_then(|r| r.get(k)).and_then(Value::as_i64).map(|v| v as i32);
            let (Some(name), Some(x), Some(y), Some(w), Some(h)) =
                (o.get("name").and_then(Value::as_str), n("x"), n("y"), n("width"), n("height"))
            else {
                continue;
            };
            if w > 0 && h > 0 {
                let focused = o.get("focused").and_then(Value::as_bool).unwrap_or(false);
                outputs.push(Output { name: name.to_string(), x, y, w, h, focused });
            }
        }
        if outputs.is_empty() {
            bail!("Sway reported no active outputs");
        }
        Ok(outputs)
    }

    /// Sway's IPC doesn't list layer surfaces; empty means "can't tell".
    fn overlay_outputs(&self, _: &str) -> Result<Vec<String>> {
        Ok(Vec::new())
    }

    fn watch(&self, sink: &mut dyn FnMut(Event) -> bool) {
        let mut reconnecting = false;
        loop {
            let subscribed = socket().and_then(|mut stream| {
                send(&mut stream, SUBSCRIBE, br#"["window","output"]"#)
                    .map_err(|e| anyhow!("subscribing to Sway events: {}", e.kind()))?;
                Ok(stream)
            });
            let Ok(mut stream) = subscribed else {
                if !reconnecting {
                    eprintln!(
                        "translate: sway event socket unavailable; re-checking monitors every {}s",
                        RECONNECT.as_secs()
                    );
                    reconnecting = true;
                }
                std::thread::sleep(RECONNECT);
                if !sink(Event::OutputsChanged) {
                    return;
                }
                continue;
            };
            if reconnecting {
                // Something may have changed while we weren't listening.
                reconnecting = false;
                if !sink(Event::OutputsChanged) {
                    return;
                }
            }
            let _ = stream.set_read_timeout(Some(EVENT_TICK));
            let mut buffer = Vec::new();
            let mut chunk = [0u8; 16384];
            // Deadlines: act once the burst of events has settled.
            let mut monitors_due: Option<Instant> = None;
            let mut focus_due: Option<Instant> = None;
            let mut refused = false;
            'connection: loop {
                match stream.read(&mut chunk) {
                    Ok(0) => break, // Sway restarted
                    Ok(n) => buffer.extend_from_slice(&chunk[..n]),
                    Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                    Err(_) => break,
                }
                loop {
                    match take_message(&mut buffer) {
                        Ok(Some((kind, payload))) if kind == EVENT_BIT | EVENT_OUTPUT => {
                            let _ = payload;
                            monitors_due = Some(Instant::now() + MONITOR_SETTLE);
                        }
                        Ok(Some((kind, payload))) if kind == EVENT_BIT | EVENT_WINDOW => {
                            if is_focus_change(&payload) {
                                focus_due = Some(Instant::now() + FOCUS_SETTLE);
                            }
                        }
                        Ok(Some((SUBSCRIBE, payload))) => {
                            let ok = serde_json::from_slice::<serde_json::Value>(&payload)
                                .is_ok_and(|reply| reply["success"] == true);
                            if !ok {
                                refused = true;
                                break 'connection;
                            }
                        }
                        Ok(Some(_)) => {}
                        Ok(None) => break,
                        Err(_) => break 'connection,
                    }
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
            // The connection is gone (Sway restarted, or dropped a slow
            // client); what happened meanwhile went unseen.
            std::thread::sleep(if refused { RECONNECT } else { MONITOR_SETTLE });
            if !sink(Event::OutputsChanged) {
                return;
            }
        }
    }

    fn open_stream(&self, win: &Window, local_rect: (u32, u32, u32, u32)) -> Result<Box<dyn FrameStream>> {
        // Sway before 1.11 has no identifiers; "" would match any window.
        if win.identifier.is_empty() {
            bail!("this Sway does not identify its windows for capture (needs 1.12)");
        }
        Ok(Box::new(capture_toplevel::CaptureStream::open_with_window(win, local_rect)?))
    }

    fn capture_region(&self, x: i32, y: i32, w: u32, h: u32) -> Result<image::RgbaImage> {
        capture::capture_region(x, y, w, h)
    }

    fn select_region(&self) -> Result<Option<String>> {
        wayland::select_region()
    }

    fn copy_sensitive(&self, text: &str) -> Result<()> {
        wayland::copy_sensitive(text)
    }
}

/// A window event that moved keyboard focus to a window. Only the
/// `change` field is looked at; the container in the payload is not kept.
fn is_focus_change(payload: &[u8]) -> bool {
    #[derive(serde::Deserialize)]
    struct WindowEvent {
        change: String,
    }
    serde_json::from_slice::<WindowEvent>(payload).is_ok_and(|e| e.change == "focus")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(kind: u32, payload: &[u8]) -> Vec<u8> {
        let mut m = MAGIC.to_vec();
        m.extend_from_slice(&(payload.len() as u32).to_ne_bytes());
        m.extend_from_slice(&kind.to_ne_bytes());
        m.extend_from_slice(payload);
        m
    }

    #[test]
    fn messages_are_split_off_a_byte_stream() {
        let mut stream = message(GET_TREE, b"{}");
        stream.extend(message(EVENT_BIT | EVENT_WINDOW, br#"{"change":"focus"}"#));
        let cut = stream.len() - 5;
        let mut buffer = stream[..cut].to_vec();
        assert_eq!(take_message(&mut buffer).unwrap(), Some((GET_TREE, b"{}".to_vec())));
        assert_eq!(take_message(&mut buffer).unwrap(), None); // second one is incomplete
        buffer.extend_from_slice(&stream[cut..]);
        let (kind, payload) = take_message(&mut buffer).unwrap().unwrap();
        assert_eq!(kind, EVENT_BIT | EVENT_WINDOW);
        assert!(is_focus_change(&payload));
        assert!(buffer.is_empty());
        assert!(!is_focus_change(br#"{"change":"title"}"#));
        assert!(take_message(&mut b"not-i3-ipc-at-all".to_vec()).is_err());
    }

    /// A cut-down `get_tree`: two tiled windows side by side with a
    /// floating one over the left, a hidden scratchpad window, and an
    /// XWayland client.
    fn tree() -> Value {
        serde_json::json!({
            "id": 1, "type": "root", "rect": {"x": 0, "y": 0, "width": 1920, "height": 1080},
            "nodes": [
                {"id": 2, "type": "output", "name": "__i3", "nodes": [
                    {"id": 3, "type": "workspace", "name": "__i3_scratch", "nodes": [], "floating_nodes": [
                        {"id": 30, "type": "floating_con", "pid": 5, "app_id": "hidden", "name": "h", "visible": false,
                         "focused": false, "fullscreen_mode": 0,
                         "rect": {"x": 100, "y": 100, "width": 800, "height": 600},
                         "window_rect": {"x": 2, "y": 2, "width": 796, "height": 596}}]}]},
                {"id": 4, "type": "output", "name": "DP-1", "nodes": [
                    {"id": 5, "type": "workspace", "name": "1",
                     "nodes": [
                        {"id": 10, "type": "con", "pid": 1, "app_id": "game", "name": "left", "visible": true,
                         "focused": false, "fullscreen_mode": 0, "foreign_toplevel_identifier": "abc",
                         "rect": {"x": 0, "y": 20, "width": 960, "height": 1060},
                         "window_rect": {"x": 2, "y": 2, "width": 956, "height": 1056}},
                        {"id": 11, "type": "con", "pid": 2, "app_id": null, "name": "right", "visible": true,
                         "focused": true, "fullscreen_mode": 0,
                         "window_properties": {"class": "XGame", "instance": "xgame", "title": "right"},
                         "rect": {"x": 960, "y": 20, "width": 960, "height": 1060},
                         "window_rect": {"x": 0, "y": 0, "width": 960, "height": 1060}}],
                     "floating_nodes": [
                        {"id": 12, "type": "floating_con", "pid": 3, "app_id": "float", "name": "f", "visible": true,
                         "focused": false, "fullscreen_mode": 0,
                         "rect": {"x": 100, "y": 100, "width": 400, "height": 300},
                         "window_rect": {"x": 2, "y": 2, "width": 396, "height": 296}}]}]}
            ]
        })
    }

    fn views() -> Vec<View> {
        let mut views = Vec::new();
        collect_views(&tree(), false, &mut views);
        views
    }

    #[test]
    fn views_come_from_the_tree_with_their_surface_geometry() {
        let views = views();
        assert_eq!(views.iter().map(|v| v.id).collect::<Vec<_>>(), [30, 10, 11, 12]);
        let left = &views[1];
        assert_eq!((left.window.x, left.window.y, left.window.w, left.window.h), (2, 22, 956, 1056));
        assert_eq!((left.window.class.as_str(), left.window.identifier.as_str()), ("game", "abc"));
        let right = &views[2];
        assert_eq!((right.window.class.as_str(), right.focused, right.layer), ("XGame", true, 0));
        assert_eq!((views[0].visible, views[0].layer, views[3].layer), (false, 1, 1));
    }

    #[test]
    fn the_region_picks_the_view_on_top() {
        let pick = |x, y, w, h| pick_view(views(), x, y, w, h).map(|v| v.id);
        assert_eq!(pick(1000, 500, 400, 200), Some(11)); // tiled, right
        assert_eq!(pick(150, 150, 200, 100), Some(12)); // the floating one covers the left
        assert_eq!(pick(600, 500, 300, 200), Some(10)); // left, clear of the floating one
        assert_eq!(pick(450, 350, 400, 300), Some(10)); // a sliver of floating loses to most of left
        assert_eq!(pick(900, 500, 200, 100), Some(11)); // straddling: larger overlap
        assert_eq!(pick(3000, 0, 100, 100), None);
    }
}
