// Automatic text-box detection (`translate auto`): watch the whole game
// window for a few seconds, OCR it a couple of times per second and pick
// the block of Japanese text that keeps getting new text in place (the
// dialogue box) over static text (HUD, menus, watermarks) and text that
// scrolls in (chat panels, logs). Layout priors (big glyphs, wide,
// multi-line, lower part of the window) break ties and pick among static
// text when nothing changed. OCR text stays in memory for one detection
// only; logs and test-auto print counts, timings and rects.

use crate::capture_toplevel::{self, CaptureStream, FrameEvent, HyprWindow};
use crate::ocr::{self, Ocr, OcrBox};
use anyhow::{Result, anyhow, bail};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The game's text is English (`ocr.language = "en"`): look for English
/// lines instead of Japanese ones. Set by the daemon on start and reload.
static SOURCE_EN: AtomicBool = AtomicBool::new(false);

pub fn set_source_language(language: &str) {
    SOURCE_EN.store(language == "en", Ordering::Release);
}

/// Spacing between OCR samples; frames in between aren't even decoded.
const SAMPLE_INTERVAL: Duration = Duration::from_millis(400);
/// Longest sleep while pacing, so `should_continue` is checked often.
const SLEEP_SLICE: Duration = Duration::from_millis(50);
/// The default `ocr.confidence_threshold`.
const MIN_CONFIDENCE: f32 = 0.5;
/// JP lines kept per sample; a screen full of text adds nothing beyond.
const MAX_LINES_PER_SAMPLE: usize = 64;
/// Early stop: the best area showed new text in this many samples and
/// outscores the runner-up by EARLY_STOP_MARGIN.
const EARLY_STOP_SAMPLES: usize = 4;
const EARLY_STOP_MARGIN: f32 = 2.0;
/// Weight of new text (per sample) against text that is merely present.
const CHANGE_WEIGHT: f32 = 3.0;
/// New characters per sample that count toward an area's change score
/// (a whole menu appearing at once is one event, not forty).
const NEW_CHARS_CAP: usize = 80;
/// Lines join a block when on one row at most ROW_GAP line heights apart,
/// or stacked at most LINE_GAP line heights apart.
const ROW_GAP: f32 = 2.0;
const LINE_GAP: f32 = 1.3;
/// A text area at least this fraction of the window wide (or under a name
/// plate) is a text box: grown to MIN_BOX_LINES lines and mirrored to the
/// centered width.
const WIDE_BOX: f32 = 0.35;
const MIN_BOX_LINES: f32 = 3.0;
/// A lone row of at most this many characters (and under 7 line heights
/// wide) above the text is its name plate (names like リア・P・リーザス
/// run longer than ocr.rs's merge limit).
const NAME_CHARS: usize = 10;
/// Glyph size (fraction of the window height) from which text reads as
/// dialogue-sized; smaller text is scored down proportionally.
const BIG_GLYPH: f32 = 0.035;
/// Paragraphs of one text area (NVL pages, log-style UIs): same glyph
/// size and left edge, at most PARA_GAP line heights apart.
const PARA_GAP: f32 = 2.5;
/// Padding around the detected text, logical px.
const PAD_LOGICAL: f32 = 10.0;

/// The focused Hyprland window, with the same identifier convention and
/// logical geometry as `capture_toplevel::pick_window_for_region`.
pub fn active_window() -> Result<HyprWindow> {
    capture_toplevel::focused_window()
}

/// Watch `win` for up to `budget` (less once one area clearly wins) and
/// return the global logical rect of its main changing text area (the
/// dialogue box, with an adjacent name plate), padded slightly. When no
/// text changed: the most prominent static Japanese text. None when no
/// Japanese text was seen at all (or nothing was sampled). When
/// `should_continue` goes false, answers from the samples so far.
pub fn detect_dialogue_region(
    win: &HyprWindow,
    ocr: &dyn Ocr,
    budget: Duration,
    should_continue: &dyn Fn() -> bool,
) -> Result<Option<(i32, i32, u32, u32)>> {
    let w = watch(win, ocr, budget, should_continue, &mut |_| {})?;
    let samples = w.tracker.as_ref().map_or(0, |t| t.samples);
    let changed = w.clusters.first().map_or(0, |c| c.changed);
    let rect = match w.rect {
        Some((x, y, rw, rh)) => format!("{x},{y} {rw}x{rh}"),
        None => "none".into(),
    };
    let refined = match &w.refined {
        Some(r) => format!(", crop pass {} ms +{}", r.ocr.as_millis(), r.grew),
        None => String::new(),
    };
    eprintln!(
        "translate: autoregion: {samples} samples in {} ms ({}), OCR {} ms total, \
         {} text areas, best changed in {changed} samples{refined} → {rect}",
        w.elapsed.as_millis(),
        if w.early { "early stop" } else { "budget" },
        w.ocr_total.as_millis(),
        w.clusters.len(),
    );
    Ok(w.rect)
}

/// `translate test-auto [SECONDS] [--at X,Y]`: detect the text box of the
/// focused window (or of the window under global logical point X,Y, so a
/// test needn't steal focus) and print per-sample counts and timings, the
/// candidate areas and the result. No text, titles or ids.
pub fn debug_cli(args: &[String]) -> Result<()> {
    const USAGE: &str = "usage: translate test-auto [SECONDS] [--at X,Y]";
    let mut secs = 8.0;
    let mut at: Option<(i32, i32)> = None;
    let mut rest = args
        .iter()
        .map(String::as_str)
        .skip_while(|a| *a == "test-auto");
    while let Some(a) = rest.next() {
        if a == "--at" {
            at = rest
                .next()
                .and_then(|v| v.split_once(','))
                .and_then(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?)));
            if at.is_none() {
                bail!(USAGE);
            }
        } else {
            secs = a
                .parse()
                .ok()
                .filter(|v: &f64| v.is_finite() && *v > 0.0)
                .ok_or_else(|| anyhow!(USAGE))?;
        }
    }

    let win = match at {
        Some((x, y)) => capture_toplevel::pick_window_for_region(x, y, 1, 1)?,
        None => active_window()?,
    };
    println!(
        "window @ {},{} {}x{} ({})",
        win.x,
        win.y,
        win.w,
        win.h,
        if at.is_some() {
            "under point"
        } else {
            "focused"
        }
    );
    let cfg = crate::config::load();
    set_source_language(&cfg.ocr.language);
    let t = Instant::now();
    let backend = ocr::build(&cfg.ocr)?;
    println!("OCR backend built in {} ms", t.elapsed().as_millis());

    let w = watch(
        &win,
        &*backend,
        Duration::from_secs_f64(secs),
        &|| true,
        &mut |s| {
            println!(
                "sample t={:5.2}s ocr={:5.1}ms boxes={:3} jp={:3} new={:3}",
                s.t.as_secs_f64(),
                s.ocr.as_secs_f64() * 1e3,
                s.boxes,
                s.jp,
                s.novel
            );
        },
    )?;
    let samples = w.tracker.as_ref().map_or(0, |t| t.samples);
    println!(
        "{samples} samples in {:.2}s ({}); stream open {} ms, scale {:.3}; OCR avg {:.1} ms",
        w.elapsed.as_secs_f64(),
        if w.early { "early stop" } else { "budget" },
        w.open.as_millis(),
        w.scale.0,
        w.ocr_total.as_secs_f64() * 1e3 / samples.max(1) as f64
    );
    println!("{} text areas, best first (unpadded):", w.clusters.len());
    for (i, c) in w.clusters.iter().take(10).enumerate() {
        let (x, y, cw, ch) = to_global(&win, c.rect, w.scale);
        println!(
            "  #{i} {x},{y} {cw}x{ch} lines={} present={}/{samples} changed={} \
             line={:.0}px score={:.1}{}",
            c.lines,
            c.present,
            c.changed,
            c.line / w.scale.0,
            c.score,
            if c.vertical { " vertical" } else { "" }
        );
    }
    if let Some((x, y, rw, rh)) = w.unrefined {
        println!("full-window pick: {x},{y} {rw}x{rh}");
    }
    if let Some(r) = &w.refined {
        println!(
            "crop pass: {}x{} px, OCR {:.1} ms, {} JP lines, {} grew the region",
            r.crop.0,
            r.crop.1,
            r.ocr.as_secs_f64() * 1e3,
            r.found,
            r.grew
        );
    }
    match w.rect {
        Some((x, y, rw, rh)) => println!("detected: {x},{y} {rw}x{rh}"),
        None => println!("detected: none (no Japanese text seen)"),
    }
    Ok(())
}

/// One OCR sample, for test-auto.
struct SampleInfo {
    t: Duration,
    ocr: Duration,
    boxes: usize,
    jp: usize,
    novel: usize,
}

/// The crop pass (`Tracker::refine`), for test-auto and the log.
struct Refined {
    /// Crop size, buffer px.
    crop: (u32, u32),
    ocr: Duration,
    /// JP lines in the crop / of which grew the region.
    found: usize,
    grew: usize,
}

/// Outcome of one `watch`.
struct Watch {
    /// None when no frame was sampled.
    tracker: Option<Tracker>,
    /// Buffer px per logical px (x, y).
    scale: (f32, f32),
    clusters: Vec<Cluster>,
    rect: Option<(i32, i32, u32, u32)>,
    /// `rect` before the crop pass, and what that pass did.
    unrefined: Option<(i32, i32, u32, u32)>,
    refined: Option<Refined>,
    open: Duration,
    elapsed: Duration,
    ocr_total: Duration,
    early: bool,
}

/// Stream the whole window and OCR a changed frame every SAMPLE_INTERVAL
/// until `budget` runs out, `should_continue` goes false, or one text
/// area clearly wins.
fn watch(
    win: &HyprWindow,
    ocr: &dyn Ocr,
    budget: Duration,
    should_continue: &dyn Fn() -> bool,
    on_sample: &mut dyn FnMut(&SampleInfo),
) -> Result<Watch> {
    let start = Instant::now();
    let deadline = start + budget;
    if win.w <= 0 || win.h <= 0 {
        bail!("window has no size");
    }
    let mut stream = CaptureStream::open_with_window(win, (0, 0, win.w as u32, win.h as u32))?;
    let open = start.elapsed();
    let mut tracker: Option<Tracker> = None;
    let mut ocr_total = Duration::ZERO;
    let mut early = false;
    let mut last_frame: Option<image::RgbaImage> = None;
    let mut next_sample = Instant::now();
    loop {
        let now = Instant::now();
        if now >= deadline || !should_continue() {
            break;
        }
        if now < next_sample {
            std::thread::sleep((next_sample - now).min(SLEEP_SLICE));
            continue;
        }
        let img = match stream.next_event(deadline - now, should_continue)? {
            FrameEvent::Changed(img) => img,
            // Nothing new on screen (or out of time / cancelled).
            FrameEvent::Unchanged => continue,
            FrameEvent::Stopped => bail!("window closed or resized during text-box detection"),
        };
        next_sample = Instant::now() + SAMPLE_INTERVAL;
        let t0 = Instant::now();
        let boxes = ocr.run(&img)?;
        let ocr_time = t0.elapsed();
        ocr_total += ocr_time;
        let tr = tracker.get_or_insert_with(|| Tracker::new(img.width(), img.height()));
        let found = boxes.len();
        let (jp, novel) = tr.add_sample(boxes);
        on_sample(&SampleInfo {
            t: t0 - start,
            ocr: ocr_time,
            boxes: found,
            jp,
            novel,
        });
        last_frame = Some(img);
        if confident(&tr.clusters()) {
            early = true;
            break;
        }
    }

    let scale = match &tracker {
        Some(t) => (t.w as f32 / win.w as f32, t.h as f32 / win.h as f32),
        None => (stream.scale(), stream.scale()),
    };
    let clusters = tracker.as_ref().map(Tracker::clusters).unwrap_or_default();
    let pad = (PAD_LOGICAL * scale.0).round() as i32;
    let mut rect = None;
    let mut unrefined = None;
    let mut refined = None;
    if let Some((t, mut pick)) = tracker.as_ref().and_then(|t| Some((t, t.pick(&clusters)?))) {
        let mut full = pick.clone();
        t.grow_box(&mut full, pad);
        unrefined = Some(to_global(win, t.finish(&full, pad), scale));
        // Second look at the last frame, cropped to the region: best
        // effort, the full-window answer stands if it fails.
        if let Some(img) = last_frame.as_ref().filter(|_| should_continue()) {
            let area = t.search_area(&pick);
            let crop = image::imageops::crop_imm(
                img,
                area.x0 as u32,
                area.y0 as u32,
                area.w().max(1) as u32,
                area.h().max(1) as u32,
            )
            .to_image();
            let t0 = Instant::now();
            if let Ok(boxes) = ocr.run(&crop) {
                let (found, grew) = t.refine(&mut pick, area, boxes);
                refined = Some(Refined {
                    crop: (crop.width(), crop.height()),
                    ocr: t0.elapsed(),
                    found,
                    grew,
                });
            }
        }
        t.grow_box(&mut pick, pad);
        rect = Some(to_global(win, t.finish(&pick, pad), scale));
    }
    Ok(Watch {
        tracker,
        scale,
        clusters,
        rect,
        unrefined,
        refined,
        open,
        elapsed: start.elapsed(),
        ocr_total,
        early,
    })
}

/// True once the best area has shown new text often enough and clearly
/// beats every other.
fn confident(clusters: &[Cluster]) -> bool {
    match clusters {
        [best, rest @ ..] => {
            best.changed >= EARLY_STOP_SAMPLES
                && rest
                    .first()
                    .is_none_or(|c| best.score >= EARLY_STOP_MARGIN * c.score)
        }
        [] => false,
    }
}

/// Buffer-px rect → global logical rect, clamped to the window.
fn to_global(win: &HyprWindow, r: Rect, (sx, sy): (f32, f32)) -> (i32, i32, u32, u32) {
    let x0 = ((r.x0 as f32 / sx).floor() as i32).clamp(0, win.w);
    let y0 = ((r.y0 as f32 / sy).floor() as i32).clamp(0, win.h);
    let x1 = ((r.x1 as f32 / sx).ceil() as i32).clamp(x0, win.w);
    let y1 = ((r.y1 as f32 / sy).ceil() as i32).clamp(y0, win.h);
    (win.x + x0, win.y + y0, (x1 - x0) as u32, (y1 - y0) as u32)
}

/// Axis-aligned rect in buffer px, half-open.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

impl Rect {
    fn of(b: &OcrBox) -> Self {
        Rect {
            x0: b.x as i32,
            y0: b.y as i32,
            x1: (b.x + b.w) as i32,
            y1: (b.y + b.h) as i32,
        }
    }

    fn w(&self) -> i32 {
        self.x1 - self.x0
    }

    fn h(&self) -> i32 {
        self.y1 - self.y0
    }

    fn area(&self) -> i64 {
        self.w().max(0) as i64 * self.h().max(0) as i64
    }

    fn union(&self, o: &Rect) -> Rect {
        Rect {
            x0: self.x0.min(o.x0),
            y0: self.y0.min(o.y0),
            x1: self.x1.max(o.x1),
            y1: self.y1.max(o.y1),
        }
    }

    fn inter_area(&self, o: &Rect) -> i64 {
        let (gx, gy) = self.gaps(o);
        if gx >= 0 || gy >= 0 {
            0
        } else {
            gx as i64 * gy as i64
        }
    }

    /// Gaps between the rects along x and y; negative = overlap depth.
    fn gaps(&self, o: &Rect) -> (i32, i32) {
        (
            self.x0.max(o.x0) - self.x1.min(o.x1),
            self.y0.max(o.y0) - self.y1.min(o.y1),
        )
    }

    /// Into tategaki reading space in a window `win_w` wide: columns read
    /// right to left become rows read top to bottom (x ↔ y, x mirrored).
    fn transposed(&self, win_w: i32) -> Rect {
        Rect {
            x0: self.y0,
            y0: win_w - self.x1,
            x1: self.y1,
            y1: win_w - self.x0,
        }
    }

    /// Inverse of `transposed`.
    fn untransposed(&self, win_w: i32) -> Rect {
        Rect {
            x0: win_w - self.y1,
            y0: self.x0,
            x1: win_w - self.y0,
            y1: self.x1,
        }
    }
}

/// One JP line from one sample. `text` never leaves this module.
struct Item {
    sample: usize,
    r: Rect,
    text: Vec<char>,
    vertical: bool,
    /// Text not on screen in any earlier sample.
    novel: bool,
    /// Text seen earlier, but only elsewhere: it scrolled.
    moved: bool,
}

/// Where an item's text was seen before (`Tracker::seen_before`).
#[derive(Debug, PartialEq)]
enum Seen {
    New,
    Here,
    Moved,
}

impl Item {
    /// Line thickness: glyph height, or width for a tategaki column.
    fn thick(&self) -> i32 {
        if self.vertical {
            self.r.w()
        } else {
            self.r.h()
        }
    }
}

/// A block of text over the whole watch: the union of the footprints of
/// all lines that were ever adjacent.
struct Cluster {
    /// Buffer px (real space).
    rect: Rect,
    vertical: bool,
    /// Median line thickness and line pitch, buffer px.
    line: f32,
    pitch: f32,
    /// Top of the first text row (below any name plate), reading space.
    top: i32,
    /// Most samples with several rows had a name plate row over the text.
    named: bool,
    /// Most text rows in one sample (name plate not counted).
    lines: usize,
    /// Samples with any line here / with new text here (not scrolled in).
    present: usize,
    changed: usize,
    score: f32,
}

/// All JP lines seen so far in a `w`×`h` px window, linked into blocks.
struct Tracker {
    w: i32,
    h: i32,
    samples: usize,
    items: Vec<Item>,
    /// Union-find over `items` (adjacent lines share a root).
    parent: Vec<usize>,
}

impl Tracker {
    fn new(w: u32, h: u32) -> Self {
        Tracker {
            w: w as i32,
            h: h as i32,
            samples: 0,
            items: Vec::new(),
            parent: Vec::new(),
        }
    }

    /// Add one OCR result (buffer px of the whole window). Returns (JP
    /// lines kept, of which new text).
    fn add_sample(&mut self, boxes: Vec<OcrBox>) -> (usize, usize) {
        let sample = self.samples;
        self.samples += 1;
        let mut lines: Vec<Item> = boxes
            .into_iter()
            .filter(|b| {
                b.confidence >= MIN_CONFIDENCE && b.w > 0 && b.h > 0 && is_japanese_line(&b.text)
            })
            .take(MAX_LINES_PER_SAMPLE)
            .map(|b| Item {
                sample,
                r: Rect::of(&b),
                vertical: ocr::is_vertical(&b),
                text: b.text.chars().filter(|c| !c.is_whitespace()).collect(),
                novel: false,
                moved: false,
            })
            .collect();
        // The first sample is the baseline: nothing in it is "new".
        if sample > 0 {
            for it in &mut lines {
                let seen = self.seen_before(it);
                it.novel = seen == Seen::New;
                it.moved = seen == Seen::Moved;
            }
        }
        let counts = (lines.len(), lines.iter().filter(|i| i.novel).count());
        for it in lines {
            let i = self.items.len();
            self.items.push(it);
            self.parent.push(i);
            for j in 0..i {
                if adjacent(&self.items[i], &self.items[j]) {
                    self.union(i, j);
                }
            }
        }
        counts
    }

    /// Whether `it`'s text was on screen in an earlier sample: Here when
    /// the same line (up to OCR jitter) overlapped this spot, or here a
    /// longer line held it (the detector split it this time) or its pieces
    /// (the detector split it last time); Moved when the same line was
    /// only elsewhere (it scrolled: a backlog, a chat panel).
    fn seen_before(&self, it: &Item) -> Seen {
        let area = it.r.area();
        let mut moved = false;
        // Earlier lines lying inside `it`, concatenated per sample.
        let mut pieces: Vec<(usize, Vec<char>)> = Vec::new();
        for p in &self.items {
            let inter = it.r.inter_area(&p.r);
            if similar(&it.text, &p.text) {
                if inter > 0 {
                    return Seen::Here;
                }
                moved = true;
                continue;
            }
            if inter == 0 {
                continue;
            }
            if inter * 5 >= area * 4
                && it.text.len() >= 4
                && edit_distance(&it.text, &p.text, true) <= it.text.len() / 5
            {
                return Seen::Here;
            }
            if inter * 5 >= p.r.area() * 4 {
                match pieces.last_mut() {
                    Some((s, text)) if *s == p.sample => text.extend_from_slice(&p.text),
                    _ => pieces.push((p.sample, p.text.clone())),
                }
            }
        }
        if pieces.iter().any(|(_, text)| similar(&it.text, text)) {
            Seen::Here
        } else if moved {
            Seen::Moved
        } else {
            Seen::New
        }
    }

    fn find(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }

    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.parent[ra.max(rb)] = ra.min(rb);
        }
    }

    fn root(&self, mut i: usize) -> usize {
        while self.parent[i] != i {
            i = self.parent[i];
        }
        i
    }

    /// Rect in reading space (see `Rect::transposed`) for `vertical` text.
    fn reading(&self, r: Rect, vertical: bool) -> Rect {
        if vertical { r.transposed(self.w) } else { r }
    }

    /// Blocks of text, best first.
    fn clusters(&self) -> Vec<Cluster> {
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in 0..self.items.len() {
            groups.entry(self.root(i)).or_default().push(i);
        }
        let mut out: Vec<Cluster> = groups.into_values().map(|m| self.cluster(&m)).collect();
        out.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then((a.rect.y0, a.rect.x0).cmp(&(b.rect.y0, b.rect.x0)))
        });
        out
    }

    fn cluster(&self, members: &[usize]) -> Cluster {
        let items: Vec<&Item> = members.iter().map(|&i| &self.items[i]).collect();
        let rect = items.iter().fold(items[0].r, |acc, it| acc.union(&it.r));
        let vertical = 2 * items.iter().filter(|it| it.vertical).count() > items.len();
        let line = median(items.iter().map(|it| it.thick() as f32).collect()).max(1.0);

        let mut per: BTreeMap<usize, Vec<&Item>> = BTreeMap::new();
        for &it in &items {
            per.entry(it.sample).or_default().push(it);
        }
        let (mut lines, mut chars, mut change, mut changed) = (0, 0, 0.0, 0);
        let mut top = i32::MAX;
        let (mut named, mut multi) = (0, 0);
        let mut pitches = Vec::new();
        for group in per.values() {
            chars += group.iter().map(|it| it.text.len()).sum::<usize>();
            let new: usize = group
                .iter()
                .filter(|it| it.novel)
                .map(|it| it.text.len())
                .sum();
            // New text that arrived by scrolling the rest (a chat panel, a
            // log) counts for little: dialogue replaces text in place.
            let moved = group.iter().filter(|it| it.moved).count() as f32 / group.len() as f32;
            change += (new.min(NEW_CHARS_CAP) as f32).sqrt() * (1.0 - moved);
            changed += usize::from(new > 0 && moved < 0.5);

            let mut ls: Vec<(Rect, usize)> = group
                .iter()
                .map(|it| (self.reading(it.r, vertical), it.text.len()))
                .collect();
            let (name, body) = rows(&mut ls, line);
            named += usize::from(name);
            multi += usize::from(body.len() + usize::from(name) > 1);
            lines = lines.max(body.len());
            top = top.min(body[0]);
            pitches.extend(body.windows(2).map(|w| (w[1] - w[0]) as f32));
        }
        let present = per.len();
        let pitch = if pitches.is_empty() {
            1.5 * line
        } else {
            median(pitches).clamp(line, 3.0 * line)
        };
        let presence = present as f32 / self.samples.max(1) as f32;
        let mean_chars = chars as f32 / present as f32;
        let score = self.prior(rect, vertical, lines, line)
            * (CHANGE_WEIGHT * change + mean_chars.sqrt() * presence);
        Cluster {
            rect,
            vertical,
            line,
            pitch,
            top,
            named: named * 2 > multi,
            lines,
            present,
            changed,
            score,
        }
    }

    /// Layout prior: dialogue is set in big glyphs, in wide multi-line
    /// boxes, for horizontal text in the lower part of the window; HUD and
    /// chat-like text is small.
    fn prior(&self, rect: Rect, vertical: bool, lines: usize, line: f32) -> f32 {
        let (extent, pos) = if vertical {
            (rect.h() as f32 / self.h as f32, 1.0)
        } else {
            let cy = (rect.y0 + rect.y1) as f32 / 2.0 / self.h as f32;
            let pos = if cy >= 0.6 {
                1.4
            } else if cy >= 0.4 {
                1.0
            } else {
                0.8
            };
            (rect.w() as f32 / self.w as f32, pos)
        };
        let lines = 1.0 + 0.15 * (lines.clamp(1, 4) - 1) as f32;
        let size = (line / self.h as f32 / BIG_GLYPH).clamp(0.4, 1.0);
        (0.4 + extent.min(0.8)) * pos * lines * size
    }

    /// The area to lock onto: the best cluster plus a name plate beside it
    /// and paragraphs aligned with it. Other text is kept as obstacles for
    /// `grow_box`.
    fn pick(&self, clusters: &[Cluster]) -> Option<Pick> {
        let best = clusters.first()?;
        let v = best.vertical;
        // Reading space throughout: lines run left→right, top→bottom.
        let text = self.reading(best.rect, v);
        let line = best.line;
        let mut region = text;
        let mut others = Vec::new();
        for c in &clusters[1..] {
            let r = self.reading(c.rect, v);
            if is_name_plate(r, text, line) {
                region = region.union(&r);
            } else {
                others.push((r, c.vertical == v && (c.line - line).abs() <= 0.2 * line));
            }
        }
        loop {
            let before = others.len();
            others.retain(|&(r, same_size)| {
                let (_, gap) = r.gaps(&region);
                let aligned = same_size
                    && ((r.x0 - region.x0).abs() as f32) <= 1.5 * line
                    && (gap as f32) <= PARA_GAP * line;
                if aligned {
                    region = region.union(&r);
                }
                !aligned
            });
            if others.len() == before {
                break;
            }
        }
        Some(Pick {
            text,
            region,
            others: others.into_iter().map(|(r, _)| r).collect(),
            line,
            pitch: best.pitch,
            pitch_seen: best.lines > 1,
            top: best.top,
            lines: best.lines,
            named: best.named,
            vertical: v,
        })
    }

    /// Where to look again, on a crop (real space, clamped): the region
    /// with room for a name plate above or left of it, missed lines below
    /// and the box's mirrored width to the right.
    fn search_area(&self, p: &Pick) -> Rect {
        let l = p.line.round() as i32;
        let (ww, wh) = if p.vertical {
            (self.h, self.w)
        } else {
            (self.w, self.h)
        };
        let r = Rect {
            x0: p.region.x0 - 6 * l,
            y0: p.region.y0 - 3 * l,
            x1: (p.region.x1 + 2 * l).max(ww - p.region.x0 + l),
            // Text under a lone name tag can be set much bigger than it.
            y1: p.region.y1 + (3 * l).max(wh / 8),
        };
        self.clamped(self.real(r, p.vertical))
    }

    /// Add the lines that a crop OCR of `crop` (real space; `boxes`
    /// relative to it) found to belong to the text: lines mostly inside the
    /// region, its name plate, aligned paragraphs. A crop is read at a
    /// higher detector resolution than the whole window, so this catches
    /// lines the full-window pass missed (and the name plate over them).
    /// Never shrinks. Returns (JP lines found, lines that grew the region).
    fn refine(&self, p: &mut Pick, crop: Rect, boxes: Vec<OcrBox>) -> (usize, usize) {
        let mut lines: Vec<(Rect, usize)> = boxes
            .iter()
            .filter(|b| b.confidence >= MIN_CONFIDENCE && is_japanese_line(&b.text))
            .map(|b| {
                let r = Rect::of(b);
                let r = Rect {
                    x0: r.x0 + crop.x0,
                    y0: r.y0 + crop.y0,
                    x1: r.x1 + crop.x0,
                    y1: r.y1 + crop.y0,
                };
                (self.reading(r, p.vertical), b.text.chars().count())
            })
            .collect();
        let found = lines.len();
        let mut grew = 0;
        let mut kept = Vec::new();
        loop {
            let before = lines.len();
            lines.retain(|&(r, n)| {
                let inside = r.inter_area(&p.region) * 2 >= r.area();
                let (_, gap) = r.gaps(&p.region);
                let aligned = ((r.h() as f32) - p.line).abs() <= 0.2 * p.line
                    && ((r.x0 - p.region.x0).abs() as f32) <= 1.5 * p.line
                    && (gap as f32) <= PARA_GAP * p.line;
                let belongs = inside
                    || aligned
                    || is_name_plate(r, p.text, p.line)
                    || is_name_plate(p.text, r, r.h() as f32);
                if belongs {
                    if p.region.union(&r) != p.region {
                        p.region = p.region.union(&r);
                        grew += 1;
                    }
                    kept.push((r, n));
                }
                !belongs
            });
            if lines.len() == before {
                break;
            }
        }
        // The crop shows the whole box at once: its rows tell the line
        // count, pitch and name plate the samples may have missed.
        let line = median(kept.iter().map(|(r, _)| r.h() as f32).collect()).max(p.line);
        let (name, body) = rows(&mut kept, line);
        if let Some(&first) = body.first() {
            let text = kept
                .iter()
                .filter(|(r, _)| r.y0 >= first)
                .fold(None, |acc: Option<Rect>, (r, _)| {
                    Some(acc.map_or(*r, |a| a.union(r)))
                });
            if name {
                // What the samples took for the first text row (or all of
                // the text) is the name plate over it.
                p.named = true;
                p.top = first;
                p.text = text.unwrap_or(p.text);
                if !p.pitch_seen {
                    p.pitch = 1.5 * line;
                }
                p.line = line;
            } else {
                p.top = p.top.min(first);
                p.text = text.map_or(p.text, |t| t.union(&p.text));
            }
            p.lines = p.lines.max(body.len());
            if body.len() > 1 && !p.pitch_seen {
                let pitches = body.windows(2).map(|w| (w[1] - w[0]) as f32).collect();
                p.pitch = median(pitches).clamp(p.line, 3.0 * p.line);
                p.pitch_seen = true;
            }
        }
        (found, grew)
    }

    /// A text box (wide, or under a name plate) is grown to MIN_BOX_LINES
    /// lines and to the width mirroring its left margin (boxes are
    /// centered), stopping `pad` short of other text.
    fn grow_box(&self, p: &mut Pick, pad: i32) {
        let (ww, wh) = if p.vertical {
            (self.h, self.w)
        } else {
            (self.w, self.h)
        };
        if !p.named && (p.text.w() as f32) < WIDE_BOX * ww as f32 {
            return;
        }
        if (p.lines as f32) < MIN_BOX_LINES {
            let want = p.top + (p.pitch * (MIN_BOX_LINES - 1.0) + p.line).round() as i32;
            p.region.y1 = grow(p.region, want.min(wh), &p.others, pad, false);
        }
        // Slack for a line ending in wide punctuation.
        let want = ww - p.region.x0 + p.line.round() as i32;
        if want > p.region.x1 {
            p.region.x1 = grow(p.region, want, &p.others, pad, true);
        }
    }

    /// The final rect: `p.region` padded by `pad`, real space, clamped.
    fn finish(&self, p: &Pick, pad: i32) -> Rect {
        let padded = Rect {
            x0: p.region.x0 - pad,
            y0: p.region.y0 - pad,
            x1: p.region.x1 + pad,
            y1: p.region.y1 + pad,
        };
        self.clamped(self.real(padded, p.vertical))
    }

    /// Inverse of `reading`.
    fn real(&self, r: Rect, vertical: bool) -> Rect {
        if vertical { r.untransposed(self.w) } else { r }
    }

    fn clamped(&self, r: Rect) -> Rect {
        Rect {
            x0: r.x0.max(0),
            y0: r.y0.max(0),
            x1: r.x1.min(self.w),
            y1: r.y1.min(self.h),
        }
    }
}

/// A chosen text area before padding, reading space (`Rect::transposed`).
#[derive(Clone)]
struct Pick {
    /// The text lines (no name plate).
    text: Rect,
    /// The text plus name plate and paragraphs; `grow_box` grows it.
    region: Rect,
    /// Other text seen: growth stops short of it.
    others: Vec<Rect>,
    /// Line thickness and pitch, buffer px; whether the pitch was measured.
    line: f32,
    pitch: f32,
    pitch_seen: bool,
    /// Top of the first text row, most text rows, name plate seen (see
    /// `Cluster`).
    top: i32,
    lines: usize,
    named: bool,
    vertical: bool,
}

/// Rows of one sample's lines (reading space, with char counts; sorted
/// here): a line starting at least half a line below the current row's
/// top opens the next row. A lone short label opening several rows is the
/// name plate, not a line (unless all rows are short: a menu). Returns
/// (name plate row, tops of the text rows).
fn rows(lines: &mut [(Rect, usize)], line: f32) -> (bool, Vec<i32>) {
    lines.sort_by_key(|(r, _)| r.y0);
    let mut rows: Vec<Vec<(Rect, usize)>> = Vec::new();
    for &l in lines.iter() {
        match rows.last_mut() {
            Some(row) if ((l.0.y0 - row[0].0.y0) as f32) < 0.5 * line => row.push(l),
            _ => rows.push(vec![l]),
        }
    }
    let short = |row: &Vec<(Rect, usize)>| matches!(row.as_slice(), [(r, n)] if *n <= NAME_CHARS && (r.w() as f32) < 7.0 * line);
    // Three or more short rows are a menu, not a name over text.
    let name = rows.len() > 1 && short(&rows[0]) && !(rows.len() > 2 && rows.iter().all(short));
    let tops = rows[usize::from(name)..]
        .iter()
        .map(|row| row[0].0.y0)
        .collect();
    (name, tops)
}

/// Japanese text, or a dialogue line of only CJK punctuation (「……」,
/// 「！」), which `ocr::has_japanese` doesn't count. English games: real
/// English words.
fn is_japanese_line(s: &str) -> bool {
    if SOURCE_EN.load(Ordering::Acquire) {
        return ocr::has_source_text(s, "en");
    }
    ocr::has_japanese(s)
        || s.chars().any(|c| {
            matches!(
                c,
                '、' | '。'
                    | '「'
                    | '」'
                    | '『'
                    | '』'
                    | '【'
                    | '】'
                    | '〜'
                    | '！'
                    | '？'
                    | '…'
                    | '‥'
                    | '―'
            )
        })
}

/// True when two lines belong to one block of text: overlapping, next to
/// each other on a row, or stacked with about a line of gap at most. Lines
/// of very different glyph size or orientation only join if they overlap.
fn adjacent(a: &Item, b: &Item) -> bool {
    let (gx, gy) = a.r.gaps(&b.r);
    if gx <= 0 && gy <= 0 {
        return true;
    }
    if a.vertical != b.vertical {
        return false;
    }
    let (ta, tb) = (a.thick() as f32, b.thick() as f32);
    let (lh, lmin) = (ta.max(tb), ta.min(tb));
    if lmin < 0.5 * lh {
        return false;
    }
    // Gap along the reading direction / across lines.
    let (along, across) = if a.vertical { (gy, gx) } else { (gx, gy) };
    let (along, across) = (along as f32, across as f32);
    if across <= -0.5 * lmin {
        along <= ROW_GAP * lh
    } else if along <= 0.0 {
        across <= LINE_GAP * lh
    } else {
        false
    }
}

/// A short label just above the text's first line, or left of it: the
/// speaker's name plate. Reading space.
fn is_name_plate(r: Rect, text: Rect, line: f32) -> bool {
    let f = |v: i32| v as f32;
    let small = f(r.h()) <= 2.5 * line && f(r.w()) <= 12.0 * line;
    let above = f(r.y1) <= f(text.y0) + 0.3 * line
        && f(text.y0 - r.y1) <= 2.5 * line
        && f(r.x0) >= f(text.x0) - 6.0 * line
        && f(r.x1) <= f(text.x1) + line;
    let left = f(r.x1) <= f(text.x0) + 0.3 * line
        && f(text.x0 - r.x1) <= 4.0 * line
        && f(r.y0) < f(text.y0) + 1.5 * line
        && f(r.y1) > f(text.y0) - line;
    small && (above || left)
}

/// Move `r`'s bottom edge (`right`: right edge) out to `want`, stopping
/// short of other text beyond that edge. Reading space.
fn grow(r: Rect, want: i32, others: &[Rect], pad: i32, right: bool) -> i32 {
    let (edge, stop) = if right {
        let stop = others
            .iter()
            .filter(|o| o.y0 < r.y1 && o.y1 > r.y0 && o.x0 >= r.x1)
            .map(|o| o.x0 - 2 * pad)
            .min();
        (r.x1, stop)
    } else {
        let stop = others
            .iter()
            .filter(|o| o.x0 < r.x1 && o.x1 > r.x0 && o.y0 >= r.y1)
            .map(|o| o.y0 - 2 * pad)
            .min();
        (r.y1, stop)
    };
    want.min(stop.unwrap_or(want)).max(edge)
}

/// Same line up to OCR jitter: edit distance at most a fifth of the longer.
fn similar(a: &[char], b: &[char]) -> bool {
    let tol = a.len().max(b.len()) / 5;
    a.len().abs_diff(b.len()) <= tol && edit_distance(a, b, false) <= tol
}

/// Levenshtein distance from `a` to `b`, or with `within` to the closest
/// substring of `b`.
fn edit_distance(a: &[char], b: &[char], within: bool) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).map(|j| if within { 0 } else { j }).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != cb))
                .min(prev[j + 1] + 1)
                .min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    if within {
        prev.into_iter().min().unwrap_or(0)
    } else {
        prev[b.len()]
    }
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 1920;
    const H: u32 = 1080;

    fn bx(x: u32, y: u32, w: u32, h: u32, text: &str) -> OcrBox {
        OcrBox {
            x,
            y,
            w,
            h,
            text: text.to_string(),
            confidence: 0.9,
        }
    }

    fn run(samples: Vec<Vec<OcrBox>>) -> (Tracker, Vec<Cluster>, Option<Rect>) {
        let mut t = Tracker::new(W, H);
        for s in samples {
            t.add_sample(s);
        }
        let clusters = t.clusters();
        let pick = t.pick(&clusters).map(|mut p| {
            t.grow_box(&mut p, 10);
            t.finish(&p, 10)
        });
        (t, clusters, pick)
    }

    fn contains(outer: Rect, inner: Rect) -> bool {
        outer.x0 <= inner.x0 && outer.y0 <= inner.y0 && outer.x1 >= inner.x1 && outer.y1 >= inner.y1
    }

    fn r(x: i32, y: i32, w: i32, h: i32) -> Rect {
        Rect {
            x0: x,
            y0: y,
            x1: x + w,
            y1: y + h,
        }
    }

    #[test]
    fn edit_distances() {
        let c = |s: &str| s.chars().collect::<Vec<_>>();
        assert_eq!(edit_distance(&c("今日は"), &c("今日も"), false), 1);
        assert_eq!(edit_distance(&c("abc"), &c(""), false), 3);
        assert_eq!(
            edit_distance(&c("天気"), &c("今日は良い天気ですね"), true),
            0
        );
        assert_eq!(
            edit_distance(&c("天気だ"), &c("今日は良い天気ですね"), true),
            1
        );
        assert!(similar(
            &c("今日はとても良い天気ですね。"),
            &c("今日はとても良い天気ですわ。")
        ));
        assert!(!similar(&c("散歩に"), &c("散歩に行きましょうか、先輩。")));
        assert!(!similar(&c("今日は"), &c("今日も")));
    }

    /// Static HUD and menu text plus a dialogue box (name plate + lines)
    /// whose text changes every sample, with a typewriter partial.
    fn vn_samples() -> Vec<Vec<OcrBox>> {
        let hud = || bx(40, 30, 260, 32, "第一章　出会いの季節");
        let menu = || {
            vec![
                bx(1700, 400, 160, 32, "セーブする"),
                bx(1700, 450, 160, 32, "ロードする"),
            ]
        };
        let dlg: Vec<Vec<OcrBox>> = vec![
            vec![
                bx(300, 760, 60, 36, "葵"),
                bx(300, 820, 700, 36, "今日はとても良い天気ですね。"),
            ],
            vec![bx(300, 760, 60, 36, "葵"), bx(300, 820, 150, 36, "散歩に")],
            vec![
                bx(300, 760, 60, 36, "葵"),
                bx(300, 820, 720, 36, "散歩に行きましょうか、先輩。"),
                bx(300, 870, 600, 36, "公園の桜がきれいですよ。"),
            ],
            vec![
                bx(300, 760, 100, 36, "先輩"),
                bx(300, 820, 260, 36, "そうだね。"),
            ],
            vec![
                bx(300, 760, 100, 36, "先輩"),
                bx(300, 820, 400, 36, "じゃあ、行こうか。"),
            ],
            vec![bx(300, 760, 60, 36, "葵"), bx(300, 820, 120, 36, "うん！")],
        ];
        dlg.into_iter()
            .map(|mut s| {
                s.push(hud());
                s.extend(menu());
                s
            })
            .collect()
    }

    #[test]
    fn picks_changing_dialogue_over_static_text() {
        let (_, clusters, pick) = run(vn_samples());
        let best = &clusters[0];
        assert_eq!(
            best.rect,
            Rect {
                x0: 300,
                y0: 760,
                x1: 1020,
                y1: 906
            }
        );
        assert_eq!(best.changed, 5);
        assert_eq!(best.lines, 2);
        assert_eq!((best.top, best.pitch), (820, 50.0));
        assert!(clusters[1..].iter().all(|c| c.changed == 0));
        assert!(confident(&clusters));
        let pick = pick.unwrap();
        // Padded, grown to three dialogue lines (pitch 50) and mirrored to
        // the centered width (+ a line of slack); HUD and menu stay out.
        assert_eq!(
            pick,
            Rect {
                x0: 290,
                y0: 750,
                x1: 1666,
                y1: 966
            }
        );
        assert!(pick.y0 > 62 && pick.x1 < 1700);
    }

    #[test]
    fn static_only_picks_dialogue_like_block() {
        let s = vec![
            bx(40, 30, 260, 32, "第一章　出会いの季節"),
            bx(1700, 400, 160, 32, "セーブする"),
            bx(300, 820, 700, 36, "今日はとても良い天気ですね。"),
            bx(300, 870, 600, 36, "公園の桜がきれいですよ。"),
        ];
        let (_, clusters, pick) = run(vec![s.clone(), s.clone(), s]);
        assert!(clusters.iter().all(|c| c.changed == 0));
        assert!(!confident(&clusters));
        let pick = pick.unwrap();
        assert!(contains(pick, r(300, 820, 700, 86)));
        assert!(pick.y0 > 62 && pick.x1 < 1700);
    }

    #[test]
    fn none_without_japanese() {
        let (_, clusters, pick) = run(vec![
            vec![bx(300, 820, 700, 36, "Hello there, how are you?")],
            vec![bx(300, 820, 700, 36, "・ー・")],
        ]);
        assert!(clusters.is_empty());
        assert_eq!(pick, None);
        let (_, _, pick) = run(Vec::new());
        assert_eq!(pick, None);
    }

    #[test]
    fn ocr_jitter_and_resegmentation_are_not_new() {
        let mut t = Tracker::new(W, H);
        t.add_sample(vec![bx(300, 820, 700, 36, "今日はとても良い天気ですね。")]);
        // One wrong character.
        assert_eq!(
            t.add_sample(vec![bx(301, 821, 699, 35, "今日はとても良い天気ですわ。")]),
            (1, 0)
        );
        // Split in two.
        assert_eq!(
            t.add_sample(vec![
                bx(300, 820, 300, 36, "今日はとても"),
                bx(610, 820, 390, 36, "良い天気ですね。"),
            ]),
            (2, 0)
        );
        // Whole again, and a split-then-whole line seen only split before.
        assert_eq!(
            t.add_sample(vec![bx(300, 820, 700, 36, "今日はとても良い天気ですね。")]),
            (1, 0)
        );
        // A new line at the same spot is new, so is its typewriter growth.
        assert_eq!(t.add_sample(vec![bx(300, 820, 150, 36, "散歩に")]), (1, 1));
        assert_eq!(
            t.add_sample(vec![bx(300, 820, 720, 36, "散歩に行きましょうか、先輩。")]),
            (1, 1)
        );
        // Low confidence and non-JP lines are dropped.
        let mut low = bx(300, 820, 720, 36, "散歩");
        low.confidence = 0.2;
        assert_eq!(
            t.add_sample(vec![low, bx(300, 900, 300, 36, "Auto Skip")]),
            (0, 0)
        );
    }

    #[test]
    fn grows_to_three_lines_but_stops_at_other_text() {
        // One-line dialogue at a time; a static JP quick menu below it.
        let lines = [
            "今日はとても良い天気ですね。",
            "散歩に行きましょうか、先輩。",
            "公園の桜がきれいですよ。",
        ];
        let samples = lines
            .iter()
            .map(|l| {
                vec![
                    bx(300, 800, 700, 36, l),
                    bx(300, 900, 500, 24, "オート　スキップ　セーブ"),
                ]
            })
            .collect();
        let (_, clusters, pick) = run(samples);
        assert_eq!(clusters[0].rect, r(300, 800, 700, 36));
        let pick = pick.unwrap();
        // Wanted 800 + 2 × 54 + 36 = 944; the menu at 900 stops it at 880
        // (+ padding).
        assert_eq!(pick.y1, 890);
        assert!(pick.y1 < 900);
        // Without the menu it grows all the way.
        let samples = lines
            .iter()
            .map(|l| vec![bx(300, 800, 700, 36, l)])
            .collect();
        let (_, _, pick) = run(samples);
        assert_eq!(pick.unwrap().y1, 954);
    }

    #[test]
    fn crop_pass_adds_missed_name_plate_and_line_only() {
        // The full-window pass sees one dialogue line at a time, a side
        // button and a quick-save row; the crop pass also finds the name
        // plate and a second line.
        let samples = [
            "今日はとても良い天気ですね。",
            "散歩に行きましょうか、先輩。",
            "公園の桜がきれいですよ。",
        ]
        .iter()
        .map(|l| {
            vec![
                bx(300, 820, 700, 36, l),
                bx(1100, 820, 160, 30, "クイックセーブ"),
                bx(300, 990, 400, 24, "Qセーブ　Qロード"),
            ]
        })
        .collect::<Vec<_>>();
        let mut t = Tracker::new(W, H);
        for s in samples {
            t.add_sample(s);
        }
        let clusters = t.clusters();
        let mut pick = t.pick(&clusters).unwrap();
        assert_eq!(pick.region, r(300, 820, 700, 36));
        // Without the crop pass: grown to 3 lines (stops before the
        // quick-save row) and right up to the side button.
        let mut full = pick.clone();
        t.grow_box(&mut full, 10);
        assert_eq!(
            full.region,
            Rect {
                x0: 300,
                y0: 820,
                x1: 1080,
                y1: 964
            }
        );
        // The crop reaches 3 lines up, an eighth of the window down and
        // the mirrored box width.
        let area = t.search_area(&pick);
        assert_eq!(
            area,
            Rect {
                x0: 84,
                y0: 712,
                x1: 1656,
                y1: 991
            }
        );
        let crop = vec![
            bx(216, 52, 90, 36, "葵"),
            bx(216, 108, 700, 36, "公園の桜がきれいですね。"),
            bx(216, 154, 500, 36, "散歩に行きましょう。"),
            bx(1016, 108, 160, 30, "クイックセーブ"),
        ];
        assert_eq!(t.refine(&mut pick, area, crop), (4, 2));
        assert!(pick.named);
        assert_eq!((pick.top, pick.lines, pick.pitch), (820, 2, 46.0));
        assert_eq!(
            pick.region,
            Rect {
                x0: 300,
                y0: 764,
                x1: 1000,
                y1: 902
            }
        );
        // Grown with the measured pitch: 820 + 2 × 46 + 36.
        t.grow_box(&mut pick, 10);
        assert_eq!(
            t.finish(&pick, 10),
            Rect {
                x0: 290,
                y0: 754,
                x1: 1090,
                y1: 958
            }
        );
    }

    #[test]
    fn crop_pass_finds_the_line_under_a_lone_name_tag() {
        // Full-window OCR only saw a small name tag; the crop finds the
        // (bigger) dialogue line under it, so the tag names a text box.
        let tag = || vec![bx(241, 537, 163, 19, "リア・P・リーザス")];
        let mut t = Tracker::new(1024, 768);
        t.add_sample(tag());
        t.add_sample(tag());
        let clusters = t.clusters();
        let mut pick = t.pick(&clusters).unwrap();
        let area = t.search_area(&pick);
        // Down at least an eighth of the window, right to the mirror.
        assert_eq!(
            area,
            Rect {
                x0: 127,
                y0: 480,
                x1: 802,
                y1: 652
            }
        );
        let crop = vec![
            bx(114, 57, 163, 19, "リア・P・リーザス"),
            bx(123, 120, 400, 30, "「ダーーーーーーリン！！」"),
        ];
        assert_eq!(t.refine(&mut pick, area, crop), (2, 1));
        assert!(pick.named);
        assert_eq!(
            (pick.top, pick.lines, pick.line, pick.pitch),
            (600, 1, 30.0, 45.0)
        );
        t.grow_box(&mut pick, 10);
        // Tag + 3 lines of 30 px (600 + 2 × 45 + 30), mirrored right.
        assert_eq!(
            t.finish(&pick, 10),
            Rect {
                x0: 231,
                y0: 527,
                x1: 823,
                y1: 730
            }
        );
    }

    #[test]
    fn short_menu_is_not_a_named_box() {
        let menu = || {
            vec![
                bx(100, 150, 60, 20, "保健室"),
                bx(100, 190, 40, 20, "教室"),
                bx(100, 230, 40, 20, "屋上"),
            ]
        };
        let mut t = Tracker::new(640, 480);
        t.add_sample(menu());
        t.add_sample(menu());
        let clusters = t.clusters();
        assert!(!clusters[0].named);
        let mut pick = t.pick(&clusters).unwrap();
        let area = t.search_area(&pick);
        let crop = menu()
            .into_iter()
            .map(|mut b| {
                b.x -= area.x0 as u32;
                b.y -= area.y0 as u32;
                b
            })
            .collect();
        assert_eq!(t.refine(&mut pick, area, crop), (3, 0));
        assert!(!pick.named);
        t.grow_box(&mut pick, 10);
        assert_eq!(
            t.finish(&pick, 10),
            Rect {
                x0: 90,
                y0: 140,
                x1: 170,
                y1: 260
            }
        );
    }

    #[test]
    fn punctuation_line_under_name_plate_is_a_text_box() {
        // Only 「！」 under a name plate: still the dialogue box, grown to
        // three lines and the centered width.
        let s = vec![
            bx(327, 816, 111, 37, "【夏之】"),
            bx(365, 868, 73, 34, "「!」"),
            bx(1744, 1033, 139, 31, "メニュー"),
        ];
        let (_, clusters, pick) = run(vec![s.clone(), s.clone(), s]);
        assert_eq!(
            clusters[0].rect,
            Rect {
                x0: 327,
                y0: 816,
                x1: 438,
                y1: 902
            }
        );
        assert!(clusters[0].named);
        // 868 + 2 × 55.5 + 37 (median line 37, pitch 1.5 lines); mirror
        // of x 327 + a line of slack; padded.
        assert_eq!(
            pick.unwrap(),
            Rect {
                x0: 317,
                y0: 806,
                x1: 1640,
                y1: 1026
            }
        );
    }

    #[test]
    fn attaches_detached_name_plate() {
        // Name plate 60 px (1.7 lines) above the text: too far to join the
        // block, close enough to count as its name plate.
        let samples = [
            "今日はとても良い天気ですね。",
            "散歩に行きましょうか、先輩。",
        ]
        .iter()
        .map(|l| {
            vec![
                bx(320, 704, 120, 36, "ナレーター"),
                bx(300, 800, 700, 36, l),
            ]
        })
        .collect();
        let (_, clusters, pick) = run(samples);
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0].rect, r(300, 800, 700, 36));
        assert_eq!(pick.unwrap().y0, 694);
    }

    /// Distinct pseudo-random kana lines (no two similar).
    fn kana(seed: u32, n: usize) -> String {
        const K: &str = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめも";
        let k: Vec<char> = K.chars().collect();
        let mut x = seed.wrapping_mul(2_654_435_761) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                k[(x % k.len() as u32) as usize]
            })
            .collect()
    }

    #[test]
    fn scrolling_chat_loses_to_dialogue() {
        // A chat panel gets a new comment every sample (everything scrolls
        // up a row); the dialogue changes twice.
        let samples = (0..12)
            .map(|s: u32| {
                let mut v: Vec<OcrBox> = (0..20)
                    .map(|k: u32| bx(1500, 200 + 30 * k, 380, 22, &kana(1000 + s + k, 10)))
                    .collect();
                v.push(bx(200, 760, 1000, 40, &kana(1 + s / 4, 22)));
                v
            })
            .collect();
        let (t, clusters, pick) = run(samples);
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0].rect, r(200, 760, 1000, 40));
        assert_eq!(clusters[0].changed, 2);
        let chat = &clusters[1];
        assert_eq!((chat.rect.x0, chat.lines, chat.changed), (1500, 20, 0));
        // Each later sample: one new comment, the rest moved.
        assert_eq!(t.items.iter().filter(|i| i.novel).count(), 11 + 2);
        assert_eq!(t.items.iter().filter(|i| i.moved).count(), 11 * 19);
        assert!(pick.unwrap().x1 < 1500);
    }

    #[test]
    fn absorbs_aligned_paragraphs() {
        // NVL page: paragraphs a blank line apart appear one by one.
        let a = vec![
            bx(200, 100, 1400, 36, "一つ目の段落の一行目のテキストです。"),
            bx(200, 150, 900, 36, "一つ目の段落の二行目です。"),
        ];
        let b = vec![
            bx(
                200,
                250,
                1500,
                36,
                "二つ目の段落が現れて文章が続いていきます。",
            ),
            bx(200, 300, 700, 36, "そして二行目へ。"),
        ];
        let c = vec![
            bx(
                200,
                400,
                1450,
                36,
                "三つ目の段落もまた同じように始まっていく。",
            ),
            bx(200, 450, 1200, 36, "物語は静かに進んでいくのだった。"),
            bx(200, 500, 600, 36, "そして夜が明ける。"),
        ];
        let samples = (0..12)
            .map(|s| {
                let mut v = a.clone();
                if s >= 4 {
                    v.extend(b.clone());
                }
                if s >= 8 {
                    v.extend(c.clone());
                }
                v
            })
            .collect();
        let (_, clusters, pick) = run(samples);
        assert_eq!(clusters.len(), 3);
        assert_eq!(
            pick.unwrap(),
            Rect {
                x0: 190,
                y0: 90,
                x1: 1766,
                y1: 546
            }
        );
    }

    #[test]
    fn tategaki_columns_on_the_right() {
        // Columns read right to left in the right third; a static
        // horizontal label at the bottom left.
        let texts = [
            ["今日はとても良い天気ですね", "散歩に行きましょうか"],
            ["公園の桜がきれいですよ", "そうだね行こうか"],
            ["じゃあまた明日学校で", "うん楽しみにしてる"],
        ];
        let samples = texts
            .iter()
            .map(|[a, b]| {
                vec![
                    bx(1700, 100, 40, 520, a),
                    bx(1640, 100, 40, 400, b),
                    bx(40, 1000, 300, 32, "セーブする場所"),
                ]
            })
            .collect();
        let (_, clusters, pick) = run(samples);
        assert!(clusters[0].vertical);
        assert_eq!(clusters[0].rect, r(1640, 100, 100, 520));
        assert_eq!(clusters[0].lines, 2);
        let pick = pick.unwrap();
        assert!(contains(pick, r(1640, 100, 100, 520)));
        // Tall enough for the box heuristics: grown left to three columns
        // (pitch 60), down to mirror the top margin (+ a column of slack).
        assert_eq!(
            pick,
            Rect {
                x0: 1570,
                y0: 90,
                x1: 1750,
                y1: 1030
            }
        );
    }
}
