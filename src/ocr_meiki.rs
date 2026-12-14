// MeikiOCR: D-FINE detector + per-character D-FINE recognizer with
// MobileNetV4 backbones. Recognizer treats each character as an object
// whose class label is its Unicode codepoint.
// Repos: rtr46/meiki.text.detect.v0, rtr46/meiki.txt.recognition.v0
// Pre/post-processing follows the upstream pipeline (github.com/rtr46/meikiocr,
// ocr.py): letterboxed detection, batched recognition, padding-hallucination
// filter, confidence-ordered character NMS, and (optionally) the beta
// vertical recognizer for tategaki columns.

use crate::config;
use crate::ocr::{self, Ocr, OcrBox};
use anyhow::{Context, Result, anyhow, bail};
use image::RgbaImage;
use ort::ep::{self, ArenaExtendStrategy, cuda::ConvAlgorithmSearch};
use ort::session::Session;
use ort::session::builder::SessionBuilder;
use ort::value::{Tensor, TensorRef};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

// Detector: 960x544, image letterboxed (aspect kept, padded right/bottom).
// Boxes scoring above DET_CONF are lines. Borderline ones above DET_LOW
// (long dashes, grey or letter-spaced buttons, white-on-colour menu bars)
// only count when the recognizer reads Japanese in them with at least
// LOW_DET_MIN_CONF; below that they're mostly UI junk.
const DET_W: usize = 960;
const DET_H: usize = 544;
const DET_CONF: f32 = 0.5;
const DET_LOW: f32 = 0.35;
const LOW_DET_MIN_CONF: f32 = 0.72;

// Recognizer: 32-tall, up to 960 wide, right-padded with black.
const REC_H: usize = 32;
const REC_W: usize = 960;
const REC_CONF: f32 = 0.1;
// Character NMS: overlap / narrower extent along the reading axis.
const REC_OVERLAP: f32 = 0.3;
// Upstream's default; bounds GPU memory per run.
const REC_MAX_BATCH: usize = 8;
// Detector boxes clip line-edge glyphs (「」, the last kana). Lines at
// least PAD_MIN_ASPECT heights wide and PAD_MIN_H px tall are read with
// PAD_X heights of context left and right; characters lying mostly (all
// but PAD_KEEP) outside the detected box are dropped again. Native-size
// pixel fonts (16 px glyphs), short boxes and vertical padding all read
// worse with it.
const PAD_X: f32 = 0.3;
const PAD_MIN_ASPECT: u32 = 5;
const PAD_MIN_H: u32 = 24;
const PAD_KEEP: f32 = 0.3;
// Lines wider than SPLIT_ASPECT heights would be shrunk below 32 px tall
// to fit 960 (and the 48 character slots): read them in windows
// SPLIT_WINDOW heights wide overlapping by SPLIT_OVERLAP heights,
// dropping characters cut by an inner window edge.
const SPLIT_ASPECT: f32 = 30.0;
const SPLIT_WINDOW: f32 = 24.0;
const SPLIT_OVERLAP: f32 = 2.0;
// Click-wait cursors and button glyphs at a line's ends read as kana: drop
// a first/last letter scoring below TRIM_SCORE that stands more than
// TRIM_GAP line heights apart from its neighbour.
const TRIM_SCORE: f32 = 0.7;
const TRIM_GAP: f32 = 0.25;

// Vertical recognizer: 32 wide, up to 480 tall, bottom-padded with black.
// It reads long inputs badly (24 output slots), so columns taller than
// VREC_SEGMENT (after scaling to width 32) are cut into segments that tall
// overlapping by VREC_OVERLAP; NMS merges the overlap.
const VREC_W: usize = 32;
const VREC_H: usize = 480;
const VREC_SEGMENT: f32 = 200.0;
const VREC_OVERLAP: f32 = 50.0;

// Scanline suppression: emulator / CRT filters darken every 2nd (3rd, 4th)
// row. When one row phase is DESCAN_RATIO times darker than the brightest
// over the frame, those rows are rebuilt from their neighbours.
const DESCAN_RATIO: f32 = 1.25;

// Skew retry: when the horizontal Japanese text (at least SKEW_MIN_CHARS
// characters) reads with a char-weighted confidence below SKEW_CONF,
// estimate the text skew within ±SKEW_MAX_DEG; at SKEW_MIN_DEG or more,
// OCR the deskewed frame and keep whichever reads more confidently.
const SKEW_CONF: f32 = 0.75;
const SKEW_MIN_CHARS: usize = 10;
const SKEW_MAX_DEG: f32 = 12.0;
const SKEW_COARSE_DEG: f32 = 1.0;
const SKEW_STEP_DEG: f32 = 0.5;
const SKEW_MIN_DEG: f32 = 1.0;
// The skew estimate works on a grey image at most this many px wide/tall.
const SKEW_WORK_PX: u32 = 960;
// Ink: darker than the local mean (box radius SKEW_BLUR) by SKEW_INK.
const SKEW_BLUR: usize = 8;
const SKEW_INK: f32 = 25.0;

// CPU sessions share the machine with a running game: few threads, no
// spin-waiting between ops.
const INTRA_THREADS: usize = 4;
// Arena cap for the CUDA EP; the LLM lives on the same GPU.
const GPU_MEM_LIMIT: usize = 1 << 30;

// Kanji compounds the recognizer reliably emits reversed (upstream list).
const SWAPPED_PAIRS: &[(&str, &str)] = &[
    ("儡傀", "傀儡"),
    ("談冗", "冗談"),
    ("汰淘", "淘汰"),
    ("沱滂", "滂沱"),
    ("攣痙", "痙攣"),
    ("酊酩", "酩酊"),
    ("麭麺", "麺麭"),
    ("哭慟", "慟哭"),
];

/// A session plus its reusable input buffer.
struct Stage {
    session: Session,
    // Input names (image tensor, orig_target_sizes), cached at load.
    inputs: [String; 2],
    buf: Vec<f32>,
    resampler: Resampler,
}

/// Detected line in source-image pixels. `low`: a borderline detection
/// (DET_LOW < score <= DET_CONF).
#[derive(Debug, Clone, Copy)]
struct Line {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    low: bool,
}

/// One horizontal recognizer input: columns x0..x0+w of line `line`'s rows.
/// Its characters (in image x) count only within `keep` (window edges
/// shared with a neighbouring window, ±inf otherwise) and, when the line
/// was padded, mostly within `margin` (the detected box).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Slot {
    line: usize,
    x0: u32,
    w: u32,
    keep: (f32, f32),
    margin: Option<(f32, f32)>,
}

/// Raw recognizer output for a batch: `k` candidates per slot.
struct RecOut {
    codes: Vec<u32>,
    boxes: Vec<f32>,
    scores: Vec<f32>,
    k: usize,
}

/// One recognized character, positioned along the reading axis in
/// source pixels relative to the line's start.
#[derive(Clone, Copy)]
struct Char {
    ch: char,
    lo: f32,
    hi: f32,
    score: f32,
}

/// The optional vertical recognizer, possibly on another device than the
/// rest (it falls back to CPU on its own).
struct VerticalRec {
    stage: Mutex<Stage>,
    fixed_batch: bool,
}

pub struct MeikiOcr {
    detector: Mutex<Stage>,
    recognizer: Mutex<Stage>,
    // Tategaki columns (see ocr::is_vertical_rect); None = they go through
    // the horizontal recognizer.
    vrecognizer: Option<VerticalRec>,
    // Set after the first failed vertical run (logged once).
    vertical_failed: AtomicBool,
    // Angle of the last deskew retry that read worse: the following frames
    // of the same scene would only repeat it.
    rejected_skew: Mutex<Option<f32>>,
    // CUDA: always run the recognizers at batch REC_MAX_BATCH (padding with
    // blank slots). With the CUDA EP, a run whose input shape differs from
    // the previous run's costs ~90 ms extra (measured on every switch, even
    // between shapes seen before), while batch 8 takes the same ~6 ms as
    // batch 1. CPU runs the exact batch: no switch cost, linear compute.
    fixed_batch: bool,
}

impl MeikiOcr {
    /// Load the models (CUDA EP when built with `cuda`, else / on failure
    /// CPU) and run warm-up inferences.
    pub fn new(cfg: &config::Ocr) -> Result<Self> {
        if cfg.det_model_path.is_empty() || cfg.rec_model_path.is_empty() {
            return Err(anyhow!(
                "meiki backend needs det_model_path + rec_model_path. \
                 Download via Settings → MeikiOCR preset, or set them manually."
            ));
        }
        let det_path = Path::new(&cfg.det_model_path);
        let rec_path = Path::new(&cfg.rec_model_path);
        for p in [det_path, rec_path] {
            if !p.exists() {
                return Err(anyhow!("missing {}", p.display()));
            }
        }
        // Optional: a missing vertical model only disables tategaki.
        let vrec_path = Some(Path::new(&cfg.rec_vertical_model_path))
            .filter(|p| !p.as_os_str().is_empty())
            .filter(|p| {
                let ok = p.exists();
                if !ok {
                    eprintln!(
                        "translate: ocr: vertical recognizer unavailable, vertical text disabled (missing {})",
                        p.display()
                    );
                }
                ok
            });
        let t0 = Instant::now();
        let mut ocr = None;
        if cfg!(feature = "cuda") {
            match Self::load(det_path, rec_path, true) {
                Ok(m) => ocr = Some(m),
                Err(e) => eprintln!(
                    "translate: ocr: CUDA EP unavailable, using CPU ({})",
                    short_reason(&e)
                ),
            }
        }
        let mut ocr = match ocr {
            Some(m) => m,
            None => Self::load(det_path, rec_path, false)?,
        };
        // Optional, so it never takes the rest down: its own CUDA → CPU
        // fallback, and on failure vertical text just goes through the
        // horizontal recognizer.
        if let Some(p) = vrec_path {
            ocr.vrecognizer = VerticalRec::load(p, ocr.fixed_batch);
        }
        let device = |cuda: bool| if cuda { "CUDA" } else { "CPU" };
        eprintln!(
            "translate: meiki ready on {}{} ({} ms incl. warm-up)",
            ocr.device().to_uppercase(),
            match &ocr.vrecognizer {
                Some(v) if v.fixed_batch == ocr.fixed_batch => ", vertical on".to_string(),
                Some(v) => format!(", vertical on {}", device(v.fixed_batch)),
                None => String::new(),
            },
            t0.elapsed().as_millis()
        );
        Ok(ocr)
    }

    /// Detector + horizontal recognizer on one device, warmed up.
    fn load(det_path: &Path, rec_path: &Path, cuda: bool) -> Result<Self> {
        let detector = Stage::open(det_path, cuda).context("load meiki det")?;
        let recognizer = Stage::open(rec_path, cuda).context("load meiki rec")?;
        let ocr = Self {
            detector: Mutex::new(detector),
            recognizer: Mutex::new(recognizer),
            vrecognizer: None,
            vertical_failed: AtomicBool::new(false),
            rejected_skew: Mutex::new(None),
            fixed_batch: cuda,
        };
        ocr.warm_up().context("meiki warm-up")?;
        Ok(ocr)
    }

    /// One dummy pass through each session so the first real capture
    /// doesn't pay for CUDA/cuDNN initialization, allocator growth and
    /// algorithm selection.
    fn warm_up(&self) -> Result<()> {
        let blank = RgbaImage::from_pixel(64, 64, image::Rgba([0, 0, 0, 255]));
        self.detect_lines(&blank)?;
        let wide = Line {
            x: 0,
            y: 0,
            w: 64,
            h: 32,
            low: false,
        };
        self.recognize_lines(&blank, &[wide])?;
        Ok(())
    }

    /// Detector boxes above DET_LOW, strongest first, without borderline
    /// boxes lying mostly inside a stronger one (the detector is NMS-free).
    fn detect_lines(&self, img: &RgbaImage) -> Result<Vec<Line>> {
        let (orig_w, orig_h) = img.dimensions();
        if orig_w == 0 || orig_h == 0 {
            return Ok(Vec::new());
        }
        // Letterbox: keep aspect, pad right/bottom. The model maps boxes
        // back through orig_target_sizes, so passing the unpadded canvas
        // size in source pixels yields boxes in source pixels.
        let scale = (DET_W as f32 / orig_w as f32).min(DET_H as f32 / orig_h as f32);
        let dw = ((orig_w as f32 * scale) as usize).clamp(1, DET_W);
        let dh = ((orig_h as f32 * scale) as usize).clamp(1, DET_H);
        let canvas = [
            (DET_W as f32 / scale).round() as i64,
            (DET_H as f32 / scale).round() as i64,
        ];

        let mut guard = self.detector.lock().unwrap();
        let st = &mut *guard;
        st.buf.resize(3 * DET_H * DET_W, 0.0);
        st.resampler.run(
            img,
            (0, 0, orig_w as usize, orig_h as usize),
            (dw, dh),
            &mut st.buf,
            (DET_W, DET_H),
        );
        let images = TensorRef::from_array_view(([1usize, 3, DET_H, DET_W], &st.buf[..]))?;
        let sizes = Tensor::from_array(([1usize, 2], vec![canvas[0], canvas[1]]))?;
        let out = st.session.run(ort::inputs![
            st.inputs[0].as_str() => images,
            st.inputs[1].as_str() => sizes,
        ])?;
        // Outputs: [labels, boxes, scores]. Single-class detector, ignore labels.
        let (shape, boxes) = out[1].try_extract_tensor::<f32>()?;
        if shape.len() != 3 || shape[2] != 4 {
            bail!("meiki det boxes shape {:?} unexpected", &shape[..]);
        }
        let (_, scores) = out[2].try_extract_tensor::<f32>()?;
        let n = (shape[1] as usize).min(scores.len());
        let (fw, fh) = (orig_w as f32, orig_h as f32);
        let mut found: Vec<(f32, Line)> = Vec::new();
        for i in 0..n {
            if scores[i] <= DET_LOW {
                continue;
            }
            let b = &boxes[i * 4..i * 4 + 4];
            let x1 = b[0].clamp(0.0, fw).floor() as u32;
            let y1 = b[1].clamp(0.0, fh).floor() as u32;
            let x2 = b[2].clamp(0.0, fw).ceil() as u32;
            let y2 = b[3].clamp(0.0, fh).ceil() as u32;
            if x2 <= x1 || y2 <= y1 {
                continue;
            }
            let line = Line {
                x: x1,
                y: y1,
                w: x2 - x1,
                h: y2 - y1,
                low: scores[i] <= DET_CONF,
            };
            found.push((scores[i], line));
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut lines: Vec<Line> = Vec::with_capacity(found.len());
        for (_, l) in found {
            if l.low && lines.iter().any(|k| 2 * overlap_area(k, &l) > l.w as u64 * l.h as u64) {
                continue;
            }
            lines.push(l);
        }
        Ok(lines)
    }

    /// Recognize horizontal lines (see plan_slots), REC_MAX_BATCH recognizer
    /// inputs per inference. Returns (text, mean char confidence) per line,
    /// in input order.
    fn recognize_lines(&self, img: &RgbaImage, lines: &[Line]) -> Result<Vec<(String, f32)>> {
        let mut slots = Vec::new();
        for (i, l) in lines.iter().enumerate() {
            plan_slots(i, l, img.width(), &mut slots);
        }
        let mut chars: Vec<Vec<Char>> = vec![Vec::new(); lines.len()];
        let slot_len = 3 * REC_H * REC_W;
        let mut guard = self.recognizer.lock().unwrap();
        let st = &mut *guard;
        for chunk in slots.chunks(REC_MAX_BATCH) {
            let n = chunk.len();
            let batch = if self.fixed_batch { REC_MAX_BATCH } else { n };
            st.buf.resize(batch * slot_len, 0.0);
            let mut eff_w = Vec::with_capacity(n);
            for (i, s) in chunk.iter().enumerate() {
                let l = &lines[s.line];
                // Height 32 keeping aspect; if that's wider than 960, shrink
                // to fit (upstream rounding).
                let mut new_h = REC_H;
                let mut new_w = ((s.w as f32 * REC_H as f32 / l.h as f32).round() as usize).max(1);
                if new_w > REC_W {
                    new_h = ((REC_H as f32 * REC_W as f32 / new_w as f32).round() as usize).max(1);
                    new_w = REC_W;
                }
                st.resampler.run(
                    img,
                    (s.x0 as usize, l.y as usize, s.w as usize, l.h as usize),
                    (new_w, new_h),
                    &mut st.buf[i * slot_len..(i + 1) * slot_len],
                    (REC_W, REC_H),
                );
                eff_w.push(new_w as f32);
            }
            let out = run_recognizer(st, n, batch, (REC_W, REC_H))?;
            let mut got = Vec::new();
            for (i, s) in chunk.iter().enumerate() {
                got.clear();
                out.collect(i, 0, eff_w[i], s.w as f32, s.x0 as f32, &mut got);
                chars[s.line].extend(got.iter().filter(|c| s.keeps(c)));
            }
        }
        Ok(chars
            .into_iter()
            .zip(lines)
            .map(|(c, l)| finish_line(c, Some(l.h as f32)))
            .collect())
    }

    /// Detection + recognition of one frame; boxes in reading order.
    fn run_frame(&self, img: &RgbaImage) -> Result<Vec<OcrBox>> {
        let lines = self.detect_lines(img)?;
        // Tategaki columns go to the vertical model when there is one.
        let (vert, horiz): (Vec<Line>, Vec<Line>) = lines
            .into_iter()
            .partition(|l| self.vrecognizer.is_some() && ocr::is_vertical_rect(l.w, l.h));
        let horizontal = || self.recognize_lines(img, &horiz);
        let vertical = || match &self.vrecognizer {
            Some(vrec) if !vert.is_empty() => vrec.recognize(img, &vert),
            _ => Ok(Vec::new()),
        };
        // When either runs on the GPU the two recognizers overlap (separate
        // sessions and streams); both on the CPU would only fight over cores.
        let any_gpu = self.fixed_batch || self.vrecognizer.as_ref().is_some_and(|v| v.fixed_batch);
        let (h_texts, v_texts) = if any_gpu && !horiz.is_empty() && !vert.is_empty() {
            std::thread::scope(|s| {
                let v = s.spawn(vertical);
                let h = horizontal();
                (
                    h,
                    v.join()
                        .unwrap_or_else(|_| Err(anyhow!("vertical recognizer panicked"))),
                )
            })
        } else {
            (horizontal(), vertical())
        };
        let mut texts = h_texts?;
        match v_texts {
            Ok(v) => texts.extend(v),
            Err(_) => {
                // Don't lose the frame: read the columns horizontally.
                if !self.vertical_failed.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "translate: ocr: vertical recognizer failed on {} columns, using the horizontal one",
                        vert.len()
                    );
                }
                texts.extend(self.recognize_lines(img, &vert)?);
            }
        }
        let boxes = horiz
            .iter()
            .chain(&vert)
            .zip(texts)
            .filter(|(l, (text, conf))| {
                !text.trim().is_empty()
                    && (!l.low || (*conf >= LOW_DET_MIN_CONF && ocr::has_japanese(text)))
            })
            .map(|(l, (text, conf))| OcrBox {
                x: l.x,
                y: l.y,
                w: l.w,
                h: l.h,
                text,
                confidence: conf,
            })
            .collect();
        Ok(reading_order(ocr::drop_ruby(boxes)))
    }

    /// OCR `img` deskewed by `angle` degrees (see rotate) when that reads
    /// more confidently than `boxes`; boxes mapped back to `img`.
    fn deskewed(&self, img: &RgbaImage, angle: f32, boxes: Vec<OcrBox>) -> Result<Vec<OcrBox>> {
        let rotated = rotate(img, angle);
        let retry = self.run_frame(&rotated)?;
        let better = jp_confidence(&retry).0 > jp_confidence(&boxes).0;
        *self.rejected_skew.lock().unwrap() = (!better).then_some(angle);
        if !better {
            return Ok(boxes);
        }
        let (w, h) = img.dimensions();
        let mapped = retry
            .into_iter()
            .map(|b| {
                let (x1, y1, x2, y2) = unrotate_rect(&b, angle, w, h);
                OcrBox {
                    x: x1,
                    y: y1,
                    w: (x2 - x1).max(1),
                    h: (y2 - y1).max(1),
                    ..b
                }
            })
            .collect();
        Ok(reading_order(mapped))
    }
}

impl VerticalRec {
    /// Load and warm up, on CUDA first when `cuda`, else / then on CPU.
    /// None (logged) when it can't be used at all.
    fn load(path: &Path, cuda: bool) -> Option<Self> {
        let devices: &[bool] = if cuda { &[true, false] } else { &[false] };
        let mut err = None;
        for &cuda in devices {
            let attempt = Stage::open(path, cuda).and_then(|stage| {
                let v = Self {
                    stage: Mutex::new(stage),
                    fixed_batch: cuda,
                };
                let blank = RgbaImage::from_pixel(32, 64, image::Rgba([0, 0, 0, 255]));
                let tall = Line {
                    x: 0,
                    y: 0,
                    w: 32,
                    h: 64,
                    low: false,
                };
                v.recognize(&blank, &[tall])?;
                Ok(v)
            });
            match attempt {
                Ok(v) => return Some(v),
                Err(e) => err = Some(e),
            }
        }
        if let Some(e) = err {
            eprintln!(
                "translate: ocr: vertical recognizer unavailable, vertical text disabled ({})",
                short_reason(&e)
            );
        }
        None
    }

    /// Recognize tategaki columns with the vertical model. Long columns are
    /// split into overlapping segments; all segments are batched together
    /// (REC_MAX_BATCH per inference). Returns (text, confidence) per line.
    fn recognize(&self, img: &RgbaImage, lines: &[Line]) -> Result<Vec<(String, f32)>> {
        struct Segment {
            line: usize,
            // Rows y0..y0+h of the line, in source px relative to its top.
            y0: u32,
            h: u32,
            // Content height in model px (the rest of the 480 is padding).
            eff_h: usize,
        }
        let mut segs: Vec<Segment> = Vec::new();
        for (i, l) in lines.iter().enumerate() {
            // Width to 32 keeping aspect (upstream segmentation).
            let scale = VREC_W as f32 / l.w as f32;
            let h = l.h as f32;
            let (starts, seg_len, max_h) = if h * scale > VREC_SEGMENT {
                let seg_len = VREC_SEGMENT / scale;
                let stride = (VREC_SEGMENT - VREC_OVERLAP) / scale;
                let mut starts = Vec::new();
                let mut cur = 0.0;
                while cur + seg_len < h {
                    starts.push(cur);
                    cur += stride;
                }
                let last = h - seg_len;
                if starts.last().is_none_or(|&s| last > s + 1.0) {
                    starts.push(last);
                }
                (starts, seg_len, VREC_SEGMENT as usize)
            } else {
                (vec![0.0], h, VREC_H)
            };
            for s in starts {
                let y0 = s.round() as u32;
                let y1 = ((s + seg_len).round() as u32).min(l.h);
                if y1 <= y0 {
                    continue;
                }
                let eff_h = (((y1 - y0) as f32 * scale).round() as usize).clamp(1, max_h);
                segs.push(Segment {
                    line: i,
                    y0,
                    h: y1 - y0,
                    eff_h,
                });
            }
        }

        let mut chars: Vec<Vec<Char>> = vec![Vec::new(); lines.len()];
        let slot = 3 * VREC_H * VREC_W;
        let mut guard = self.stage.lock().unwrap();
        let st = &mut *guard;
        for chunk in segs.chunks(REC_MAX_BATCH) {
            let n = chunk.len();
            let batch = if self.fixed_batch { REC_MAX_BATCH } else { n };
            st.buf.resize(batch * slot, 0.0);
            for (i, s) in chunk.iter().enumerate() {
                let l = &lines[s.line];
                st.resampler.run(
                    img,
                    (
                        l.x as usize,
                        (l.y + s.y0) as usize,
                        l.w as usize,
                        s.h as usize,
                    ),
                    (VREC_W, s.eff_h),
                    &mut st.buf[i * slot..(i + 1) * slot],
                    (VREC_W, VREC_H),
                );
            }
            let out = run_recognizer(st, n, batch, (VREC_W, VREC_H))?;
            for (i, s) in chunk.iter().enumerate() {
                let (eff, len, off) = (s.eff_h as f32, s.h as f32, s.y0 as f32);
                out.collect(i, 1, eff, len, off, &mut chars[s.line]);
            }
        }
        Ok(chars.into_iter().map(|c| finish_line(c, None)).collect())
    }
}

impl Ocr for MeikiOcr {
    fn run(&self, img: &RgbaImage) -> Result<Vec<OcrBox>> {
        let descanned = descan(img);
        let img = descanned.as_ref().unwrap_or(img);
        let boxes = self.run_frame(img)?;
        // Only frames that read badly pay for the skew estimate, and only
        // a real skew for the second pass.
        let (conf, chars) = jp_confidence(&boxes);
        if chars < SKEW_MIN_CHARS || conf >= SKEW_CONF {
            return Ok(boxes);
        }
        let angle = estimate_skew(img);
        if angle.abs() < SKEW_MIN_DEG || *self.rejected_skew.lock().unwrap() == Some(angle) {
            return Ok(boxes);
        }
        self.deskewed(img, angle, boxes)
    }

    fn device(&self) -> &'static str {
        if self.fixed_batch { "cuda" } else { "cpu" }
    }
}

impl Stage {
    fn open(path: &Path, cuda: bool) -> Result<Self> {
        let session = build_session(path, cuda)?;
        let names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        if names.len() < 2 {
            bail!("meiki model expected 2 inputs, got {}", names.len());
        }
        Ok(Self {
            session,
            inputs: [names[0].clone(), names[1].clone()],
            buf: Vec::new(),
            resampler: Resampler::default(),
        })
    }
}

/// Run a recognizer on the first `n` slots of `st.buf` (each `size` =
/// (w, h)), padded with blank slots up to `batch`.
fn run_recognizer(st: &mut Stage, n: usize, batch: usize, size: (usize, usize)) -> Result<RecOut> {
    let (w, h) = size;
    let slot = 3 * w * h;
    // Padding slots: black images, outputs ignored.
    st.buf[n * slot..batch * slot].fill(0.0);
    let images = TensorRef::from_array_view(([batch, 3, h, w], &st.buf[..batch * slot]))?;
    let sizes = Tensor::from_array(([1usize, 2], vec![w as i64, h as i64]))?;
    let out = st.session.run(ort::inputs![
        st.inputs[0].as_str() => images,
        st.inputs[1].as_str() => sizes,
    ])?;
    // Labels are i32 in the published export; fall back to i64.
    let codes: Vec<u32> = match out[0].try_extract_tensor::<i32>() {
        Ok((_, c)) => c.iter().map(|&v| v as u32).collect(),
        Err(_) => out[0]
            .try_extract_tensor::<i64>()?
            .1
            .iter()
            .map(|&v| v as u32)
            .collect(),
    };
    let (shape, boxes) = out[1].try_extract_tensor::<f32>()?;
    let (_, scores) = out[2].try_extract_tensor::<f32>()?;
    if shape.len() != 3 || shape[2] != 4 || (shape[0] as usize) < n {
        bail!("meiki rec boxes shape {:?} unexpected", &shape[..]);
    }
    let k = shape[1] as usize;
    if codes.len() < n * k || scores.len() < n * k || boxes.len() < n * k * 4 {
        bail!("meiki rec output sizes unexpected");
    }
    Ok(RecOut {
        codes,
        boxes: boxes.to_vec(),
        scores: scores.to_vec(),
        k,
    })
}

impl RecOut {
    /// Append slot `i`'s characters to `out`. `axis` is the reading axis
    /// (0 = x, 1 = y); `eff` the real (unpadded) content length along it in
    /// model px, `len` the same span in source px, starting `offset` px into
    /// the line.
    fn collect(&self, i: usize, axis: usize, eff: f32, len: f32, offset: f32, out: &mut Vec<Char>) {
        let k = self.k;
        collect_chars(
            &self.codes[i * k..(i + 1) * k],
            &self.boxes[i * k * 4..(i + 1) * k * 4],
            &self.scores[i * k..(i + 1) * k],
            axis,
            eff,
            len,
            offset,
            out,
        );
    }
}

/// First line of an error, without ORT's "<src>:<line> <fn>
/// [ONNXRuntimeError] : 1 : FAIL :" prefix.
pub(crate) fn short_reason(e: &anyhow::Error) -> String {
    let full = format!("{e:#}");
    let line = full.lines().next().unwrap_or("");
    line.rsplit(" : ").next().unwrap_or(line).to_string()
}

fn build_session(path: &Path, cuda: bool) -> Result<Session> {
    let ort_err = |e: ort::Error<SessionBuilder>| anyhow!(ort::Error::<()>::from(e));
    let mut b = Session::builder()?
        .with_intra_threads(INTRA_THREADS)
        .map_err(ort_err)?
        .with_inter_threads(1)
        .map_err(ort_err)?
        .with_intra_op_spinning(false)
        .map_err(ort_err)?
        .with_inter_op_spinning(false)
        .map_err(ort_err)?;
    if cuda {
        let cuda_ep = ep::CUDA::default()
            .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic)
            .with_memory_limit(GPU_MEM_LIMIT)
            .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
            .build()
            .error_on_failure();
        // ORT dlopens libonnxruntime_providers_{shared,cuda}.so from the
        // directory of absolute(argv[0]). main() re-execs with an absolute
        // argv[0], so that's the binary's own directory, where install.sh
        // puts them.
        b = b.with_execution_providers([cuda_ep]).map_err(ort_err)?;
    }
    b.commit_from_file(path)
        .with_context(|| format!("load {}", path.display()))
}

/// Reading order. Horizontal boxes form rows (vertical centers within half
/// a line height of the row's mean), read left to right. Tategaki columns
/// whose vertical extents overlap by half the shorter one form a band, read
/// right to left. Rows and bands go top to bottom: a row by its center, a
/// band by the center of its first character row.
fn reading_order(boxes: Vec<OcrBox>) -> Vec<OcrBox> {
    let (vert, mut horiz): (Vec<OcrBox>, Vec<OcrBox>) =
        boxes.into_iter().partition(ocr::is_vertical);
    let mut groups: Vec<(f32, Vec<OcrBox>)> = Vec::new();

    let cy = |b: &OcrBox| b.y as f32 + b.h as f32 / 2.0;
    horiz.sort_by(|a, b| cy(a).total_cmp(&cy(b)));
    let mut rows: Vec<Vec<OcrBox>> = Vec::new();
    for b in horiz {
        if let Some(row) = rows.last_mut() {
            let k = row.len() as f32;
            let row_cy = row.iter().map(cy).sum::<f32>() / k;
            let row_h = row.iter().map(|r| r.h as f32).sum::<f32>() / k;
            if (cy(&b) - row_cy).abs() <= 0.5 * row_h.min(b.h as f32) {
                row.push(b);
                continue;
            }
        }
        rows.push(vec![b]);
    }
    for mut row in rows {
        let key = row.iter().map(cy).sum::<f32>() / row.len() as f32;
        row.sort_by_key(|b| b.x);
        groups.push((key, row));
    }

    let mut bands: Vec<Vec<OcrBox>> = Vec::new();
    for c in vert {
        let joins = bands.iter_mut().find(|band| {
            let top = band.iter().map(|b| b.y).min().unwrap_or(0);
            let bottom = band.iter().map(|b| b.y + b.h).max().unwrap_or(0);
            let overlap = (c.y + c.h).min(bottom).saturating_sub(c.y.max(top));
            overlap as f32 >= 0.5 * c.h.min(bottom - top) as f32
        });
        match joins {
            Some(band) => band.push(c),
            None => bands.push(vec![c]),
        }
    }
    for mut band in bands {
        band.sort_by_key(|b| std::cmp::Reverse(b.x + b.w));
        let top = band.iter().map(|b| b.y).min().unwrap_or(0) as f32;
        let mut widths: Vec<u32> = band.iter().map(|b| b.w).collect();
        widths.sort_unstable();
        groups.push((top + widths[widths.len() / 2] as f32 / 2.0, band));
    }

    groups.sort_by(|a, b| a.0.total_cmp(&b.0));
    groups.into_iter().flat_map(|(_, g)| g).collect()
}

/// Char-weighted mean confidence of the horizontal boxes holding Japanese,
/// and their character count.
fn jp_confidence(boxes: &[OcrBox]) -> (f32, usize) {
    let (mut sum, mut n) = (0.0, 0);
    for b in boxes.iter().filter(|b| !ocr::is_vertical(b) && ocr::has_japanese(&b.text)) {
        let k = b.text.chars().count();
        sum += b.confidence * k as f32;
        n += k;
    }
    (sum / n.max(1) as f32, n)
}

/// Scanline suppression (see DESCAN_RATIO): None when the frame has no
/// scanlines, else a copy whose dark rows are the per-pixel max of the
/// nearest normal rows above and below.
pub(crate) fn descan(img: &RgbaImage) -> Option<RgbaImage> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if h < 16 || w == 0 {
        return None;
    }
    let src = img.as_raw();
    let stride = w * 4;
    // Mean brightness per row. Every pixel: sampling columns aliases with
    // dithered backgrounds into fake scanlines.
    let rows: Vec<f32> = src
        .chunks_exact(stride)
        .map(|row| {
            let sum: u32 = row.chunks_exact(4).map(|p| p[0] as u32 + p[1] as u32 + p[2] as u32).sum();
            sum as f32 / (3 * w) as f32
        })
        .collect();
    for period in 2..=4 {
        let means: Vec<f32> = (0..period)
            .map(|k| {
                let phase: Vec<f32> = rows.iter().skip(k).step_by(period).copied().collect();
                phase.iter().sum::<f32>() / phase.len().max(1) as f32
            })
            .collect();
        let bright = means.iter().copied().fold(0.0, f32::max);
        let dark: Vec<bool> = means.iter().map(|&m| m * DESCAN_RATIO <= bright).collect();
        let n_dark = dark.iter().filter(|&&d| d).count();
        if n_dark == 0 || n_dark == period || !whole_rows_dark(img, period, &dark) {
            continue;
        }
        let mut out = img.clone();
        let dst: &mut [u8] = &mut out;
        for y in (0..h).filter(|y| dark[y % period]) {
            let up = (0..y).rev().find(|r| !dark[r % period]);
            let down = (y + 1..h).find(|r| !dark[r % period]);
            let row = &mut dst[y * stride..(y + 1) * stride];
            match (up, down) {
                (Some(a), Some(b)) => {
                    let (a, b) = (&src[a * stride..(a + 1) * stride], &src[b * stride..(b + 1) * stride]);
                    for ((d, &p), &q) in row.iter_mut().zip(a).zip(b) {
                        *d = p.max(q);
                    }
                }
                (Some(a), None) | (None, Some(a)) => {
                    row.copy_from_slice(&src[a * stride..(a + 1) * stride]);
                }
                (None, None) => {}
            }
        }
        return Some(out);
    }
    None
}

/// True when the `dark` row phases are darker (DESCAN_RATIO) in at least
/// 90% of the columns and the other rows don't alternate between lit and
/// dark columns, as with real scanlines. A translucent window's dithered
/// mesh also has dark rows on average, but must stay as it is.
fn whole_rows_dark(img: &RgbaImage, period: usize, dark: &[bool]) -> bool {
    let w = img.width() as usize;
    let (mut dark_cols, mut bright_cols) = (vec![0u32; w], vec![0u32; w]);
    let (mut n_dark, mut n_bright) = (0u32, 0u32);
    for (y, row) in img.as_raw().chunks_exact(w * 4).enumerate() {
        let cols = if dark[y % period] {
            n_dark += 1;
            &mut dark_cols
        } else {
            n_bright += 1;
            &mut bright_cols
        };
        for (c, p) in cols.iter_mut().zip(row.chunks_exact(4)) {
            *c += p[0] as u32 + p[1] as u32 + p[2] as u32;
        }
    }
    // A mesh's normal rows alternate between lit and dark columns.
    let phase = |k: usize| bright_cols.iter().skip(k).step_by(2).map(|&c| c as f32).sum::<f32>();
    let (even, odd) = (phase(0), phase(1));
    if even.max(odd) >= DESCAN_RATIO * even.min(odd) {
        return false;
    }
    let (n_dark, n_bright) = (3.0 * n_dark.max(1) as f32, 3.0 * n_bright.max(1) as f32);
    let whole = dark_cols
        .iter()
        .zip(&bright_cols)
        .filter(|&(&d, &b)| {
            let (d, b) = (d as f32 / n_dark, b as f32 / n_bright);
            d * DESCAN_RATIO <= b || b < 8.0
        })
        .count();
    whole * 10 >= w * 9
}

/// Text skew in degrees: the counter-clockwise `rotate` angle that levels
/// the lines. Ink (darker than its surroundings) of a grey copy at most
/// SKEW_WORK_PX wide is projected onto rows for each candidate angle; level
/// lines give the sharpest profile (largest sum of squared row-to-row
/// differences).
fn estimate_skew(img: &RgbaImage) -> f32 {
    let f = img.width().max(img.height()).div_ceil(SKEW_WORK_PX).max(2) as usize;
    let (w, h) = (img.width() as usize / f, img.height() as usize / f);
    if w < 16 || h < 16 {
        return 0.0;
    }
    // Grey, box-averaged f×f.
    let src = img.as_raw();
    let stride = img.width() as usize * 4;
    let mut grey = vec![0f32; w * h];
    for (y, out) in grey.chunks_exact_mut(w).enumerate() {
        for sy in y * f..(y + 1) * f {
            let row = &src[sy * stride..];
            for (x, o) in out.iter_mut().enumerate() {
                for p in row[x * f * 4..(x + 1) * f * 4].chunks_exact(4) {
                    *o += p[0] as f32 + p[1] as f32 + p[2] as f32;
                }
            }
        }
    }
    let norm = 1.0 / (3 * f * f) as f32;
    grey.iter_mut().for_each(|v| *v *= norm);
    // Local mean via an integral image (window clipped at the borders).
    let mut integral = vec![0f64; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut run = 0f64;
        for x in 0..w {
            run += grey[y * w + x] as f64;
            integral[(y + 1) * (w + 1) + x + 1] = integral[y * (w + 1) + x + 1] + run;
        }
    }
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let mut ink: Vec<(f32, f32)> = Vec::new();
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(SKEW_BLUR), (y + SKEW_BLUR + 1).min(h));
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(SKEW_BLUR), (x + SKEW_BLUR + 1).min(w));
            let sum = integral[y1 * (w + 1) + x1] - integral[y0 * (w + 1) + x1]
                - integral[y1 * (w + 1) + x0]
                + integral[y0 * (w + 1) + x0];
            let mean = sum / ((y1 - y0) * (x1 - x0)) as f64;
            if mean as f32 - grey[y * w + x] > SKEW_INK {
                ink.push((x as f32 + 0.5 - cx, y as f32 + 0.5 - cy));
            }
        }
    }
    if ink.is_empty() {
        return 0.0;
    }
    let mut profile = vec![0u32; h];
    let mut sharpness = |angle: f32| -> f64 {
        let (s, c) = angle.to_radians().sin_cos();
        profile.fill(0);
        for &(dx, dy) in &ink {
            // Row of this ink pixel once the image is rotated by `angle`.
            let r = cy - s * dx + c * dy;
            if r >= 0.0 && (r as usize) < h {
                profile[r as usize] += 1;
            }
        }
        profile.windows(2).map(|p| (p[1] as f64 - p[0] as f64).powi(2)).sum()
    };
    // Coarse pass, then the half steps around its best angle.
    let mut best = (f64::MIN, 0.0);
    let steps = (SKEW_MAX_DEG / SKEW_COARSE_DEG).round() as i32;
    for i in -steps..=steps {
        let angle = i as f32 * SKEW_COARSE_DEG;
        let score = sharpness(angle);
        if score > best.0 {
            best = (score, angle);
        }
    }
    let coarse = best.1;
    for angle in [coarse - SKEW_STEP_DEG, coarse + SKEW_STEP_DEG] {
        if angle.abs() <= SKEW_MAX_DEG {
            let score = sharpness(angle);
            if score > best.0 {
                best = (score, angle);
            }
        }
    }
    best.1
}

/// Source position in `rotate`'s input of the point (x, y) of its output
/// (`angle` degrees counter-clockwise about the center of a w×h image).
fn rotate_source(x: f32, y: f32, angle: f32, w: u32, h: u32) -> (f32, f32) {
    let (s, c) = angle.to_radians().sin_cos();
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let (dx, dy) = (x - cx, y - cy);
    (c * dx - s * dy + cx, s * dx + c * dy + cy)
}

/// `img` rotated `angle` degrees counter-clockwise about its center, same
/// size, bilinear, black outside.
fn rotate(img: &RgbaImage, angle: f32) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut out = RgbaImage::from_pixel(w, h, image::Rgba([0, 0, 0, 255]));
    let src = img.as_raw();
    let stride = w as usize * 4;
    let (last_x, last_y) = (w as usize - 1, h as usize - 1);
    let (s, c) = angle.to_radians().sin_cos();
    for (y, row) in out.chunks_exact_mut(stride).enumerate() {
        // Sample position of each pixel center (see rotate_source), minus
        // half a pixel for the bilinear grid; it steps by (c, s) along x.
        let (mut fx, mut fy) = rotate_source(0.5, y as f32 + 0.5, angle, w, h);
        fx -= 0.5;
        fy -= 0.5;
        for px in row.chunks_exact_mut(4) {
            if fx >= 0.0 && fy >= 0.0 && fx <= last_x as f32 && fy <= last_y as f32 {
                let (x0, y0) = (fx as usize, fy as usize);
                // 8-bit fixed-point weights summing to 1 << 16.
                let tx = ((fx - x0 as f32) * 256.0) as u32;
                let ty = ((fy - y0 as f32) * 256.0) as u32;
                let top = y0 * stride + x0 * 4;
                let right = if x0 < last_x { 4 } else { 0 };
                let down = if y0 < last_y { stride } else { 0 };
                let (a, b) = (&src[top..top + 4], &src[top + right..top + right + 4]);
                let (c0, d) = (&src[top + down..top + down + 4], &src[top + down + right..top + down + right + 4]);
                let (w00, w10) = ((256 - tx) * (256 - ty), tx * (256 - ty));
                let (w01, w11) = ((256 - tx) * ty, tx * ty);
                for ch in 0..4 {
                    let v = a[ch] as u32 * w00 + b[ch] as u32 * w10 + c0[ch] as u32 * w01 + d[ch] as u32 * w11;
                    px[ch] = ((v + (1 << 15)) >> 16) as u8;
                }
            }
            fx += c;
            fy += s;
        }
    }
    out
}

/// Bounding rect (x1, y1, x2, y2) in a w×h image of box `b` found in that
/// image rotated by `angle` (see rotate).
fn unrotate_rect(b: &OcrBox, angle: f32, w: u32, h: u32) -> (u32, u32, u32, u32) {
    let (bx1, by1) = (b.x as f32, b.y as f32);
    let (bx2, by2) = ((b.x + b.w) as f32, (b.y + b.h) as f32);
    let corners = [(bx1, by1), (bx2, by1), (bx1, by2), (bx2, by2)]
        .map(|(x, y)| rotate_source(x, y, angle, w, h));
    let fold = |f: fn(f32, f32) -> f32, init: f32, get: fn(&(f32, f32)) -> f32| {
        corners.iter().map(get).fold(init, f)
    };
    let x1 = fold(f32::min, f32::MAX, |p| p.0).floor().clamp(0.0, w as f32) as u32;
    let y1 = fold(f32::min, f32::MAX, |p| p.1).floor().clamp(0.0, h as f32) as u32;
    let x2 = fold(f32::max, f32::MIN, |p| p.0).ceil().clamp(0.0, w as f32) as u32;
    let y2 = fold(f32::max, f32::MIN, |p| p.1).ceil().clamp(0.0, h as f32) as u32;
    (x1, y1, x2.max(x1), y2.max(y1))
}

/// Append one recognizer output row's characters to `out` (see
/// RecOut::collect for the geometry arguments).
#[allow(clippy::too_many_arguments)]
fn collect_chars(
    codes: &[u32],
    boxes: &[f32],
    scores: &[f32],
    axis: usize,
    eff: f32,
    len: f32,
    offset: f32,
    out: &mut Vec<Char>,
) {
    for (i, (&cp, &score)) in codes.iter().zip(scores).enumerate() {
        if score < REC_CONF || cp == 0 {
            continue;
        }
        let Some(ch) = char::from_u32(cp) else {
            continue;
        };
        let (r1, r2) = (boxes[i * 4 + axis], boxes[i * 4 + 2 + axis]);
        // Characters starting in the black padding are hallucinated.
        if r1 >= eff || r2 < r1 {
            continue;
        }
        let r2 = r2.min(eff);
        out.push(Char {
            ch,
            lo: offset + r1 / eff * len,
            hi: offset + r2 / eff * len,
            score,
        });
    }
}

/// The recognizer inputs for horizontal line `l` (index `line`) of an
/// image `img_w` wide: the line, padded left and right by PAD_X heights
/// when it's at least PAD_MIN_ASPECT heights wide and PAD_MIN_H tall, and
/// cut into overlapping windows when wider than SPLIT_ASPECT heights.
fn plan_slots(line: usize, l: &Line, img_w: u32, out: &mut Vec<Slot>) {
    let h = l.h.max(1);
    let (x1, x2, margin) = if l.w >= PAD_MIN_ASPECT * h && h >= PAD_MIN_H {
        let pad = (PAD_X * h as f32).round() as u32;
        let margin = (l.x as f32, (l.x + l.w) as f32);
        (l.x.saturating_sub(pad), (l.x + l.w + pad).min(img_w), Some(margin))
    } else {
        (l.x, l.x + l.w, None)
    };
    let all = (f32::NEG_INFINITY, f32::INFINITY);
    if ((x2 - x1) as f32) <= SPLIT_ASPECT * h as f32 {
        out.push(Slot {
            line,
            x0: x1,
            w: x2 - x1,
            keep: all,
            margin,
        });
        return;
    }
    let seg = (SPLIT_WINDOW * h as f32) as u32;
    let stride = seg - (SPLIT_OVERLAP * h as f32) as u32;
    let mut starts = Vec::new();
    let mut cur = x1;
    while cur + seg < x2 {
        starts.push(cur);
        cur += stride;
    }
    starts.push(x1.max(x2 - seg));
    let half = 0.5 * h as f32;
    for s in starts {
        let end = (s + seg).min(x2);
        // A character cut by a window edge inside the line is re-read whole
        // by the neighbouring window.
        let lo = if s == x1 { all.0 } else { s as f32 + half };
        let hi = if end >= x2 { all.1 } else { end as f32 - half };
        out.push(Slot {
            line,
            x0: s,
            w: end - s,
            keep: (lo, hi),
            margin,
        });
    }
}

impl Slot {
    fn keeps(&self, c: &Char) -> bool {
        let inside = |(lo, hi): (f32, f32)| c.hi.min(hi) - c.lo.max(lo) >= PAD_KEEP * (c.hi - c.lo);
        c.lo > self.keep.0 && c.hi < self.keep.1 && self.margin.is_none_or(inside)
    }
}

fn overlap_area(a: &Line, b: &Line) -> u64 {
    let w = (a.x + a.w).min(b.x + b.w).saturating_sub(a.x.max(b.x));
    let h = (a.y + a.h).min(b.y + b.h).saturating_sub(a.y.max(b.y));
    w as u64 * h as u64
}

/// Click-wait cursors / button icons pass as letters; punctuation, digits
/// and the long-vowel mark at a line's ends are real.
fn trimmable(c: char) -> bool {
    c.is_alphabetic() && !matches!(c, 'ー' | 'ｰ')
}

/// The voiced kana for an unvoiced one (か → が), if any.
fn voiced(c: char) -> Option<char> {
    const PLAIN: &str = "かきくけこさしすせそたちつてとはひふへほカキクケコサシスセソタチツテトハヒフヘホウ";
    const VOICED: &str = "がぎぐげござじずぜぞだぢづでどばびぶべぼガギグゲゴザジズゼゾダヂヅデドバビブベボヴ";
    PLAIN.chars().position(|p| p == c).and_then(|i| VOICED.chars().nth(i))
}

/// NMS + ordering: most confident first, drop a candidate overlapping a
/// kept one by more than REC_OVERLAP of the narrower of the two, then read
/// along the axis. `trim_h`: the line height of horizontal text, whose
/// end icons get trimmed. A U+FFFD the recognizer emits for a detached
/// dakuten voices the kana before it. Returns (text, mean char confidence).
fn finish_line(mut cands: Vec<Char>, trim_h: Option<f32>) -> (String, f32) {
    cands.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Char> = Vec::with_capacity(cands.len());
    for c in cands {
        let clashes = kept.iter().any(|k| {
            if c.lo >= k.hi || k.lo >= c.hi {
                return false;
            }
            let inter = c.hi.min(k.hi) - c.lo.max(k.lo);
            let narrower = (c.hi - c.lo).min(k.hi - k.lo) + 1e-6;
            inter / narrower > REC_OVERLAP
        });
        if !clashes {
            kept.push(c);
        }
    }
    kept.sort_by(|a, b| a.lo.total_cmp(&b.lo));
    if let Some(h) = trim_h
        && kept.len() >= 3
    {
        let icon = |c: &Char, gap: f32| c.score < TRIM_SCORE && gap > TRIM_GAP * h && trimmable(c.ch);
        let n = kept.len();
        if icon(&kept[n - 1], kept[n - 1].lo - kept[n - 2].hi) {
            kept.pop();
        }
        if icon(&kept[0], kept[1].lo - kept[0].hi) {
            kept.remove(0);
        }
    }
    let mut voiced_kept: Vec<Char> = Vec::with_capacity(kept.len());
    for c in kept {
        if c.ch != '\u{FFFD}' {
            voiced_kept.push(c);
        } else if let Some(prev) = voiced_kept.last_mut()
            && let Some(v) = voiced(prev.ch)
        {
            prev.ch = v;
        }
    }
    let kept = voiced_kept;

    let mut text: String = kept.iter().map(|c| c.ch).collect();
    for (wrong, right) in SWAPPED_PAIRS {
        if text.contains(wrong) {
            text = text.replace(wrong, right);
        }
    }
    let conf = if kept.is_empty() {
        0.0
    } else {
        kept.iter().map(|c| c.score).sum::<f32>() / kept.len() as f32
    };
    (text, conf.clamp(0.0, 1.0))
}

/// Separable triangle-filter resampler (bilinear, antialiased when
/// downscaling, like PIL's BILINEAR) from an RGBA region straight into
/// planar 0..1 RGB. Scratch buffers are reused across calls.
#[derive(Default)]
pub(crate) struct Resampler {
    xs: Taps,
    ys: Taps,
    // One vertically-blended source row, RGBA.
    row: Vec<[f32; 4]>,
}

/// Per-output-sample filter taps: `count[i]` weights (stride `n`) applied
/// to inputs `start[i]..`.
#[derive(Default)]
struct Taps {
    n: usize,
    start: Vec<usize>,
    count: Vec<usize>,
    weights: Vec<f32>,
}

impl Taps {
    fn compute(&mut self, in_len: usize, out_len: usize) {
        let scale = in_len as f64 / out_len as f64;
        let support = scale.max(1.0);
        let n = (support * 2.0).ceil() as usize + 1;
        self.n = n;
        self.start.clear();
        self.count.clear();
        self.weights.clear();
        self.weights.resize(out_len * n, 0.0);
        for i in 0..out_len {
            let center = (i as f64 + 0.5) * scale;
            let lo = (center - support + 0.5).max(0.0) as usize;
            let hi = ((center + support + 0.5) as usize).min(in_len).min(lo + n);
            let w = &mut self.weights[i * n..i * n + (hi - lo)];
            let mut sum = 0.0;
            for (k, v) in w.iter_mut().enumerate() {
                let t = (1.0 - (((lo + k) as f64 + 0.5 - center) / support).abs()).max(0.0);
                *v = t as f32;
                sum += t;
            }
            if sum > 0.0 {
                let inv = (1.0 / sum) as f32;
                w.iter_mut().for_each(|v| *v *= inv);
            }
            self.start.push(lo);
            self.count.push(hi - lo);
        }
    }

    fn get(&self, i: usize) -> (usize, &[f32]) {
        let w = &self.weights[i * self.n..i * self.n + self.count[i]];
        (self.start[i], w)
    }
}

impl Resampler {
    /// Resample `rect` (x, y, w, h) of `img` to `out` (w, h) into `dst`:
    /// three planes of `plane` (w, h), content at the top-left, the rest of
    /// each plane zeroed.
    pub(crate) fn run(
        &mut self,
        img: &RgbaImage,
        rect: (usize, usize, usize, usize),
        out: (usize, usize),
        dst: &mut [f32],
        plane: (usize, usize),
    ) {
        let (rx, ry, rw, rh) = rect;
        let (dw, dh) = (out.0.min(plane.0), out.1.min(plane.1));
        let (pw, ph) = plane;
        let plane_len = pw * ph;
        let stride = img.width() as usize * 4;
        let src = img.as_raw();
        self.xs.compute(rw, dw);
        self.ys.compute(rh, dh);
        self.row.clear();
        self.row.resize(rw, [0.0; 4]);

        let (r_plane, rest) = dst[..3 * plane_len].split_at_mut(plane_len);
        let (g_plane, b_plane) = rest.split_at_mut(plane_len);
        const INV255: f32 = 1.0 / 255.0;
        for oy in 0..dh {
            // Vertical: blend the contributing source rows.
            let (y0, wys) = self.ys.get(oy);
            for (k, &wy) in wys.iter().enumerate() {
                let off = (ry + y0 + k) * stride + rx * 4;
                let src_row = src[off..off + rw * 4].chunks_exact(4);
                if k == 0 {
                    for (a, s) in self.row.iter_mut().zip(src_row) {
                        *a = [
                            wy * s[0] as f32,
                            wy * s[1] as f32,
                            wy * s[2] as f32,
                            wy * s[3] as f32,
                        ];
                    }
                } else {
                    for (a, s) in self.row.iter_mut().zip(src_row) {
                        for c in 0..4 {
                            a[c] += wy * s[c] as f32;
                        }
                    }
                }
            }
            // Horizontal: taps over the blended row.
            let base = oy * pw;
            for ox in 0..dw {
                let (x0, wxs) = self.xs.get(ox);
                let mut acc = [0f32; 4];
                for (&wx, p) in wxs.iter().zip(&self.row[x0..]) {
                    for c in 0..4 {
                        acc[c] += wx * p[c];
                    }
                }
                r_plane[base + ox] = acc[0] * INV255;
                g_plane[base + ox] = acc[1] * INV255;
                b_plane[base + ox] = acc[2] * INV255;
            }
        }
        // Zero padding: right of the content, then below it.
        for p in [r_plane, g_plane, b_plane] {
            for row in p.chunks_exact_mut(pw).take(dh) {
                row[dw..].fill(0.0);
            }
            p[dh * pw..].fill(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn texts(boxes: &[OcrBox]) -> Vec<&str> {
        boxes.iter().map(|b| b.text.as_str()).collect()
    }

    #[test]
    fn reading_order_groups_rows_across_pixel_boundaries() {
        // The right box sits 5 px higher; a (y / 8, x) key put it first.
        let out = reading_order(vec![
            bx(500, 95, 200, 30, "右"),
            bx(100, 100, 300, 30, "左"),
            bx(100, 40, 60, 30, "上"),
        ]);
        assert_eq!(texts(&out), vec!["上", "左", "右"]);
    }

    #[test]
    fn reading_order_reads_columns_right_to_left() {
        // Name plate above three tategaki columns of different lengths,
        // then a horizontal line below them.
        let out = reading_order(vec![
            bx(900, 130, 30, 200, "左の列"),
            bx(1000, 120, 30, 300, "右の列"),
            bx(950, 125, 30, 150, "中の列"),
            bx(980, 40, 60, 30, "葵"),
            bx(100, 600, 400, 30, "下の行"),
        ]);
        assert_eq!(
            texts(&out),
            vec!["葵", "右の列", "中の列", "左の列", "下の行"]
        );
    }

    #[test]
    fn decode_drops_padding_and_duplicates() {
        let codes = ['あ', 'い', 'う', 'え'].map(|c| c as u32);
        #[rustfmt::skip]
        let boxes = [
            0.0, 0.0, 30.0, 32.0,
            32.0, 0.0, 62.0, 32.0,
            35.0, 0.0, 60.0, 32.0,  // overlaps い, less confident
            100.0, 0.0, 130.0, 32.0, // starts in the padding
        ];
        let scores = [0.9, 0.8, 0.5, 0.9];
        let mut chars = Vec::new();
        collect_chars(&codes, &boxes, &scores, 0, 90.0, 180.0, 0.0, &mut chars);
        let (text, conf) = finish_line(chars, None);
        assert_eq!(text, "あい");
        assert!((conf - 0.85).abs() < 1e-6);
    }

    #[test]
    fn decode_vertical_segments_along_y() {
        // Two overlapping segments of one column: [0, 100) and [80, 180) in
        // source px, each 32 model px wide with 64 px of real content. The
        // second segment re-reads う in the overlap; NMS keeps one.
        let mut chars = Vec::new();
        let s1 = ['あ', 'い', 'う'].map(|c| c as u32);
        #[rustfmt::skip]
        let b1 = [
            0.0, 0.0, 32.0, 20.0,
            0.0, 20.0, 32.0, 40.0,
            0.0, 52.0, 32.0, 64.0,
        ];
        collect_chars(&s1, &b1, &[0.9, 0.9, 0.6], 1, 64.0, 100.0, 0.0, &mut chars);
        let s2 = ['う', 'え', 'お'].map(|c| c as u32);
        #[rustfmt::skip]
        let b2 = [
            0.0, 0.0, 32.0, 12.0,
            0.0, 20.0, 32.0, 40.0,
            0.0, 70.0, 32.0, 90.0, // below the content: padding
        ];
        collect_chars(&s2, &b2, &[0.8, 0.9, 0.9], 1, 64.0, 100.0, 80.0, &mut chars);
        let (text, _) = finish_line(chars, None);
        assert_eq!(text, "あいうえ");
    }

    fn ch(ch: char, lo: f32, hi: f32, score: f32) -> Char {
        Char { ch, lo, hi, score }
    }

    #[test]
    fn trims_detached_low_confidence_end_icons() {
        // A click-wait cursor read as つ, 20 px (> 0.25 × 30) after 」.
        let line = vec![
            ch('「', 0.0, 28.0, 0.9),
            ch('あ', 30.0, 58.0, 0.9),
            ch('」', 60.0, 88.0, 0.9),
            ch('つ', 108.0, 130.0, 0.5),
        ];
        assert_eq!(finish_line(line.clone(), Some(30.0)).0, "「あ」");
        // Vertical columns aren't trimmed; confident, adjacent or punctuation
        // ends stay.
        assert_eq!(finish_line(line, None).0, "「あ」つ");
        let line = vec![
            ch('あ', 0.0, 28.0, 0.9),
            ch('い', 30.0, 58.0, 0.9),
            ch('う', 66.0, 90.0, 0.5),
            ch('！', 110.0, 130.0, 0.5),
        ];
        assert_eq!(finish_line(line, Some(30.0)).0, "あいう！");
    }

    #[test]
    fn replacement_char_voices_the_kana_before_it() {
        let line = vec![
            ch('か', 0.0, 28.0, 0.9),
            ch('\u{FFFD}', 28.0, 34.0, 0.6),
            ch('あ', 36.0, 64.0, 0.9),
            ch('\u{FFFD}', 64.0, 70.0, 0.6),
        ];
        assert_eq!(finish_line(line, None).0, "があ");
    }

    fn line(x: u32, w: u32, h: u32) -> Line {
        Line {
            x,
            y: 0,
            w,
            h,
            low: false,
        }
    }

    #[test]
    fn slots_pad_wide_lines_and_split_very_long_ones() {
        let mut out = Vec::new();
        // Short box, or a native-size pixel font: as detected, no margin
        // filter.
        plan_slots(0, &line(100, 80, 30), 2000, &mut out);
        plan_slots(0, &line(100, 400, 20), 2000, &mut out);
        assert_eq!((out[0].x0, out[0].w, out[0].margin), (100, 80, None));
        assert_eq!((out[1].x0, out[1].w, out[1].margin), (100, 400, None));
        // Wide line: 9 px (0.3 × 30) of context each side, clipped at 0.
        out.clear();
        plan_slots(1, &line(2, 400, 30), 2000, &mut out);
        assert_eq!((out[0].x0, out[0].w), (0, 411));
        assert_eq!(out[0].margin, Some((2.0, 402.0)));
        // A glyph mostly in the padding is dropped, one inside kept.
        assert!(!out[0].keeps(&ch('つ', 400.0, 411.0, 0.9)));
        assert!(out[0].keeps(&ch('」', 390.0, 404.0, 0.9)));
        // 1018 px padded at h 30 (> 30 heights): 720 px windows stepping
        // 660 px, the last one flush with the end; inner edges drop glyphs
        // within half a height of them.
        out.clear();
        plan_slots(2, &line(500, 1000, 30), 4000, &mut out);
        let spans: Vec<(u32, u32)> = out.iter().map(|s| (s.x0, s.w)).collect();
        assert_eq!(spans, vec![(491, 720), (789, 720)]);
        let inf = f32::INFINITY;
        let keeps: Vec<(f32, f32)> = out.iter().map(|s| s.keep).collect();
        assert_eq!(keeps, vec![(-inf, 1196.0), (804.0, inf)]);
        assert!(out.iter().all(|s| s.line == 2 && s.margin == Some((500.0, 1500.0))));
        // Unpadded (20 px) but still split: 1000 > 600 px.
        out.clear();
        plan_slots(3, &line(500, 1000, 20), 4000, &mut out);
        let spans: Vec<(u32, u32)> = out.iter().map(|s| (s.x0, s.w)).collect();
        assert_eq!(spans, vec![(500, 480), (940, 480), (1020, 480)]);
        assert!(out.iter().all(|s| s.margin.is_none()));
    }

    #[test]
    fn descan_fills_dark_scanlines_only() {
        // Bright rows with every second row at half brightness.
        let mut img = RgbaImage::from_pixel(32, 32, image::Rgba([200, 200, 200, 255]));
        for y in (1..32).step_by(2) {
            for x in 0..32 {
                img.put_pixel(x, y, image::Rgba([100, 100, 100, 255]));
            }
        }
        let fixed = descan(&img).expect("scanlines");
        assert!(fixed.pixels().all(|p| p.0 == [200, 200, 200, 255]));
        // Every third row dark (3x scaled scanlines).
        let mut img = RgbaImage::from_pixel(30, 30, image::Rgba([180, 180, 180, 255]));
        for y in (2..30).step_by(3) {
            for x in 0..30 {
                img.put_pixel(x, y, image::Rgba([40, 40, 40, 255]));
            }
        }
        let fixed = descan(&img).expect("scanlines");
        assert!(fixed.pixels().all(|p| p.0 == [180, 180, 180, 255]));
        // A dithered mesh (dark rows and dark columns): untouched.
        let mut img = RgbaImage::from_pixel(32, 32, image::Rgba([200, 200, 200, 255]));
        for y in 0..32 {
            for x in 0..32 {
                if y % 2 == 1 || x % 2 == 1 {
                    img.put_pixel(x, y, image::Rgba([0, 0, 0, 255]));
                }
            }
        }
        assert!(descan(&img).is_none());
        // Plain content: untouched.
        let mut img = RgbaImage::from_pixel(32, 32, image::Rgba([200, 200, 200, 255]));
        for x in 0..32 {
            img.put_pixel(x, 10, image::Rgba([0, 0, 0, 255]));
        }
        assert!(descan(&img).is_none());
    }

    #[test]
    fn estimates_and_undoes_text_skew() {
        // Dark text-like bars on white, then tilted 6° counter-clockwise.
        let mut img = RgbaImage::from_pixel(400, 300, image::Rgba([255, 255, 255, 255]));
        for row in 0..6 {
            let y0 = 60 + row * 30;
            for y in y0..y0 + 12 {
                for x in 60..340 {
                    if (x / 14) % 3 != 2 {
                        img.put_pixel(x, y, image::Rgba([20, 20, 20, 255]));
                    }
                }
            }
        }
        assert_eq!(estimate_skew(&img), 0.0);
        let tilted = rotate(&img, 6.0);
        assert_eq!(estimate_skew(&tilted), -6.0);
        // A box found in the deskewed image maps back around the tilted
        // bar (corners rotated 6° about the center: x 51..332, y 45..88).
        let b = bx(60, 60, 280, 12, "");
        let (x1, y1, x2, y2) = unrotate_rect(&b, -6.0, 400, 300);
        assert!((49..=53).contains(&x1) && (330..=334).contains(&x2), "{x1}..{x2}");
        assert!((44..=47).contains(&y1) && (86..=89).contains(&y2), "{y1}..{y2}");
        assert!(tilted.get_pixel(181, 67).0[0] < 100);
        // Round trip: deskewing the tilted image restores the bars.
        let back = rotate(&tilted, -6.0);
        let diff = back.get_pixel(190, 66).0[0].abs_diff(img.get_pixel(190, 66).0[0]);
        assert!(diff < 60, "{diff}");
    }
}
