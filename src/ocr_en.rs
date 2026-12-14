// English OCR (ocr.language = "en"): PaddleOCR PP-OCRv6 medium, a DB
// text-line detector plus a CTC line recognizer, from the official ONNX
// exports (huggingface.co/PaddlePaddle/PP-OCRv6_medium_{det,rec}_onnx,
// Apache-2.0). Pre/post-processing follows PaddleOCR's DetResizeForTest,
// DBPostProcess, RecResizeImg and CTCLabelDecode.
//
// The recognizer is multilingual (18.7k classes). At load its classifier
// is cut down to Latin script, digits, punctuation and a few symbols (see
// latin_class): backgrounds and icons can't read as kanji, and the output
// the GPU hands back per line shrinks 30-fold.

use crate::config;
use crate::ocr::{Ocr, OcrBox};
use crate::ocr_meiki::{Resampler, descan, short_reason};
use anyhow::{Context, Result, anyhow, bail};
use image::RgbaImage;
use ort::ep::{self, ArenaExtendStrategy, cuda::ConvAlgorithmSearch};
use ort::session::Session;
use ort::session::builder::SessionBuilder;
use ort::value::TensorRef;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

// Detector input: the frame area-averaged down to at most DET_MAX_SIDE px
// along its longer side (or scaled up to DET_MIN_SIDE along its shorter
// one), padded right / bottom to multiples of DET_ALIGN, BGR, ImageNet
// mean / std. Full 1080p finds no more lines and costs 4x (1280 on a 4:3
// frame already outgrows GPU_MEM_LIMIT).
const DET_MAX_SIDE: f32 = 960.0;
const DET_MIN_SIDE: f32 = 64.0;
const DET_LIMIT: f32 = 4000.0;
const DET_ALIGN: usize = 32;
const DET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const DET_STD: [f32; 3] = [0.229, 0.224, 0.225];
// DB post-processing (the model's own settings): map pixels above
// DET_THRESH form text kernels; a kernel whose box averages DET_BOX_THRESH
// is a line, grown back to the text's extent by DET_UNCLIP (area × ratio /
// perimeter on every side). Kernels thinner than DET_MIN_KERNEL map px
// are noise.
const DET_THRESH: f32 = 0.2;
const DET_BOX_THRESH: f32 = 0.45;
const DET_UNCLIP: f32 = 1.4;
const DET_MIN_KERNEL: f32 = 3.0;

// Recognizer: lines scaled to REC_H px tall keeping aspect, BGR,
// (x - 0.5) / 0.5, right-padded with 0 (mid grey) to at least REC_MIN_W.
const REC_H: usize = 48;
const REC_MIN_W: usize = 320;
// CUDA: one session per (width, batch) bucket, each only ever run at its
// own input shape. With the CUDA EP a run at a shape other than the
// previous run's costs ~40 ms extra (even shapes seen before), while a
// fixed shape costs ~1 ms per 1000 px of batch width. A line goes to the
// narrowest bucket it fits; wider ones are squeezed into the last.
const REC_BUCKETS: [(usize, usize); 3] = [(320, 8), (960, 4), (1920, 2)];
// CPU: exact sizes (no switch cost), batches of up to this many lines,
// at most REC_CPU_MAX_W px wide.
const REC_CPU_BATCH: usize = 8;
const REC_CPU_MAX_W: usize = 3200;

// Two boxes on one row less than ROW_JOIN_GAP line heights apart (or
// overlapping) are one line the detector split (a highlighted word, a
// wide word gap); they're read as one.
const ROW_JOIN_GAP: f32 = 0.6;
// Lines are read with REC_PAD_X line heights of context left and right:
// detector boxes clip edge glyphs (a final period, raised quotes).
const REC_PAD_X: f32 = 0.3;

// CPU sessions share the machine with a running game: few threads, no
// spin-waiting between ops.
const INTRA_THREADS: usize = 4;
// CUDA arena cap per session; the LLM lives on the same GPU.
const GPU_MEM_LIMIT: usize = 1 << 30;

/// A session, its input name and reusable input buffer.
struct Stage {
    session: Session,
    input: String,
    buf: Vec<f32>,
    resampler: Resampler,
}

/// A recognizer session run at a fixed (`width`, `batch`) input shape, or
/// (width 0) at whatever each batch needs.
struct RecStage {
    stage: Mutex<Stage>,
    width: usize,
    batch: usize,
}

/// Detected line in source pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Line {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

pub struct EnglishOcr {
    detector: Mutex<Stage>,
    // Width buckets, narrowest first (CUDA), or one dynamic stage (CPU).
    recognizers: Vec<RecStage>,
    // Characters of the (cut-down) recognizer classes; 0 = CTC blank.
    classes: Vec<char>,
    cuda: bool,
}

impl EnglishOcr {
    /// Load the models (CUDA EP when built with `cuda`, else / on failure
    /// CPU) and run warm-up inferences.
    pub fn new(cfg: &config::Ocr) -> Result<Self> {
        if cfg.en_det_model_path.is_empty()
            || cfg.en_rec_model_path.is_empty()
            || cfg.en_dict_path.is_empty()
        {
            bail!(
                "English OCR needs en_det_model_path + en_rec_model_path + en_dict_path. \
                 Download via Settings → English OCR preset, or set them manually."
            );
        }
        let det_path = Path::new(&cfg.en_det_model_path);
        let rec_path = Path::new(&cfg.en_rec_model_path);
        let dict_path = Path::new(&cfg.en_dict_path);
        for p in [det_path, rec_path, dict_path] {
            if !p.exists() {
                bail!("missing {}", p.display());
            }
        }
        let t0 = Instant::now();
        let dict = load_dict(dict_path)?;
        let model = std::fs::read(rec_path).with_context(|| format!("read {}", rec_path.display()))?;
        let (rec_model, classes) = latin_recognizer(&model, &dict)?;
        drop(model);
        let mut ocr = None;
        if cfg!(feature = "cuda") {
            match Self::load(det_path, &rec_model, &classes, true) {
                Ok(m) => ocr = Some(m),
                Err(e) => eprintln!(
                    "translate: en-ocr: CUDA EP unavailable, using CPU ({})",
                    short_reason(&e)
                ),
            }
        }
        let ocr = match ocr {
            Some(m) => m,
            None => Self::load(det_path, &rec_model, &classes, false)?,
        };
        eprintln!(
            "translate: en-ocr ready on {} ({} classes, {} ms incl. warm-up)",
            ocr.device().to_uppercase(),
            ocr.classes.len(),
            t0.elapsed().as_millis()
        );
        Ok(ocr)
    }

    /// All sessions on one device, warmed up at the shapes they'll run.
    fn load(det_path: &Path, rec_model: &[u8], classes: &[char], cuda: bool) -> Result<Self> {
        let detector = Stage::new(
            builder(cuda)?
                .commit_from_file(det_path)
                .with_context(|| format!("load {}", det_path.display()))?,
        )?;
        let shapes: Vec<(usize, usize)> = if cuda {
            REC_BUCKETS.to_vec()
        } else {
            vec![(0, REC_CPU_BATCH)]
        };
        let mut recognizers = Vec::new();
        for (width, batch) in shapes {
            let session = builder(cuda)?.commit_from_memory(rec_model).context("load en rec")?;
            recognizers.push(RecStage {
                stage: Mutex::new(Stage::new(session)?),
                width,
                batch,
            });
        }
        let ocr = Self {
            detector: Mutex::new(detector),
            recognizers,
            classes: classes.to_vec(),
            cuda,
        };
        // Warm-up: CUDA/cuDNN init, allocator growth and each recognizer's
        // input shape, so the first capture runs at full speed.
        let blank = RgbaImage::from_pixel(64, 64, image::Rgba([0, 0, 0, 255]));
        ocr.detect(&blank).context("en det warm-up")?;
        let line = Line { x: 0, y: 0, w: 64, h: 16 };
        for rec in &ocr.recognizers {
            let mut st = rec.stage.lock().unwrap();
            let width = if rec.width == 0 { REC_MIN_W } else { rec.width };
            let n = if rec.width == 0 { 1 } else { rec.batch };
            let (got, _) = run_recognizer(&mut st, &blank, &[line], n, width, &ocr.classes)
                .context("en rec warm-up")?;
            if got != ocr.classes.len() {
                bail!("en rec outputs {got} classes, expected {}", ocr.classes.len());
            }
        }
        Ok(ocr)
    }

    /// Text lines, in source pixels.
    fn detect(&self, img: &RgbaImage) -> Result<Vec<Line>> {
        let (iw, ih) = img.dimensions();
        if iw < 4 || ih < 4 {
            return Ok(Vec::new());
        }
        let ((cw, ch), (pw, ph)) = det_size(iw, ih);
        let mut guard = self.detector.lock().unwrap();
        let st = &mut *guard;
        st.buf.resize(3 * pw * ph, 0.0);
        det_input(img, (cw, ch), (pw, ph), &mut st.buf);
        let images = TensorRef::from_array_view(([1usize, 3, ph, pw], &st.buf[..]))?;
        let out = st.session.run(ort::inputs![st.input.as_str() => images])?;
        let (shape, prob) = out[0].try_extract_tensor::<f32>()?;
        if shape.len() != 4 || shape[2] as usize != ph || shape[3] as usize != pw || prob.len() < pw * ph {
            bail!("en det output shape {:?} unexpected", &shape[..]);
        }
        let scale = (iw as f32 / cw as f32, ih as f32 / ch as f32);
        Ok(db_lines(&prob[..pw * ph], pw, ph, scale, (iw, ih)))
    }

    /// Recognize `lines`: (text, mean character confidence) per line, in
    /// input order.
    fn recognize(&self, img: &RgbaImage, lines: &[Line]) -> Result<Vec<(String, f32)>> {
        // Per recognizer, its lines, narrowest first so CPU batches pad
        // little.
        let mut queues: Vec<Vec<usize>> = vec![Vec::new(); self.recognizers.len()];
        for (i, l) in lines.iter().enumerate() {
            let w = rec_width(l);
            let k = self
                .recognizers
                .iter()
                .position(|r| w <= r.width)
                .unwrap_or(self.recognizers.len() - 1);
            queues[k].push(i);
        }
        let mut texts = vec![(String::new(), 0.0); lines.len()];
        // One bucket at a time: concurrent runs of the CUDA sessions fail
        // in cuDNN.
        for (rec, queue) in self.recognizers.iter().zip(&mut queues) {
            queue.sort_by_key(|&i| rec_width(&lines[i]));
            let mut st = rec.stage.lock().unwrap();
            for chunk in queue.chunks(rec.batch) {
                let batch: Vec<Line> = chunk.iter().map(|&i| lines[i]).collect();
                let (n, width) = if rec.width == 0 {
                    let widest = batch.iter().map(rec_width).max().unwrap_or(REC_MIN_W);
                    (batch.len(), widest.min(REC_CPU_MAX_W))
                } else {
                    (rec.batch, rec.width)
                };
                let (_, got) = run_recognizer(&mut st, img, &batch, n, width, &self.classes)?;
                for (&i, t) in chunk.iter().zip(got) {
                    texts[i] = t;
                }
            }
        }
        Ok(texts)
    }
}

impl Ocr for EnglishOcr {
    fn run(&self, img: &RgbaImage) -> Result<Vec<OcrBox>> {
        let descanned = descan(img);
        let img = descanned.as_ref().unwrap_or(img);
        let lines = join_pieces(self.detect(img)?);
        let padded: Vec<Line> = lines.iter().map(|l| l.padded(img.width())).collect();
        let texts = self.recognize(img, &padded)?;
        Ok(lines
            .iter()
            .zip(texts)
            .filter(|(_, (text, _))| !text.is_empty())
            .map(|(l, (text, confidence))| OcrBox {
                x: l.x,
                y: l.y,
                w: l.w,
                h: l.h,
                text,
                confidence,
            })
            .collect())
    }

    fn device(&self) -> &'static str {
        if self.cuda { "cuda" } else { "cpu" }
    }
}

impl Stage {
    fn new(session: Session) -> Result<Self> {
        let input = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| anyhow!("model has no inputs"))?;
        Ok(Self {
            session,
            input,
            buf: Vec::new(),
            resampler: Resampler::default(),
        })
    }
}

fn builder(cuda: bool) -> Result<SessionBuilder> {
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
        // ORT dlopens its CUDA provider libs from the binary's directory
        // (see ocr_meiki).
        b = b.with_execution_providers([cuda_ep]).map_err(ort_err)?;
    }
    Ok(b)
}

/// Recognizer input width of a line (before bucketing).
fn rec_width(l: &Line) -> usize {
    let w = (REC_H as f32 * l.w as f32 / l.h.max(1) as f32).ceil() as usize;
    w.max(REC_MIN_W)
}

/// Run the recognizer on `lines` (at most `n`), padded with blank lines up
/// to batch `n`, every input `width` px wide (lines scaled to REC_H tall,
/// squeezed to `width` when wider). Returns the model's class count and,
/// when that matches `classes`, each line's text and confidence.
fn run_recognizer(
    st: &mut Stage,
    img: &RgbaImage,
    lines: &[Line],
    n: usize,
    width: usize,
    classes: &[char],
) -> Result<(usize, Vec<(String, f32)>)> {
    let slot = 3 * REC_H * width;
    st.buf.resize(n * slot, 0.0);
    for (k, l) in lines.iter().enumerate() {
        let w = ((REC_H as f32 * l.w as f32 / l.h.max(1) as f32).ceil() as usize).clamp(1, width);
        let dst = &mut st.buf[k * slot..(k + 1) * slot];
        st.resampler.run(
            img,
            (l.x as usize, l.y as usize, l.w as usize, l.h as usize),
            (w, REC_H),
            dst,
            (width, REC_H),
        );
        normalize_bgr(dst, REC_H * width, w, width, [0.5; 3], [0.5; 3]);
    }
    st.buf[lines.len() * slot..n * slot].fill(0.0);
    let images = TensorRef::from_array_view(([n, 3, REC_H, width], &st.buf[..n * slot]))?;
    let out = st.session.run(ort::inputs![st.input.as_str() => images])?;
    let (shape, probs) = out[0].try_extract_tensor::<f32>()?;
    if shape.len() != 3 || (shape[0] as usize) < n || shape[1] < 1 || shape[2] < 2 {
        bail!("en rec output shape {:?} unexpected", &shape[..]);
    }
    let (steps, got) = (shape[1] as usize, shape[2] as usize);
    if probs.len() < n * steps * got {
        bail!("en rec output size unexpected");
    }
    if got != classes.len() {
        return Ok((got, Vec::new()));
    }
    let per_line = steps * got;
    let texts = (0..lines.len())
        .map(|k| ctc_decode(&probs[k * per_line..(k + 1) * per_line], classes))
        .collect();
    Ok((got, texts))
}

/// Greedy CTC decoding of one line's steps (rows of class probabilities;
/// class 0 = blank): repeats collapsed, blanks dropped, runs of spaces
/// folded. Confidence is the mean probability of the emitted characters.
fn ctc_decode(steps: &[f32], classes: &[char]) -> (String, f32) {
    let mut text = String::new();
    let (mut sum, mut n) = (0.0f32, 0usize);
    let mut prev = 0;
    for row in steps.chunks_exact(classes.len()) {
        let (mut best, mut p) = (0, row[0]);
        for (c, &v) in row.iter().enumerate().skip(1) {
            if v > p {
                (best, p) = (c, v);
            }
        }
        if best != 0 && best != prev {
            let ch = classes[best];
            if !(ch == ' ' && (text.is_empty() || text.ends_with(' '))) {
                text.push(ch);
            }
            sum += p;
            n += 1;
        }
        prev = best;
    }
    let text = text.trim_end().to_string();
    (text, if n == 0 { 0.0 } else { sum / n as f32 })
}

/// Planar RGB 0..1 (from Resampler, planes of `plane` values, rows
/// `stride` wide) → planar BGR, (v - mean) / std over the first `cols`
/// columns of each row. Columns past `cols` (padding) stay 0.
fn normalize_bgr(buf: &mut [f32], plane: usize, cols: usize, stride: usize, mean: [f32; 3], std: [f32; 3]) {
    let (r, rest) = buf[..3 * plane].split_at_mut(plane);
    let (_, b) = rest.split_at_mut(plane);
    r.swap_with_slice(b);
    for (c, p) in buf[..3 * plane].chunks_exact_mut(plane).enumerate() {
        let (m, s) = (mean[c], 1.0 / std[c]);
        for row in p.chunks_exact_mut(stride) {
            for v in &mut row[..cols] {
                *v = (*v - m) * s;
            }
        }
    }
}

/// Detector input for a `w`×`h` frame: (content size, padded size); see
/// DET_MAX_SIDE.
fn det_size(w: u32, h: u32) -> ((usize, usize), (usize, usize)) {
    let (w, h) = (w as f32, h as f32);
    let mut s = (DET_MAX_SIDE / w.max(h)).min(1.0);
    if w.min(h) * s < DET_MIN_SIDE {
        s = (DET_MIN_SIDE / w.min(h)).min(DET_LIMIT / w.max(h));
    }
    let (cw, ch) = (((w * s).round() as usize).max(1), ((h * s).round() as usize).max(1));
    let align = |v: usize| v.div_ceil(DET_ALIGN) * DET_ALIGN;
    ((cw, ch), (align(cw), align(ch)))
}

/// Area-average `img` to `content` (w, h) — each output pixel the mean of
/// the source pixels it covers (the nearest one when scaling up) — into
/// planar BGR normalized with DET_MEAN / DET_STD, planes `plane` (w, h);
/// the padding is 0 (the mean colour).
fn det_input(img: &RgbaImage, content: (usize, usize), plane: (usize, usize), buf: &mut [f32]) {
    let (iw, ih) = (img.width() as usize, img.height() as usize);
    let ((cw, ch), (pw, ph)) = (content, plane);
    buf[..3 * pw * ph].fill(0.0);
    let span = |o: usize, out: usize, len: usize| {
        let a = o * len / out;
        (a, ((o + 1) * len / out).clamp(a + 1, len))
    };
    let xs: Vec<(usize, usize)> = (0..cw).map(|ox| span(ox, cw, iw)).collect();
    let src = img.as_raw();
    let mut acc = vec![0u32; 3 * iw];
    let scale: [f32; 3] = std::array::from_fn(|c| 1.0 / (255.0 * DET_STD[c]));
    for oy in 0..ch {
        let (y0, y1) = span(oy, ch, ih);
        acc.fill(0);
        for row in src[y0 * iw * 4..y1 * iw * 4].chunks_exact(iw * 4) {
            for (a, p) in acc.chunks_exact_mut(3).zip(row.chunks_exact(4)) {
                a[0] += p[0] as u32;
                a[1] += p[1] as u32;
                a[2] += p[2] as u32;
            }
        }
        let rows = (y1 - y0) as u32;
        for (ox, &(x0, x1)) in xs.iter().enumerate() {
            let mut sum = [0u32; 3];
            for a in acc[3 * x0..3 * x1].chunks_exact(3) {
                sum[0] += a[0];
                sum[1] += a[1];
                sum[2] += a[2];
            }
            let n = (rows * (x1 - x0) as u32) as f32;
            // Planes B, G, R from source channels 2, 1, 0.
            for c in 0..3 {
                let v = sum[2 - c] as f32 / n;
                buf[c * pw * ph + oy * pw + ox] = v * scale[c] - DET_MEAN[c] / DET_STD[c];
            }
        }
    }
}

/// DB post-processing of the `w`×`h` probability map: 8-connected kernels
/// of pixels above DET_THRESH whose bounding box averages DET_BOX_THRESH,
/// unclipped, mapped to the `img` (w, h) frame by `scale` (source px per
/// map px). Kernel coordinates are pixel centers, as in PaddleOCR.
fn db_lines(prob: &[f32], w: usize, h: usize, scale: (f32, f32), img: (u32, u32)) -> Vec<Line> {
    let mut seen = vec![false; w * h];
    let mut stack = Vec::new();
    let mut lines = Vec::new();
    for start in 0..w * h {
        if seen[start] || prob[start] <= DET_THRESH {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = ny * w + nx;
                    if !seen[j] && prob[j] > DET_THRESH {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        let (kw, kh) = ((x1 - x0) as f32, (y1 - y0) as f32);
        if kw.min(kh) < DET_MIN_KERNEL {
            continue;
        }
        let sum: f32 = (y0..=y1).map(|y| prob[y * w + x0..=y * w + x1].iter().sum::<f32>()).sum();
        if sum / (((x1 - x0 + 1) * (y1 - y0 + 1)) as f32) < DET_BOX_THRESH {
            continue;
        }
        let d = kw * kh * DET_UNCLIP / (2.0 * (kw + kh));
        if (kw + 2.0 * d).min(kh + 2.0 * d) < DET_MIN_KERNEL + 2.0 {
            continue;
        }
        let fx = |v: f32| (v * scale.0).round().clamp(0.0, img.0 as f32) as u32;
        let fy = |v: f32| (v * scale.1).round().clamp(0.0, img.1 as f32) as u32;
        let (bx0, by0) = (fx(x0 as f32 - d), fy(y0 as f32 - d));
        let (bx1, by1) = (fx(x1 as f32 + d), fy(y1 as f32 + d));
        if bx1 > bx0 && by1 > by0 {
            lines.push(Line {
                x: bx0,
                y: by0,
                w: bx1 - bx0,
                h: by1 - by0,
            });
        }
    }
    lines
}

impl Line {
    /// With REC_PAD_X line heights of context left and right, within an
    /// image `img_w` px wide.
    fn padded(&self, img_w: u32) -> Line {
        let p = (REC_PAD_X * self.h as f32).round() as u32;
        let x0 = self.x.saturating_sub(p);
        let x1 = (self.x + self.w + p).min(img_w).max(x0 + 1);
        Line { x: x0, w: x1 - x0, ..*self }
    }
}

/// Reading order (rows by vertical center within half a line height,
/// top to bottom, each left to right), the pieces of a line the detector
/// split (see ROW_JOIN_GAP) joined into one box.
fn join_pieces(mut lines: Vec<Line>) -> Vec<Line> {
    let cy = |l: &Line| l.y as f32 + l.h as f32 / 2.0;
    lines.sort_by(|a, b| cy(a).total_cmp(&cy(b)));
    let mut rows: Vec<Vec<Line>> = Vec::new();
    for l in lines {
        if let Some(row) = rows.last_mut() {
            let k = row.len() as f32;
            let row_cy = row.iter().map(cy).sum::<f32>() / k;
            let row_h = row.iter().map(|r| r.h as f32).sum::<f32>() / k;
            if (cy(&l) - row_cy).abs() <= 0.5 * row_h.min(l.h as f32) {
                row.push(l);
                continue;
            }
        }
        rows.push(vec![l]);
    }
    let mut out = Vec::new();
    for mut row in rows {
        row.sort_by_key(|l| l.x);
        let mut cur: Option<Line> = None;
        for l in row {
            match &mut cur {
                Some(a) if same_line(a, &l) => {
                    let (x2, y2) = ((a.x + a.w).max(l.x + l.w), (a.y + a.h).max(l.y + l.h));
                    a.y = a.y.min(l.y);
                    a.w = x2 - a.x;
                    a.h = y2 - a.y;
                }
                _ => out.extend(cur.replace(l)),
            }
        }
        out.extend(cur);
    }
    out
}

/// `b` (starting right of `a`'s start on its row) continues `a`'s line:
/// at least half as tall (a short lowercase word), its middle within `a`'s
/// rows, overlapping or less than ROW_JOIN_GAP line heights apart.
fn same_line(a: &Line, b: &Line) -> bool {
    let (ah, bh) = (a.h.max(1) as f32, b.h.max(1) as f32);
    let line_h = ah.max(bh);
    let gap = b.x as f32 - (a.x + a.w) as f32;
    let b_mid = b.y as f32 + bh / 2.0;
    ah.min(bh) / line_h >= 0.5
        && b_mid >= a.y as f32
        && b_mid <= (a.y + a.h) as f32
        && gap <= ROW_JOIN_GAP * line_h
}

/// Characters English decoding may emit: Latin script (Basic Latin,
/// Latin-1, Extended-A/B and Additional), general punctuation, currency
/// signs and a few dialogue symbols (♪ ♥ ★ …).
fn latin_class(c: char) -> bool {
    matches!(c as u32,
        0x20..=0x7E
        | 0xA1..=0x24F
        | 0x1E00..=0x1EFF
        | 0x2010..=0x205E
        | 0x20A0..=0x20BF
        | 0x2122
        | 0x2605 | 0x2606 | 0x2661 | 0x2665 | 0x266A | 0x266B)
}

/// The recognizer ONNX `model` with its classifier cut down to the Latin
/// classes, and those classes' characters (blank first). Classes are the
/// CTC blank, the `dict` entries and (models built with a space class) a
/// trailing space.
fn latin_recognizer(model: &[u8], dict: &[char]) -> Result<(Vec<u8>, Vec<char>)> {
    for space in [true, false] {
        let mut all = Vec::with_capacity(dict.len() + 2);
        all.push('\0');
        all.extend_from_slice(dict);
        if space {
            all.push(' ');
        }
        let keep: Vec<usize> = (0..all.len()).filter(|&i| i == 0 || latin_class(all[i])).collect();
        if let Some(sliced) = slice_classifier(model, all.len(), &keep)? {
            return Ok((sliced, keep.iter().map(|&i| all[i]).collect()));
        }
    }
    bail!(
        "en_dict_path ({} entries) doesn't match the recognizer's classifier",
        dict.len()
    )
}

/// Rewrite the ONNX protobuf `model`: the float initializers shaped
/// [D, `classes`] and [`classes`] (the classifier's weight and bias) keep
/// only the `keep` columns, and every declared shape dimension equal to
/// `classes` (graph outputs, value_info) becomes `keep.len()`. None when
/// the model has no such pair of tensors.
fn slice_classifier(model: &[u8], classes: usize, keep: &[usize]) -> Result<Option<Vec<u8>>> {
    let mut out = Vec::with_capacity(model.len());
    let mut found = 0;
    let mut pos = 0;
    // ModelProto.graph = 7.
    while let Some(f) = pb_field(model, &mut pos)? {
        if f.num == 7 && f.wire == 2 {
            let graph = slice_graph(f.data, classes, keep, &mut found)?;
            pb_bytes(&mut out, 7, &graph);
        } else {
            out.extend_from_slice(f.raw);
        }
    }
    match found {
        0 => Ok(None),
        2 => Ok(Some(out)),
        n => bail!("en rec: {n} classifier-shaped tensors, expected 2"),
    }
}

/// GraphProto: initializer = 5, output = 12, value_info = 13.
fn slice_graph(graph: &[u8], classes: usize, keep: &[usize], found: &mut usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(graph.len());
    let mut pos = 0;
    // ValueInfoProto.type(2) → TypeProto.tensor_type(1) → shape(2) →
    // dim(1) → dim_value(1).
    const DIM_VALUE: [u64; 5] = [2, 1, 2, 1, 1];
    let resize = |v: u64| if v == classes as u64 { keep.len() as u64 } else { v };
    while let Some(f) = pb_field(graph, &mut pos)? {
        match (f.num, f.wire) {
            (5, 2) => match slice_tensor(f.data, classes, keep)? {
                Some(t) => {
                    pb_bytes(&mut out, 5, &t);
                    *found += 1;
                }
                None => out.extend_from_slice(f.raw),
            },
            (12 | 13, 2) => pb_bytes(&mut out, f.num, &pb_map_varint(f.data, &DIM_VALUE, &resize)?),
            _ => out.extend_from_slice(f.raw),
        }
    }
    Ok(out)
}

/// A float TensorProto (dims = 1, data_type = 2, float_data = 4,
/// raw_data = 9) shaped [D, `classes`] or [`classes`], with only the `keep`
/// columns; None for any other tensor.
fn slice_tensor(t: &[u8], classes: usize, keep: &[usize]) -> Result<Option<Vec<u8>>> {
    let (mut dims, mut dtype, mut raw, mut floats) = (Vec::new(), 0, None, Vec::new());
    let mut pos = 0;
    while let Some(f) = pb_field(t, &mut pos)? {
        match (f.num, f.wire) {
            (1, 0) => dims.push(f.int as usize),
            (1, 2) => {
                let mut p = 0;
                while p < f.data.len() {
                    dims.push(pb_varint(f.data, &mut p)? as usize);
                }
            }
            (2, 0) => dtype = f.int,
            (4, 2) => floats.extend(f.data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))),
            (4, 5) => floats.push(f32::from_le_bytes([f.data[0], f.data[1], f.data[2], f.data[3]])),
            (9, 2) => raw = Some(f.data),
            _ => {}
        }
    }
    let rows = match dims[..] {
        [d, c] if c == classes => d,
        [c] if c == classes => 1,
        _ => return Ok(None),
    };
    // TensorProto.DataType FLOAT = 1.
    if dtype != 1 {
        return Ok(None);
    }
    let values: Vec<f32> = match raw {
        Some(r) => r.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        None => floats,
    };
    if values.len() != rows * classes {
        bail!("en rec classifier data missing (external data?)");
    }
    let mut data = Vec::with_capacity(rows * keep.len() * 4);
    for row in values.chunks_exact(classes) {
        for &k in keep {
            data.extend_from_slice(&row[k].to_le_bytes());
        }
    }
    let mut out = Vec::with_capacity(data.len() + 64);
    pos = 0;
    while let Some(f) = pb_field(t, &mut pos)? {
        if !matches!(f.num, 1 | 4 | 9) {
            out.extend_from_slice(f.raw);
        }
    }
    if dims.len() == 2 {
        pb_varint_field(&mut out, 1, rows as u64);
    }
    pb_varint_field(&mut out, 1, keep.len() as u64);
    pb_bytes(&mut out, 9, &data);
    Ok(Some(out))
}

/// One protobuf field: number, wire type, value (varint) or payload
/// (fixed / length-delimited), and its whole encoding.
struct PbField<'a> {
    num: u64,
    wire: u8,
    int: u64,
    data: &'a [u8],
    raw: &'a [u8],
}

fn pb_varint(b: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *b.get(*pos).ok_or_else(|| anyhow!("en rec: truncated model"))?;
        *pos += 1;
        v |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("en rec: malformed model")
}

fn pb_field<'a>(b: &'a [u8], pos: &mut usize) -> Result<Option<PbField<'a>>> {
    if *pos >= b.len() {
        return Ok(None);
    }
    let start = *pos;
    let key = pb_varint(b, pos)?;
    let wire = (key & 7) as u8;
    let (int, len) = match wire {
        0 => (pb_varint(b, pos)?, 0),
        1 => (0, 8),
        5 => (0, 4),
        2 => (0, pb_varint(b, pos)? as usize),
        _ => bail!("en rec: unsupported model encoding"),
    };
    let end = pos.checked_add(len).filter(|&e| e <= b.len());
    let end = end.ok_or_else(|| anyhow!("en rec: truncated model"))?;
    let data = &b[*pos..end];
    *pos = end;
    Ok(Some(PbField {
        num: key >> 3,
        wire,
        int,
        data,
        raw: &b[start..*pos],
    }))
}

fn pb_put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn pb_varint_field(out: &mut Vec<u8>, num: u64, v: u64) {
    pb_put_varint(out, num << 3);
    pb_put_varint(out, v);
}

fn pb_bytes(out: &mut Vec<u8>, num: u64, data: &[u8]) {
    pb_put_varint(out, num << 3 | 2);
    pb_put_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

/// `msg` with `f` applied to the varint at field `path` (nested
/// length-delimited fields, then the varint's own number), everywhere it
/// occurs.
fn pb_map_varint(msg: &[u8], path: &[u64], f: &dyn Fn(u64) -> u64) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(msg.len());
    let mut pos = 0;
    while let Some(fl) = pb_field(msg, &mut pos)? {
        match path {
            [n] if fl.num == *n && fl.wire == 0 => pb_varint_field(&mut out, fl.num, f(fl.int)),
            [n, rest @ ..] if fl.num == *n && fl.wire == 2 && !rest.is_empty() => {
                pb_bytes(&mut out, fl.num, &pb_map_varint(fl.data, rest, f)?)
            }
            _ => out.extend_from_slice(fl.raw),
        }
    }
    Ok(out)
}

/// The recognizer's character list: a PaddleOCR dictionary (one character
/// per line) or the model's inference.yml (its PostProcess
/// `character_dict` list).
fn load_dict(path: &Path) -> Result<Vec<char>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let dict = parse_dict(&text);
    if dict.is_empty() {
        bail!("{} holds no characters", path.display());
    }
    Ok(dict)
}

fn parse_dict(text: &str) -> Vec<char> {
    // One entry per character; a malformed entry still takes its class
    // slot (as U+FFFD, never kept) so the rest stay aligned.
    let entry = |s: &str| {
        let mut it = s.chars();
        match (it.next(), it.next()) {
            (Some(c), None) => c,
            _ => '\u{FFFD}',
        }
    };
    let lines: Vec<&str> = text.lines().collect();
    let Some(head) = lines.iter().position(|l| l.trim_start().starts_with("character_dict:")) else {
        return lines.iter().map(|l| entry(l)).collect();
    };
    let indent = lines[head].len() - lines[head].trim_start().len();
    let mut dict = Vec::new();
    for l in &lines[head + 1..] {
        let body = l.trim_start();
        let Some(item) = body.strip_prefix("- ") else {
            break;
        };
        if l.len() - body.len() < indent {
            break;
        }
        dict.push(entry(&yaml_scalar(item)));
    }
    dict
}

/// A YAML flow scalar as PyYAML writes the dictionary: plain, 'single'
/// ('' = ') or "double" (backslash escapes).
fn yaml_scalar(s: &str) -> String {
    if let Some(inner) = s.strip_prefix('\'').and_then(|t| t.strip_suffix('\'')) {
        return inner.replace("''", "'");
    }
    let Some(inner) = s.strip_prefix('"').and_then(|t| t.strip_suffix('"')) else {
        return s.to_string();
    };
    let mut out = String::new();
    let mut it = inner.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let hex = |it: &mut std::str::Chars, n: usize| {
            let h: String = it.by_ref().take(n).collect();
            u32::from_str_radix(&h, 16).ok().and_then(char::from_u32).unwrap_or('\u{FFFD}')
        };
        match it.next() {
            Some('x') => out.push(hex(&mut it, 2)),
            Some('u') => out.push(hex(&mut it, 4)),
            Some('U') => out.push(hex(&mut it, 8)),
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('0') => out.push('\0'),
            Some('_') => out.push('\u{A0}'),
            Some('N') => out.push('\u{85}'),
            Some('L') => out.push('\u{2028}'),
            Some('P') => out.push('\u{2029}'),
            Some(c) => out.push(c),
            None => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_yaml_and_text_dictionaries() {
        let yml = "PreProcess:\n  transform_ops:\n  - KeepKeys:\n      keep_keys:\n      - image\n\
                   PostProcess:\n  name: CTCLabelDecode\n  character_dict:\n  - '!'\n  - ''''\n  - a\n  - \\\n  - \"\\u00e9\"\n  - ¢\n";
        assert_eq!(parse_dict(yml), vec!['!', '\'', 'a', '\\', 'é', '¢']);
        assert_eq!(parse_dict("a\nb\r\n \nxy\n"), vec!['a', 'b', ' ', '\u{FFFD}']);
    }

    #[test]
    fn ctc_decoding_collapses_repeats_and_folds_spaces() {
        // Classes: blank, 'H', 'i', ' '.
        let classes = vec!['\0', 'H', 'i', ' '];
        let step = |c: usize, p: f32| {
            let mut row = vec![(1.0 - p) / 3.0; 4];
            row[c] = p;
            row
        };
        // "HH_i  _ i" → "Hi i".
        let probs: Vec<f32> = [step(1, 0.9), step(1, 0.9), step(0, 0.9), step(2, 0.8), step(3, 0.9), step(3, 0.9), step(0, 0.9), step(3, 0.9), step(2, 0.7)]
            .concat();
        let (text, conf) = ctc_decode(&probs, &classes);
        assert_eq!(text, "Hi i");
        assert!(conf > 0.7 && conf < 0.9);
    }

    /// A minimal ONNX-like protobuf: graph { initializer W [2, 4],
    /// initializer b [4], initializer other [3], output { type { tensor {
    /// shape { dim 1, dim 4 } } } } }.
    fn tiny_model() -> Vec<u8> {
        let tensor = |dims: &[u64], vals: &[f32]| {
            let mut t = Vec::new();
            for &d in dims {
                pb_varint_field(&mut t, 1, d);
            }
            pb_varint_field(&mut t, 2, 1);
            pb_bytes(&mut t, 8, b"t");
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            pb_bytes(&mut t, 9, &raw);
            t
        };
        let mut shape = Vec::new();
        for d in [1u64, 4] {
            let mut dim = Vec::new();
            pb_varint_field(&mut dim, 1, d);
            pb_bytes(&mut shape, 1, &dim);
        }
        let mut tt = Vec::new();
        pb_varint_field(&mut tt, 1, 1);
        pb_bytes(&mut tt, 2, &shape);
        let mut ty = Vec::new();
        pb_bytes(&mut ty, 1, &tt);
        let mut vi = Vec::new();
        pb_bytes(&mut vi, 1, b"out");
        pb_bytes(&mut vi, 2, &ty);
        let mut graph = Vec::new();
        pb_bytes(&mut graph, 5, &tensor(&[2, 4], &[0., 1., 2., 3., 10., 11., 12., 13.]));
        pb_bytes(&mut graph, 5, &tensor(&[4], &[0.5, 1.5, 2.5, 3.5]));
        pb_bytes(&mut graph, 5, &tensor(&[3], &[7., 8., 9.]));
        pb_bytes(&mut graph, 12, &vi);
        let mut model = Vec::new();
        pb_varint_field(&mut model, 1, 6);
        pb_bytes(&mut model, 7, &graph);
        model
    }

    /// Fields `num` of the graph of `model`.
    fn graph_fields(model: &[u8], num: u64) -> Vec<Vec<u8>> {
        let mut pos = 0;
        let mut out = Vec::new();
        while let Some(f) = pb_field(model, &mut pos).unwrap() {
            if f.num == 7 {
                let mut gp = 0;
                while let Some(g) = pb_field(f.data, &mut gp).unwrap() {
                    if g.num == num {
                        out.push(g.data.to_vec());
                    }
                }
            }
        }
        out
    }

    fn tensor_parts(t: &[u8]) -> (Vec<u64>, Vec<f32>) {
        let (mut dims, mut vals) = (Vec::new(), Vec::new());
        let mut pos = 0;
        while let Some(f) = pb_field(t, &mut pos).unwrap() {
            match f.num {
                1 => dims.push(f.int),
                9 => vals = f.data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
                _ => {}
            }
        }
        (dims, vals)
    }

    fn output_dims(model: &[u8]) -> Vec<u64> {
        let found = std::cell::RefCell::new(Vec::new());
        for vi in graph_fields(model, 12) {
            pb_map_varint(&vi, &[2, 1, 2, 1, 1], &|v| {
                found.borrow_mut().push(v);
                v
            })
            .unwrap();
        }
        found.into_inner()
    }

    #[test]
    fn slices_the_classifier_columns_and_declared_shapes() {
        let model = tiny_model();
        let out = slice_classifier(&model, 4, &[0, 2]).unwrap().unwrap();
        let tensors: Vec<_> = graph_fields(&out, 5).iter().map(|t| tensor_parts(t)).collect();
        assert_eq!(
            tensors,
            vec![
                (vec![2, 2], vec![0., 2., 10., 12.]),
                (vec![2], vec![0.5, 2.5]),
                (vec![3], vec![7., 8., 9.]),
            ]
        );
        // The declared output dim 4 is now 2; dim 1 untouched.
        assert_eq!(output_dims(&model), vec![1, 4]);
        assert_eq!(output_dims(&out), vec![1, 2]);
        // No classifier of that width: untouched.
        assert!(slice_classifier(&model, 5, &[0]).unwrap().is_none());
    }

    #[test]
    fn db_finds_unclipped_lines() {
        // One 20x4 kernel at (10, 8) in a 64x32 map, scale 2.
        let (w, h) = (64, 32);
        let mut prob = vec![0.0f32; w * h];
        for y in 8..12 {
            for x in 10..30 {
                prob[y * w + x] = 0.9;
            }
        }
        // Speckle: too thin.
        prob[2 * w + 50] = 0.9;
        let lines = db_lines(&prob, w, h, (2.0, 2.0), (128, 64));
        assert_eq!(lines.len(), 1);
        let l = lines[0];
        // Kernel 19x3 (pixel centers), d = 19*3*1.4/44 ≈ 1.81.
        assert_eq!((l.x, l.y), (16, 12));
        assert_eq!((l.x + l.w, l.y + l.h), (62, 26));
    }

    fn ln(x: u32, y: u32, w: u32, h: u32) -> Line {
        Line { x, y, w, h }
    }

    #[test]
    fn joins_line_pieces_but_not_neighbouring_labels() {
        let lines = vec![
            // Two pieces of one line, the second slightly overlapping.
            ln(603, 246, 213, 24),
            ln(388, 244, 228, 30),
            // A short lowercase word ending the line above it.
            ln(1391, 859, 22, 24),
            ln(360, 848, 1024, 42),
            // Dialogue line and buttons on its row.
            ln(44, 558, 674, 33),
            ln(897, 575, 132, 32),
            ln(1094, 576, 67, 28),
            // Menu labels 0.7 heights apart.
            ln(959, 352, 135, 21),
            ln(1109, 352, 110, 21),
        ];
        assert_eq!(
            join_pieces(lines),
            vec![
                ln(388, 244, 428, 30),
                ln(959, 352, 135, 21),
                ln(1109, 352, 110, 21),
                ln(44, 558, 674, 33),
                ln(897, 575, 132, 32),
                ln(1094, 576, 67, 28),
                ln(360, 848, 1053, 42),
            ]
        );
    }

    #[test]
    fn pads_lines_within_the_image() {
        assert_eq!(ln(100, 50, 400, 30).padded(1000), ln(91, 50, 418, 30));
        assert_eq!(ln(5, 50, 990, 30).padded(1000), ln(0, 50, 1000, 30));
    }

    #[test]
    fn detector_input_is_aligned_and_bounded() {
        assert_eq!(det_size(1920, 1080), ((960, 540), (960, 544)));
        assert_eq!(det_size(3840, 2160), ((960, 540), (960, 544)));
        assert_eq!(det_size(640, 480), ((640, 480), (640, 480)));
        assert_eq!(det_size(640, 30), ((1365, 64), (1376, 64)));
        assert_eq!(det_size(10, 10), ((64, 64), (64, 64)));
    }

    #[test]
    fn detector_input_averages_and_normalizes() {
        // 4x2 → 2x1: each output pixel averages a 2x2 block.
        let mut img = RgbaImage::new(4, 2);
        for x in 0..4 {
            img.put_pixel(x, 0, image::Rgba([255, 255, 255, 255]));
            img.put_pixel(x, 1, image::Rgba(if x < 2 { [0, 0, 0, 255] } else { [255, 0, 0, 255] }));
        }
        let mut buf = vec![9.0; 3 * 4 * 2];
        det_input(&img, (2, 1), (4, 2), &mut buf);
        let norm = |v: f32, c: usize| (v - DET_MEAN[c]) / DET_STD[c];
        let close = |a: f32, b: f32| (a - b).abs() < 1e-4;
        // Plane 0 = B, 2 = R.
        assert!(close(buf[0], norm(0.5, 0)));
        assert!(close(buf[1], norm(0.5, 0)));
        assert!(close(buf[2 * 8], norm(0.5, 2)));
        assert!(close(buf[2 * 8 + 1], norm(1.0, 2)));
        // Padding.
        assert_eq!(buf[2], 0.0);
        assert_eq!(buf[4], 0.0);
    }
}
