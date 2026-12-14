//! `translate test-cast VIDEO...`: the dub cast's speaker pipeline, offline,
//! on recorded gameplay. ffmpeg decodes frames (raw RGBA); each new screen
//! text, once stable, goes through the real OCR → line merge → translation
//! (speaker + name plate) → identity / rename / gender steps (identity.rs),
//! as the daemon's cast observer runs them. No dubbing, no TTS, no
//! network: voices come from the built-in catalog, and casts go to
//! --cast-dir (default: a new temp dir), never the user's. Several videos
//! run as one session, in order (a game played on). Prints a timeline and
//! the final cast — game text included: a dev tool for local test media.

use crate::cast::{self, CastFile, Traits, Verdict};
use crate::identity;
use crate::{config, decide, dub, ocr, overlay, translate};
use anyhow::{Context, Result, bail};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "usage: translate test-cast VIDEO... [--every SECS] [--from SECS] [--to SECS] \
[--cast-dir DIR] [--game KEY] [--lang ja|en] [--no-llm] [--no-vision] [--look-same] [--same-llm] \
[--look-all] [--no-intros] [--baseline] [--out FILE.jsonl]";

struct Opts {
    videos: Vec<String>,
    every: f64,
    from: f64,
    to: Option<f64>,
    cast_dir: Option<PathBuf>,
    game: String,
    lang: Option<String>,
    no_llm: bool,
    no_vision: bool,
    look_same: bool,
    no_intros: bool,
    same_llm: bool,
    look_all: bool,
    baseline: bool,
    out: Option<PathBuf>,
}

fn parse(args: &[String]) -> Result<Opts> {
    let mut o = Opts {
        videos: Vec::new(),
        every: 0.5,
        from: 0.0,
        to: None,
        cast_dir: None,
        game: "test-cast".into(),
        lang: None,
        no_llm: false,
        no_vision: false,
        look_same: false,
        no_intros: false,
        same_llm: false,
        look_all: false,
        baseline: false,
        out: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().with_context(|| format!("{a} needs a value\n{USAGE}"));
        match a.as_str() {
            "--every" => o.every = val()?.parse().context("--every SECS")?,
            "--from" => o.from = val()?.parse().context("--from SECS")?,
            "--to" => o.to = Some(val()?.parse().context("--to SECS")?),
            "--cast-dir" => o.cast_dir = Some(val()?.into()),
            "--game" => o.game = val()?.clone(),
            "--lang" => o.lang = Some(val()?.clone()),
            "--out" => o.out = Some(val()?.into()),
            "--no-llm" => o.no_llm = true,
            "--no-vision" => o.no_vision = true,
            "--look-same" => o.look_same = true,
            "--no-intros" => o.no_intros = true,
            "--same-llm" => o.same_llm = true,
            "--look-all" => o.look_all = true,
            "--baseline" => o.baseline = true,
            "-h" | "--help" => bail!("{USAGE}"),
            s if s.starts_with("--") => bail!("unknown option {s}\n{USAGE}"),
            _ => o.videos.push(a.clone()),
        }
    }
    if o.videos.is_empty() {
        bail!("{USAGE}");
    }
    if !(o.every > 0.0) {
        bail!("--every must be > 0");
    }
    Ok(o)
}

struct Oracles<'a> {
    mt: Option<&'a dyn translate::Translator>,
    decider: Option<Arc<decide::Decider>>,
    frame: Arc<image::RgbaImage>,
}

impl identity::Oracles for Oracles<'_> {
    fn complete(&self, system: &str, user: &str, max_tokens: usize) -> Option<String> {
        let t = Instant::now();
        let r = self.mt?.complete(system, user, max_tokens);
        eprintln!("    (llm {} ms)", t.elapsed().as_millis());
        r.ok()
    }

    fn decider(&self) -> Option<Arc<decide::Decider>> {
        self.decider.clone()
    }

    fn frame(&self) -> Option<Arc<image::RgbaImage>> {
        Some(Arc::clone(&self.frame))
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let opts = parse(args)?;
    let dir = opts
        .cast_dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join(format!("translate-test-cast-{}", std::process::id())));
    std::fs::create_dir_all(&dir).context("create the cast dir")?;
    cast::set_dir_override(dir.clone());
    println!("casts in {} (game key {})", dir.display(), opts.game);
    let cfg = config::load();
    let lang = match opts.lang.as_deref() {
        Some("en") => "en",
        Some("ja") => "ja",
        Some(other) => bail!("--lang {other}: ja or en"),
        None if cfg.ocr.language == "en" => "en",
        None => "ja",
    };
    let mut ocr_cfg = cfg.ocr.clone();
    ocr_cfg.language = lang.to_string();
    let t = Instant::now();
    let ocr = ocr::build(&ocr_cfg).context("OCR backend")?;
    println!("OCR ({lang}) in {:?}", t.elapsed());
    let mt = if lang == "ja" || !opts.no_llm {
        let t = Instant::now();
        let mt = translate::build(&cfg.translation).context("LLM")?;
        mt.set_glossary(&cfg.glossary);
        println!("LLM in {:?}", t.elapsed());
        Some(mt)
    } else {
        None
    };
    let decider = if opts.no_vision { None } else { load_decider(&cfg) };
    let voices = dub::builtin_voices();
    let voice_name = |id: &str| voices.iter().find(|v| v.id == id).map_or("?".to_string(), |v| v.name.clone());
    let mut file = cast::load(&opts.game);
    let mut engine = identity::Engine::new();
    engine.look_same = opts.look_same;
    engine.use_intros = !opts.no_intros;
    engine.same_llm = opts.same_llm;
    engine.look_all = opts.look_all;
    let mut base = Baseline::default();
    let mut out = match &opts.out {
        Some(p) => Some(std::fs::File::create(p).context("--out")?),
        None => None,
    };
    let min_conf = if lang == "en" { cfg.ocr.confidence_threshold.max(0.8) } else { cfg.ocr.confidence_threshold };
    let mut lines = 0usize;
    let mut voice_of: HashMap<String, String> = HashMap::new();
    let mut switches = 0usize;
    for (clip, video) in opts.videos.iter().enumerate() {
        let (w, h) = probe(video)?;
        println!("=== clip {clip}: {video} ({w}x{h}, every {}s)", opts.every);
        let mut ff = std::process::Command::new("ffmpeg");
        ff.args(["-v", "error", "-nostdin"]);
        if opts.from > 0.0 {
            ff.args(["-ss", &format!("{}", opts.from)]);
        }
        ff.args(["-i", video]);
        if let Some(to) = opts.to {
            ff.args(["-t", &format!("{}", (to - opts.from).max(0.0))]);
        }
        ff.args(["-vf", &format!("fps=1/{}", opts.every), "-f", "rawvideo", "-pix_fmt", "rgba", "-"]);
        let mut child = ff
            .stdout(std::process::Stdio::piped())
            .spawn()
            .context("run ffmpeg")?;
        let mut pipe = child.stdout.take().context("ffmpeg stdout")?;
        let mut buf = vec![0u8; w as usize * h as usize * 4];
        let (mut prev, mut done): (Option<u64>, Option<u64>) = (None, None);
        let mut k = 0u64;
        while pipe.read_exact(&mut buf).is_ok() {
            // ffmpeg's fps filter: frame k stands for t = (k + ½)·every.
            let t = opts.from + (k as f64 + 0.5) * opts.every;
            k += 1;
            let img = image::RgbaImage::from_raw(w, h, buf.clone()).context("frame")?;
            let mut boxes = ocr.run(&img)?;
            boxes.retain(|b| b.confidence >= min_conf);
            let boxes = ocr::merge_adjacent_lines(boxes);
            let src: Vec<&ocr::OcrBox> = boxes.iter().filter(|b| ocr::has_source_text(&b.text, lang)).collect();
            if src.is_empty() {
                prev = None;
                continue;
            }
            let mut hh = xxhash_rust::xxh3::Xxh3::new();
            for b in &src {
                hh.update(b.text.as_bytes());
                hh.update(b"\0");
            }
            let hash = hh.digest();
            // Like the daemon's stability gate: the same text twice in a row.
            let stable = prev == Some(hash);
            prev = Some(hash);
            if !stable || done == Some(hash) {
                continue;
            }
            done = Some(hash);
            let (plate, display, english, source) = if lang == "en" {
                let (plate, dialogue) = cast::en_plate(&boxes);
                let plate = plate.filter(|p| !p.trim().is_empty());
                let speaker = plate.clone().filter(|p| !cast::is_unknown_plate(p));
                let text = cast::en_dialogue_text(&boxes, &dialogue, speaker.as_deref()).trim().to_string();
                (plate, speaker, text.clone(), text)
            } else {
                let Some(mt) = mt.as_deref() else { unreachable!("built for ja") };
                let tr = Instant::now();
                let out = mt.translate(&boxes)?;
                eprintln!("    (translate {} ms)", tr.elapsed().as_millis());
                let speaker = mt.speaker(&boxes, &out).filter(|s| !s.trim().is_empty());
                let plate = mt.plate(&boxes).filter(|p| !p.trim().is_empty());
                let (text, _all, source) = overlay::dialogue_parts(&out, speaker.as_deref(), plate.as_deref());
                // Before plate keys, a plate was only found over the left
                // half of a 6+ character line.
                let speaker = if opts.baseline && !old_layout_plate(&boxes) { None } else { speaker };
                (plate, speaker, text, source)
            };
            if english.trim().is_empty() && source.trim().is_empty() {
                continue;
            }
            lines += 1;
            let frame = Arc::new(small(&img, cfg.decide.max_image_pixels));
            let oracles = Oracles {
                mt: if opts.no_llm { None } else { mt.as_deref() },
                decider: decider.clone(),
                frame,
            };
            let line = identity::Line {
                plate: plate.as_deref(),
                display: display.as_deref(),
                source: &source,
                english: &english,
            };
            let t0 = Instant::now();
            let (key, kind, verdict, evidence, structural) = if opts.baseline {
                let (key, verdict, structural) = base.observe(&mut file, &line, &oracles, &voices);
                (key, "baseline", verdict, String::new(), structural)
            } else {
                let o = engine.observe(&mut file, &line, &oracles, &voices, true);
                let structural = o.structural;
                (o.key, o.kind.label(), o.verdict, o.evidence, structural)
            };
            let ms = t0.elapsed().as_millis();
            if structural {
                cast::save(&opts.game, &file)?;
            }
            let voice = cast::voice_for(&file, key.as_deref(), &cfg.dub, &voices);
            if let Some(k) = &key {
                if let Some(old) = voice_of.insert(k.clone(), voice.clone()) {
                    if old != voice {
                        switches += 1;
                    }
                }
            }
            let (g, c) = verdict.as_ref().map_or(("-".to_string(), 0.0), |v| (v.gender.clone(), v.confidence));
            println!(
                "[{clip} {t:6.1}s] {} ({}) → {} [{kind}{}] {g} {c:.2} voice={} ({}) {ms}ms | {}",
                plate.as_deref().unwrap_or("-"),
                display.as_deref().unwrap_or("-"),
                key.as_deref().unwrap_or("narrator"),
                if matches!(kind, "renamed" | "new character") { "!" } else { "" },
                voice_name(&voice),
                voice,
                evidence
            );
            println!("      {} → {}", clip_text(&source, 60), clip_text(&english, 100));
            if let Some(f) = out.as_mut() {
                let rec = serde_json::json!({
                    "clip": clip, "t": t, "plate": plate, "display": display, "key": key,
                    "kind": kind, "gender": g, "confidence": c, "voice": voice,
                    "source": source, "english": english, "evidence": evidence, "ms": ms,
                });
                writeln!(f, "{rec}")?;
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    cast::save(&opts.game, &file)?;
    println!("\n=== {lines} lines, {switches} voice switches; final cast ({} characters):", file.characters.len());
    for (key, e) in &file.characters {
        let aka = cast::aliases_of(&file, key);
        let ev = engine.evidence(key).map(|e| format!(" {:+.2}", e.log_odds())).unwrap_or_default();
        println!(
            "  {key} = {} | {} {:.2}{ev} {} {} | voice {} ({}) | {} lines{}{}{}",
            e.name,
            if e.gender.is_empty() { "?" } else { &e.gender },
            e.gender_confidence,
            e.age,
            e.tone,
            voice_name(&e.voice_id),
            e.voice_id,
            e.lines_seen,
            if e.repicked { ", re-picked" } else { "" },
            if e.manual { ", manual" } else { "" },
            if aka.is_empty() { String::new() } else { format!(" | aka {}", aka.join(", ")) },
        );
    }
    Ok(())
}

fn clip_text(s: &str, max: usize) -> String {
    let s: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    match s.char_indices().nth(max) {
        Some((cut, _)) => format!("{}…", &s[..cut]),
        None => s,
    }
}

/// Video size via ffprobe.
fn probe(video: &str) -> Result<(u32, u32)> {
    let out = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", video])
        .output()
        .context("run ffprobe")?;
    let s = String::from_utf8_lossy(&out.stdout);
    let (w, h) = s.trim().split_once('x').context("ffprobe: no video size")?;
    Ok((w.trim().parse()?, h.trim().parse()?))
}

/// `img` scaled down to at most `max_pixels` pixels.
fn small(img: &image::RgbaImage, max_pixels: u32) -> image::RgbaImage {
    let (w, h) = img.dimensions();
    let px = w as u64 * h as u64;
    let max = (max_pixels as u64).max(1);
    if px <= max {
        return img.clone();
    }
    let f = (max as f64 / px as f64).sqrt();
    image::imageops::thumbnail(img, ((w as f64 * f) as u32).max(1), ((h as f64 * f) as u32).max(1))
}

fn load_decider(cfg: &config::Config) -> Option<Arc<decide::Decider>> {
    let d = &cfg.decide;
    if !d.enabled || d.model_dir.trim().is_empty() {
        println!("decision model: not configured");
        return None;
    }
    let cache_dir = if d.cache_dir.trim().is_empty() {
        directories::ProjectDirs::from("", "", "translate").map(|p| p.cache_dir().join("clef"))
    } else {
        Some(PathBuf::from(&d.cache_dir))
    };
    let opts = decide::DecideOptions {
        quant: decide::Quant::parse(&d.quant).unwrap_or(decide::Quant::Q4K),
        vision: true,
        max_image_pixels: d.max_image_pixels.max(1) as u64,
        cache_dir,
        ..Default::default()
    };
    let t = Instant::now();
    match decide::Decider::load(std::path::Path::new(&d.model_dir), opts) {
        Ok(dec) => {
            println!("decision model in {:?}", t.elapsed());
            Some(Arc::new(dec))
        }
        Err(e) => {
            println!("decision model failed: {e:#}");
            None
        }
    }
}

/// translate_llm's plate detection before plate keys: one plate-shaped
/// box just above the left half of a 6+ character line (or left of it).
fn old_layout_plate(boxes: &[ocr::OcrBox]) -> bool {
    let trim = |s: &str| s.trim().trim_matches(['【', '】', '［', '］', '〔', '〕', '《', '》', '[', ']', '"']).trim().to_string();
    let shaped = |b: &ocr::OcrBox| {
        let t = trim(&b.text);
        (1..=6).contains(&t.chars().count())
            && ocr::has_japanese(&t)
            && !t.chars().any(|c| c.is_ascii_alphanumeric() || "。、，,.！？!?「」『』（）()…‥：:".contains(c))
            && !ocr::is_vertical(b)
            && b.w <= b.h.saturating_mul(8)
    };
    let dialogue = |b: &ocr::OcrBox| b.text.chars().count() >= 6 && ocr::has_japanese(&b.text);
    let labels = |p: &ocr::OcrBox, d: &ocr::OcrBox| {
        let (px, py, pw, ph) = (p.x as i64, p.y as i64, p.w as i64, p.h as i64);
        let (dx, dy, dw) = (d.x as i64, d.y as i64, d.w as i64);
        let gap = dy - (py + ph);
        ((-ph / 2..=3 * ph).contains(&gap) && px < dx + dw / 2 && px + pw > dx - 4 * ph)
            || ((-ph / 2..=4 * ph).contains(&(dx - (px + pw))) && (py - dy).abs() <= ph)
    };
    let plates = boxes
        .iter()
        .filter(|p| shaped(p) && boxes.iter().any(|d| !shaped(d) && dialogue(d) && labels(p, d)))
        .count();
    plates == 1
}

/// The cast logic before plate keys, for comparison (--baseline):
/// characters keyed by the translator's romanization; a new name gets
/// LLM traits and one decision-model look (≥ 0.8 wins) on first sight,
/// retried while its gender is unknown (3 tries, 4 lines); the voice is
/// re-cast once only when an unknown gender becomes known.
#[derive(Default)]
struct Baseline {
    tries: HashMap<String, u32>,
    lines: HashMap<String, VecDeque<String>>,
}

impl Baseline {
    fn observe(
        &mut self,
        file: &mut CastFile,
        line: &identity::Line,
        o: &Oracles,
        voices: &[dub::VoiceInfo],
    ) -> (Option<String>, Option<Verdict>, bool) {
        let Some(name) = line.display.map(str::trim).filter(|d| !d.is_empty()) else {
            return (None, None, false);
        };
        // Old matching: same letters, case and punctuation aside.
        let want: String = name.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect();
        let key = file
            .characters
            .keys()
            .find(|k| k.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect::<String>() == want)
            .cloned()
            .unwrap_or_else(|| name.to_string());
        let own = self.lines.entry(key.clone()).or_default();
        let l = format!("{} → {}", line.source.trim(), line.english.trim());
        if !own.contains(&l) {
            own.push_back(l);
            if own.len() > 8 {
                own.pop_front();
            }
        }
        let entry = file.characters.get(&key).cloned();
        let needs = match &entry {
            None => true,
            Some(e) => !e.manual && e.lines_seen < 4 && (e.voice_id.is_empty() || e.gender.is_empty() || e.gender == "unknown"),
        };
        let tries = self.tries.entry(key.clone()).or_insert(0);
        let mut structural = false;
        if needs && *tries < 3 {
            *tries += 1;
            let lines: Vec<String> = own.iter().cloned().collect();
            let (system, user) = cast::traits_prompt(name, &lines);
            let mut traits = identity::Oracles::complete(o, &system, &user, 48)
                .and_then(|r| cast::parse_traits(&r))
                .unwrap_or_default();
            if let Some(d) = &o.decider {
                if let Some(p) = identity::look_gender(d, &o.frame, name, line.source) {
                    if p >= 0.8 {
                        traits.gender = "male".into();
                    } else if p <= 0.2 {
                        traits.gender = "female".into();
                    }
                }
            }
            let fresh = entry.as_ref().is_none_or(|e| e.gender.is_empty() || e.gender == "unknown");
            if entry.is_none() {
                cast::add_character(file, &key, name);
            }
            let known = matches!(traits.gender.as_str(), "male" | "female");
            if let Some(e) = file.characters.get_mut(&key) {
                if e.voice_id.is_empty() || (fresh && known) {
                    e.voice_id.clear();
                    e.repicked = false;
                    let v = Verdict { gender: if fresh { traits.gender.clone() } else { e.gender.clone() }, confidence: if known { 0.9 } else { 0.5 } };
                    cast::settle(file, &key, &v, &Traits { gender: String::new(), ..traits }, voices);
                    structural = true;
                }
            }
        }
        let e = file.characters.get_mut(&key);
        let verdict = e.map(|e| {
            e.lines_seen += 1;
            Verdict { gender: e.gender.clone(), confidence: e.gender_confidence }
        });
        (Some(key), verdict, structural)
    }
}
