// Wayland-native JP game text overlay.
// No args = daemon. With args = CLI to the daemon via $XDG_RUNTIME_DIR/translate.sock
// (a named pipe on Windows, see ipc/win32.rs).

mod audio;
mod autoregion;
#[cfg(unix)]
mod capture;
#[cfg(unix)]
mod capture_toplevel;
mod cast;
mod cast_test;
mod config;
mod decide;
mod dub;
mod hotkeys;
mod identity;
mod ipc;
mod model_download;
mod ocr;
mod ocr_en;
mod ocr_meiki;
mod overlay;
mod platform;
mod settings;
mod shortcuts;
mod sys;
mod textsel;
mod translate;
mod translate_llm;
mod tray;

use std::env;
use std::process::ExitCode;

type CliResult = Result<(), Box<dyn std::error::Error>>;

// The help text, with Windows wording where the Linux text names Linux
// tools. Picks the literal for this target, so `concat!` can use it.
#[cfg(unix)]
macro_rules! os_text {
    (unix: $unix:literal, windows: $windows:literal $(,)?) => {
        $unix
    };
}
#[cfg(windows)]
macro_rules! os_text {
    (unix: $unix:literal, windows: $windows:literal $(,)?) => {
        $windows
    };
}

const USAGE: &str = concat!("\
usage: translate [COMMAND]

", os_text!(unix: "\
Your keyboard shortcuts: `translate keys` (lists your Hyprland binds for
these commands and suggests binds for the ones without a key).
", windows: "\
Your keyboard shortcuts: `translate keys` (lists the hotkeys set in the
[hotkeys] section of config.toml).
"), "
  (no command)            start the daemon (overlay + tray); if one is
                          already running, re-register its tray icon

Daemon commands (* = starts the daemon if it isn't running):
", os_text!(unix: "  select                * drag-select a region (slurp; built in on X11), then
", windows: "  select                * drag-select a region with the mouse, then
"), "                          translate it
  auto                  * find the focused game window's dialogue box (watches
                          it for up to 6 s; whole window if none), then
                          translate it
  set-region X,Y WxH    * move the overlay to a global rect and translate it
  show                  * Active mode (capture + translate)
  toggle                * hide / restore the overlay
  frame                 * frame-only mode (border, no translations)
  capture               * force a fresh capture + translate
  profile NAME          * switch to profiles/NAME.toml
  ensure-tray           * re-register the tray icon
  hide                    hide the overlay
  clear                   clear translations (back to frame-only)
  peek [on|off]           hide the translations (source visible) while the
                          pipeline keeps running; no argument toggles. For a
                          hold key: bind press to `peek on`, release to
                          `peek off`
  select-text [on|off]    make the shown text selectable: drag across it to
                          copy that part (double-click: the word,
                          triple-click: the whole box). While it is on the
                          boxes take clicks instead of the game; no
                          argument toggles
  translation [on|off]    off = OCR only: show the text as read, untranslated,
                          and unload the translation model; no argument
                          toggles. Lasts until the config is next loaded
                          (`[translation] enabled` sets it for good)
  copy-jp                 copy the shown Japanese (all boxes, reading order)
  copy-en                 copy the shown English to the clipboard, marked
                          sensitive; fails if nothing is shown
  forget                  forget the session's names, context and cached
                          translations and dub audio (also done on profile
                          switch)
  dub                     print the dub (voice) mode: off, manual or auto
  dub off|manual|auto|toggle
                        * voice dubbing via ElevenLabs (cloud): off (default,
                          every session; nothing is sent), manual (only on
                          `read`) or auto (every new line). Each game's
                          characters get voices, kept in casts/ in the
                          config dir (only written while dub is on)
  read                    read the shown line aloud once (dub manual/auto)
  dub-voices              the voice list as JSON
  dub-preview VOICE_ID    speak a short sample in that voice (dub on only)
  reload                  re-read config.toml
  save-region             save the overlay's position as its initial position
  quit                    stop the daemon

Local commands:
", os_text!(unix: "  keys                    your Hyprland shortcuts for translate, plus
                          ready-to-paste binds for the rest (also: shortcuts)
", windows: "  keys                    your hotkeys for translate, from the [hotkeys]
                          section of config.toml (also: shortcuts)
"), "  settings                settings window (also downloads models)
  profiles                list profiles
", os_text!(unix: "  status [--json]         daemon status and file locations; --json prints one
                          line for a waybar custom module (return-type json)
", windows: "  status [--json]         daemon status and file locations; --json prints one
                          line of JSON for scripts
"), "  log                     print the daemon log path
  help                    this text
  version                 print the version

Dev tools:
  test [--ocr-only] [IMAGE...]
                          offline OCR (+ translation) of images; backends
", os_text!(unix: "                          load once (default /tmp/translate-ref.png)
", windows: "                          load once (default %TEMP%\\translate-ref.png)
"), "  test-poll [IMAGE]       OCR through synthetic overlay composites
  test-llm                translation latency benchmark
  test-session            name-memory / context walkthrough (in-memory only)
  test-stream X,Y WxH [SECONDS]
                          print live capture-stream events for a region
  test-auto [SECONDS]     detect the focused window's dialogue region
  test-platform [--at X,Y] [--shot X,Y WxH] [--watch SECONDS]
                          print what the window-system backend reports
  test-audio [SECONDS] [WAV]
                          transcribe live game audio (or a WAV file)
  test-dub --send [--voice ID] TEXT...
                          speak TEXT via ElevenLabs (sends it; costs credits)
  test-decide MODEL_DIR [IMAGE]
                          load the local decision model (Clef-flash) and
                          time a few decisions
  test-cast VIDEO... [--every SECS] [--cast-dir DIR] [--no-llm] [--no-vision]
                          who-speaks / voice-casting pipeline on recorded
                          gameplay (OCR, translation, renames, gender); no
                          dubbing or network; casts go to a temp dir unless
                          --cast-dir. More: test-cast --help
");

/// Default image for `test` and `test-poll`.
#[cfg(unix)]
fn default_ref_image() -> String {
    "/tmp/translate-ref.png".to_string()
}

/// Default image for `test` and `test-poll`: %TEMP% is per user here.
#[cfg(windows)]
fn default_ref_image() -> String {
    ipc::runtime_dir().join("translate-ref.png").display().to_string()
}

/// The `status` label for `ipc::endpoint()`, padded to the other labels.
const ENDPOINT_LABEL: &str = if cfg!(windows) { "pipe:  " } else { "socket:" };

fn run_select() -> CliResult {
    let Some(region) = platform::get().select_region().map_err(|e| format!("{e:#}"))? else {
        return Ok(()); // cancelled
    };
    ipc::send_cli(&format!("set-region {region}"))?;
    Ok(())
}

/// Offline OCR + MT against an image. No Wayland, no daemon.
fn run_test(paths: &[&str], ocr_only: bool) -> CliResult {
    use std::time::Instant;
    let cfg = config::load();
    let t0 = Instant::now();
    // "auto" is resolved per game by the daemon; the CLI test uses MeikiOCR
    // for it, like ocr::build does.
    let lang = if cfg.ocr.language == "en" { "en" } else { "ja" };
    let backend = ocr::build(&cfg.ocr).map_err(|e| format!("OCR backend: {e:#}"))?;
    println!("OCR backend built in {:?}", t0.elapsed());
    // English games aren't translated (dubbing reads the source).
    let mt = if ocr_only || lang == "en" {
        None
    } else {
        let t = Instant::now();
        let mt = translate::build(&cfg.translation).map_err(|e| format!("MT backend: {e:#}"))?;
        mt.set_glossary(&cfg.glossary);
        println!("MT backend built in {:?}", t.elapsed());
        Some(mt)
    };
    for path in paths {
        println!("=== {path}");
        let img = match image::open(path) {
            Ok(img) => img.to_rgba8(),
            Err(e) => {
                println!("  (skipped: {e})");
                continue;
            }
        };
        println!("  {}x{} pixels", img.width(), img.height());
        let t1 = Instant::now();
        let boxes = backend.run(&img).map_err(|e| format!("OCR: {e:#}"))?;
        let ocr_elapsed = t1.elapsed();
        println!("OCR done in {:?} — {} boxes", ocr_elapsed, boxes.len());
        for b in &boxes {
            println!(
                "  [{:.2}] {}x{}+{}+{:<4} {:?}",
                b.confidence, b.w, b.h, b.x, b.y, b.text
            );
        }

        // Same stages as the daemon: confidence filter → paragraph merge;
        // non-JP boxes ride along as context and come back as "".
        let mut merged: Vec<ocr::OcrBox> = boxes
            .into_iter()
            .filter(|b| b.confidence >= cfg.ocr.confidence_threshold)
            .collect();
        merged = ocr::merge_adjacent_lines(merged);
        for b in merged.iter().filter(|b| ocr::has_source_text(&b.text, lang)) {
            println!("  merged: {}x{}+{}+{} {:?}", b.w, b.h, b.x, b.y, b.text);
        }
        let Some(mt) = &mt else { continue };
        if !merged.iter().any(|b| ocr::has_source_text(&b.text, lang)) {
            println!("(no JP boxes to translate)");
            continue;
        }
        // Independent screenshots: no names/context carried between them.
        translate::reset_session();
        println!("Translating {} boxes...", merged.len());
        let t3 = Instant::now();
        let translated = mt.translate(&merged).map_err(|e| format!("MT: {e:#}"))?;
        let mt_elapsed = t3.elapsed();
        println!("Translation done in {:?}", mt_elapsed);
        for b in translated.iter().filter(|b| !b.translated.trim().is_empty()) {
            println!("  {:?}\n  -> {:?}\n", b.original, b.translated);
        }
        println!("Total: OCR {:?} + MT {:?} = {:?}",
            ocr_elapsed, mt_elapsed, ocr_elapsed + mt_elapsed);
    }
    Ok(())
}

/// Latency benchmark. build() loads the model and warms the prefix cache,
/// so the timed runs show steady-state latency. Runs 5-6 repeat earlier
/// lines to exercise the in-memory translation cache (see the log line).
/// Walks a short VN exchange through the translator to show name memory,
/// recent context and the translation memory; watch the stderr summary
/// lines ("N names, M ctx lines"). Also prints each run's dub speaker and
/// one cast trait inference (local LLM only). Nothing is persisted.
fn run_test_session() -> CliResult {
    use std::time::Instant;
    let cfg = config::load();
    let mt = translate::build(&cfg.translation).map_err(|e| format!("MT backend: {e:#}"))?;
    mt.set_glossary(&cfg.glossary);
    translate::reset_session();
    let plate = |t: &str| ocr::OcrBox { x: 164, y: 505, w: 51, h: 21, text: t.into(), confidence: 0.9 };
    let line = |t: &str| ocr::OcrBox { x: 92, y: 558, w: 906, h: 30, text: t.into(), confidence: 0.9 };
    let menu = |i: u32, t: &str| ocr::OcrBox { x: 600, y: 200 + 40 * i, w: 80, h: 20, text: t.into(), confidence: 0.9 };
    let a = vec![plate("晶也"), line("「雪菜、ごめんね。今日は行けないんだ」")];
    let runs: Vec<(&str, Vec<ocr::OcrBox>)> = vec![
        ("A first line", a.clone()),
        ("B reply", vec![plate("雪菜"), line("「ううん、気にしないで。晶也くん」")]),
        ("C name reuse", vec![plate("晶也"), line("「じゃあ、明日は雪菜の家に行くよ」")]),
        ("D no plate", vec![line("「おはよう。今日もいい天気だね。」")]),
        ("E repeat A", a.clone()),
        ("F menu", vec![menu(0, "はじめから"), menu(1, "つづきから"), menu(2, "コンフィグ"), menu(3, "ゲーム終了")]),
        ("G vertical", vec![ocr::OcrBox { x: 1200, y: 100, w: 30, h: 200, text: "ありがとう".into(), confidence: 0.9 }]),
    ];
    for (label, boxes) in runs.iter().chain(std::iter::once(&("H after reset", a))) {
        if label.starts_with('H') {
            translate::reset_session();
        }
        let t = Instant::now();
        match mt.translate(boxes) {
            Ok(out) => {
                println!("{label}: {:?}", t.elapsed());
                for b in &out {
                    println!("  {:?} -> {:?}", b.original, b.translated);
                }
                println!("  speaker: {:?}", mt.speaker(boxes, &out));
            }
            Err(e) => println!("{label}: ERROR: {e:#}"),
        }
    }
    // Dub casting: what the daemon asks for a new character's voice.
    let lines = vec!["「雪菜、ごめんね。今日は行けないんだ」".to_string()];
    let (system, user) = cast::traits_prompt("Akiya", &lines);
    let t = Instant::now();
    match mt.complete(&system, &user, 96) {
        Ok(reply) => {
            println!("traits (complete) in {:?}: {reply:?}", t.elapsed());
            println!("  parsed: {:?}", cast::parse_traits(&reply));
        }
        Err(e) => println!("traits (complete): ERROR: {e:#}"),
    }
    Ok(())
}

fn run_test_llm() -> CliResult {
    use std::time::Instant;
    let cfg = config::load();
    println!("model: {}", cfg.translation.model_path);
    let t = Instant::now();
    let mt = translate::build(&cfg.translation).map_err(|e| format!("MT backend: {e:#}"))?;
    mt.set_glossary(&cfg.glossary);
    println!("build (load + prefix warm-up): {:?}", t.elapsed());
    let samples: [&[&str]; 6] = [
        &["あ、それでね、本題なんだけど。今日発売の開桜グラフに…"],
        &["おはよう。今日もいい天気だね。"],
        &["ねえ、昨日の話の続きなんだけど、", "やっぱり私も一緒に行っていいかな？", "迷惑じゃなければだけど……"],
        &["セーブ", "ロード", "オプション", "タイトルへ戻る"],
        // Expected: 1 cached, 1 sent.
        &["ねえ、昨日の話の続きなんだけど、", "駅前で待ち合わせしようよ。"],
        // Expected: all cached (microseconds).
        &["おはよう。今日もいい天気だね。"],
    ];
    for (i, lines) in samples.iter().enumerate() {
        let boxes: Vec<ocr::OcrBox> = lines
            .iter()
            .enumerate()
            .map(|(j, text)| ocr::OcrBox {
                x: 0, y: 40 * j as u32, w: 400, h: 30,
                text: text.to_string(),
                confidence: 0.9,
            })
            .collect();
        let t = Instant::now();
        match mt.translate(&boxes) {
            Ok(out) => {
                println!("run {} ({} boxes): {:?}", i + 1, boxes.len(), t.elapsed());
                for b in &out {
                    println!("  {:?} -> {:?}", b.original, b.translated);
                }
            }
            Err(e) => println!("run {}: ERROR: {e:#}", i + 1),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// test-poll: can we OCR through our own translucent overlay?
// ---------------------------------------------------------------------------

/// OCR an image, composite synthetic overlay variants, re-OCR each. For
/// poking at whether we can poll through a translucent overlay.
fn run_test_poll(path: &str) -> CliResult {
    let cfg = config::load();
    println!("Loading {path}");
    let original = image::open(path)?.to_rgba8();
    println!("  {}x{}", original.width(), original.height());

    println!("\n=== Baseline OCR (clean image) ===");
    let backend = ocr::build(&cfg.ocr).map_err(|e| format!("OCR backend: {e:#}"))?;
    let baseline = backend.run(&original)?;
    println!("  {} boxes:", baseline.len());
    for b in &baseline {
        println!(
            "    [{:.2}] {}x{}+{}+{:<4} {:?}",
            b.confidence, b.w, b.h, b.x, b.y, b.text
        );
    }

    let jp_boxes: Vec<ocr::OcrBox> = baseline
        .iter()
        .cloned()
        .filter(|b| ocr::has_japanese(&b.text))
        .collect();
    println!("\n{} JP boxes", jp_boxes.len());
    for b in &jp_boxes {
        println!("  src {}x{} at ({},{}) — {:?}", b.w, b.h, b.x, b.y, b.text);
    }

    println!("\n=== bg-only ===");
    for alpha in [255u8, 200, 160, 120, 80, 40].iter().copied() {
        let img = composite_bg_only(&original, &jp_boxes, alpha);
        eval_variant(backend.as_ref(), &img, &jp_boxes, &format!("bg{alpha}"))?;
    }

    println!("\n=== bg + thick white bar ===");
    for alpha in [255u8, 200, 160, 120, 80, 40].iter().copied() {
        let img = composite_with_bar(&original, &jp_boxes, alpha, 0.6);
        eval_variant(backend.as_ref(), &img, &jp_boxes, &format!("thick{alpha}"))?;
    }

    println!("\n=== bg + thin white bar ===");
    for alpha in [255u8, 200, 160, 120, 80].iter().copied() {
        let img = composite_with_bar(&original, &jp_boxes, alpha, 0.25);
        eval_variant(backend.as_ref(), &img, &jp_boxes, &format!("thin{alpha}"))?;
    }

    println!("\n=== opaque overlay below source ===");
    let img = composite_below(&original, &jp_boxes);
    eval_variant(backend.as_ref(), &img, &jp_boxes, "below")?;

    println!("\n=== translucent text on bg=120 ===");
    for fg in [200u8, 160, 120, 80, 40].iter().copied() {
        let img = composite_translucent_text(&original, &jp_boxes, 120, fg, 0.25);
        eval_variant(backend.as_ref(), &img, &jp_boxes, &format!("ftxt{fg}"))?;
    }

    Ok(())
}

fn composite_translucent_text(
    img: &image::RgbaImage,
    boxes: &[ocr::OcrBox],
    bg_alpha: u8,
    fg_alpha: u8,
    bar_h_frac: f32,
) -> image::RgbaImage {
    let mut out = img.clone();
    for b in boxes {
        fill_alpha(&mut out, b.x, b.y, b.w, b.h, [0, 0, 0], bg_alpha);
        let bar_h = (b.h as f32 * bar_h_frac) as u32;
        let pad_x = (b.w as f32 * 0.08) as u32;
        let mid_y = b.y + b.h / 2;
        let y0 = mid_y.saturating_sub(bar_h / 2);
        let y1 = (mid_y + bar_h / 2).min(out.height());
        let x0 = b.x + pad_x;
        let x1 = (b.x + b.w).saturating_sub(pad_x).min(out.width());
        if x1 > x0 && y1 > y0 {
            fill_alpha(&mut out, x0, y0, x1 - x0, y1 - y0, [255, 255, 255], fg_alpha);
        }
    }
    out
}

/// Intersection area as a fraction of `src`'s area.
fn box_overlap_frac(src: &ocr::OcrBox, other: &ocr::OcrBox) -> f32 {
    let ax1 = src.x; let ay1 = src.y;
    let ax2 = src.x + src.w; let ay2 = src.y + src.h;
    let bx1 = other.x; let by1 = other.y;
    let bx2 = other.x + other.w; let by2 = other.y + other.h;
    let ix = ax1.max(bx1); let iy = ay1.max(by1);
    let jx = ax2.min(bx2); let jy = ay2.min(by2);
    if jx <= ix || jy <= iy { return 0.0; }
    let inter = (jx - ix) as f32 * (jy - iy) as f32;
    let src_area = (src.w * src.h) as f32;
    if src_area == 0.0 { 0.0 } else { inter / src_area }
}

fn eval_variant(
    backend: &dyn ocr::Ocr,
    img: &image::RgbaImage,
    sources: &[ocr::OcrBox],
    tag: &str,
) -> CliResult {
    // Private runtime dir, not world-readable /tmp: these are game frames.
    let path = ipc::runtime_dir().join(format!("translate-poll-{tag}.png"));
    img.save(&path).ok();
    let boxes = backend.run(img)?;
    let mut recovered = 0usize;
    let mut report = Vec::new();
    for src in sources {
        let mut best = 0.0f32;
        let mut best_text = String::new();
        for b in &boxes {
            if !ocr::has_japanese(&b.text) { continue; }
            let o = box_overlap_frac(src, b);
            if o > best { best = o; best_text = b.text.clone(); }
        }
        if best >= 0.3 { recovered += 1; }
        report.push(format!(
            "    src {:?} -> overlap {:.2}, found {:?}",
            src.text, best, best_text
        ));
    }
    println!(
        "  [{tag}] {} / {} sources recovered (≥30% overlap) — {}",
        recovered,
        sources.len(),
        path.display()
    );
    for r in &report { println!("{r}"); }
    Ok(())
}

fn composite_bg_only(
    img: &image::RgbaImage,
    boxes: &[ocr::OcrBox],
    alpha: u8,
) -> image::RgbaImage {
    let mut out = img.clone();
    for b in boxes { fill_alpha(&mut out, b.x, b.y, b.w, b.h, [0, 0, 0], alpha); }
    out
}

fn composite_with_bar(
    img: &image::RgbaImage,
    boxes: &[ocr::OcrBox],
    bg_alpha: u8,
    bar_h_frac: f32,
) -> image::RgbaImage {
    let mut out = img.clone();
    for b in boxes {
        fill_alpha(&mut out, b.x, b.y, b.w, b.h, [0, 0, 0], bg_alpha);
        let bar_h = (b.h as f32 * bar_h_frac) as u32;
        let pad_x = (b.w as f32 * 0.08) as u32;
        let mid_y = b.y + b.h / 2;
        let y0 = mid_y.saturating_sub(bar_h / 2);
        let y1 = (mid_y + bar_h / 2).min(out.height());
        let x0 = b.x + pad_x;
        let x1 = (b.x + b.w).saturating_sub(pad_x).min(out.width());
        if x1 > x0 && y1 > y0 {
            fill_alpha(&mut out, x0, y0, x1 - x0, y1 - y0, [255, 255, 255], 235);
        }
    }
    out
}

fn composite_below(img: &image::RgbaImage, boxes: &[ocr::OcrBox]) -> image::RgbaImage {
    let mut out = img.clone();
    for b in boxes {
        let y0 = (b.y + b.h + 4).min(out.height());
        let y1 = (b.y + b.h + 4 + b.h.max(24)).min(out.height());
        let x0 = b.x;
        let x1 = (b.x + b.w).min(out.width());
        if x1 > x0 && y1 > y0 {
            fill_alpha(&mut out, x0, y0, x1 - x0, y1 - y0, [0, 0, 0], 255);
            let bar_h = ((y1 - y0) as f32 * 0.5) as u32;
            let pad = (b.w as f32 * 0.08) as u32;
            let mid = (y0 + y1) / 2;
            let by0 = mid.saturating_sub(bar_h / 2);
            let by1 = (mid + bar_h / 2).min(out.height());
            let bx0 = b.x + pad;
            let bx1 = (b.x + b.w).saturating_sub(pad).min(out.width());
            if bx1 > bx0 && by1 > by0 {
                fill_alpha(&mut out, bx0, by0, bx1 - bx0, by1 - by0, [255, 255, 255], 235);
            }
        }
    }
    out
}

fn fill_alpha(img: &mut image::RgbaImage, x: u32, y: u32, w: u32, h: u32, rgb: [u8; 3], alpha: u8) {
    let x1 = (x + w).min(img.width());
    let y1 = (y + h).min(img.height());
    let a = alpha as f32 / 255.0;
    let inv = 1.0 - a;
    for yy in y..y1 {
        for xx in x..x1 {
            let dst = img.get_pixel_mut(xx, yy);
            dst[0] = (rgb[0] as f32 * a + dst[0] as f32 * inv) as u8;
            dst[1] = (rgb[1] as f32 * a + dst[1] as f32 * inv) as u8;
            dst[2] = (rgb[2] as f32 * a + dst[2] as f32 * inv) as u8;
        }
    }
}

// ---------------------------------------------------------------------------

fn main() -> ExitCode {
    sys::init_process();
    #[cfg(unix)]
    reexec_with_absolute_argv0();
    // mistral.rs captures CUDA graphs lazily (first use of each batch shape);
    // a capture fails — and poisons the CUDA context — whenever another
    // thread touches the GPU meanwhile (ORT OCR, Whisper, the decision
    // model all do). Graphs are ~15–25% faster decode but not worth a crash.
    if std::env::var_os("MISTRALRS_CUDA_GRAPHS").is_none() {
        // SAFETY: still single-threaded here (before any thread is spawned).
        unsafe { std::env::set_var("MISTRALRS_CUDA_GRAPHS", "0") };
    }
    // X11 works in pixels (capture, window geometry, the overlay's shape):
    // keep winit's logical px equal to them for the overlay window. The
    // settings window keeps the desktop's scale.
    #[cfg(unix)]
    {
        let settings = std::env::args().nth(1).is_some_and(|a| a == "settings");
        const SCALE: &str = "WINIT_X11_SCALE_FACTOR";
        const SCALE_IS_OURS: &str = "TRANSLATE_X11_SCALE_SET";
        if settings {
            // Opened from the daemon's tray: don't inherit its pixel scale.
            if std::env::var_os(SCALE_IS_OURS).is_some() {
                // SAFETY: as above.
                unsafe { std::env::remove_var(SCALE) };
            }
        } else if std::env::var_os(SCALE).is_none() {
            // SAFETY: as above.
            unsafe {
                std::env::set_var(SCALE, "1");
                std::env::set_var(SCALE_IS_OURS, "1");
            }
        }
    }
    // The X11 backend inside a Wayland session (XWayland, see
    // platform::choose): the overlay has to be an X11 window, and the
    // window library goes for Wayland as long as this is set.
    #[cfg(unix)]
    {
        let daemon = std::env::args().len() == 1;
        if daemon && platform::get().name() == "x11" && std::env::var_os("WAYLAND_DISPLAY").is_some() {
            // SAFETY: as above (choosing the backend starts no thread).
            unsafe { std::env::remove_var("WAYLAND_DISPLAY") };
        }
    }
    // Privacy: never install a log/tracing subscriber (no env_logger, no
    // mistralrs `.with_logging()`). iced_graphics trace-logs every rendered
    // string and mistralrs logs prompts — a subscriber would put OCR text
    // and translations in the log.
    //
    // The default hook prints the panic payload, and slicing panics embed
    // the string being sliced (OCR text) — log the location only.
    std::panic::set_hook(Box::new(|info| match info.location() {
        Some(l) => eprintln!("translate: panic at {}:{}", l.file(), l.line()),
        None => eprintln!("translate: panic"),
    }));
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("translate: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Run a command the way the CLI would (`translate <command>`), for
/// hotkeys. Output goes where the CLI's would (the daemon log).
#[allow(dead_code)] // Called by the Windows hotkeys (hotkeys/win32.rs).
pub(crate) fn run_command(command: &str) {
    let args: Vec<String> = command.split_whitespace().map(String::from).collect();
    if args.is_empty() {
        return; // never start a second daemon
    }
    if let Err(e) = run(&args) {
        eprintln!("translate: {e}");
    }
}

fn run(args: &[String]) -> Result<ExitCode, Box<dyn std::error::Error>> {
    if args.is_empty() {
        return run_daemon();
    }
    match args[0].as_str() {
        "help" | "--help" | "-h" => print!("{USAGE}"),
        "version" | "--version" | "-V" => println!("translate {}", env!("CARGO_PKG_VERSION")),
        "profiles" => {
            let names = config::list_profiles();
            if names.is_empty() {
                println!("(no profiles — drop TOML files in {})", config::profiles_dir().display());
            } else {
                for n in names {
                    println!("{n}");
                }
            }
        }
        "settings" => {
            settings::run()?;
        }
        "log" => {
            println!("{}", ipc::log_path().display());
        }
        "keys" | "shortcuts" => print!("{}", shortcuts::report()),
        "select" => {
            run_select()?;
        }
        "test" => {
            let ocr_only = args[1..].iter().any(|a| a == "--ocr-only");
            let mut paths: Vec<&str> =
                args[1..].iter().map(String::as_str).filter(|a| *a != "--ocr-only").collect();
            let default_ref = default_ref_image();
            if paths.is_empty() {
                paths.push(&default_ref);
            }
            run_test(&paths, ocr_only)?;
        }
        "test-poll" => {
            let default_ref = default_ref_image();
            let img_path = args.get(1).unwrap_or(&default_ref);
            run_test_poll(img_path)?;
        }
        "test-llm" => {
            run_test_llm()?;
        }
        "test-session" => {
            run_test_session()?;
        }
        "test-stream" => {
            platform::debug_stream_cli(&args[1..]).map_err(|e| format!("{e:#}"))?;
        }
        "test-platform" => {
            platform::debug_platform_cli(&args[1..]).map_err(|e| format!("{e:#}"))?;
        }
        "test-auto" => {
            autoregion::debug_cli(&args[1..]).map_err(|e| format!("{e:#}"))?;
        }
        "test-audio" => {
            audio::debug_cli(&args[1..]).map_err(|e| format!("{e:#}"))?;
        }
        "test-dub" => {
            dub::debug_cli(&args[1..]).map_err(|e| format!("{e:#}"))?;
        }
        "test-decide" => {
            decide::debug_cli(&args[1..]).map_err(|e| format!("{e:#}"))?;
        }
        "test-cast" => {
            cast_test::run(&args[1..]).map_err(|e| format!("{e:#}"))?;
        }
        "status" if args.get(1).is_some_and(|a| a == "--json") => {
            println!("{}", status_json());
        }
        "status" => {
            if ipc::is_daemon_running() {
                println!("daemon: running");
                if let Some(Ok(json)) = ipc::query_status() {
                    print_live_status(&json);
                }
                println!("{ENDPOINT_LABEL} {}", ipc::endpoint());
                println!("log:    {}", ipc::log_path().display());
                println!("config: {}", config::config_path().display());
                println!("profiles in: {}", config::profiles_dir().display());
                let profiles = config::list_profiles();
                if !profiles.is_empty() {
                    println!("known profiles: {}", profiles.join(", "));
                }
            } else {
                println!("daemon: not running");
                println!("config: {}", config::config_path().display());
            }
        }
        // Nothing can be played here: refuse before anything is sent (and
        // before a daemon is started for it).
        "dub" if args.len() == 2 && matches!(args[1].as_str(), "manual" | "auto" | "toggle") && !dub::supported() => {
            eprintln!("translate: {}", dub::UNSUPPORTED);
            return Ok(ExitCode::FAILURE);
        }
        // `dub toggle` (for a bind): off → auto, manual/auto → off. The mode
        // lives in the daemon for this session only.
        "dub" if args.len() == 2 && args[1] == "toggle" => {
            let current = match ipc::send_query("dub")? {
                Some(Ok(mode)) => mode.trim().to_string(),
                _ => "off".to_string(),
            };
            let next = if current.starts_with("off") { "dub auto" } else { "dub off" };
            match ipc::send_cli(next)? {
                ipc::Sent::Delivered => println!("{}", &next[4..]),
                ipc::Sent::NotRunning => println!("off (daemon not running)"),
            }
        }
        _ if ipc::IpcCommand::parse(&args.join(" ")).is_some_and(|c| c.is_query()) => {
            match ipc::send_query(&args.join(" "))? {
                Some(Ok(payload)) => {
                    if !payload.is_empty() {
                        println!("{payload}");
                    }
                }
                Some(Err(msg)) => {
                    eprintln!("translate: {msg}");
                    return Ok(ExitCode::FAILURE);
                }
                // Dubbing is off in every new session.
                None if args.len() == 1 && args[0] == "dub" => {
                    println!("off (daemon not running)");
                }
                None => {
                    eprintln!("translate: daemon not running");
                    return Ok(ExitCode::FAILURE);
                }
            }
        }
        _ => {
            let cmd = args.join(" ");
            match ipc::send_cli(&cmd)? {
                ipc::Sent::Delivered => {
                    // So `translate quit && translate` restarts cleanly.
                    if args[0] == "quit"
                        && !ipc::wait_daemon_exit(std::time::Duration::from_secs(5))
                    {
                        eprintln!("translate: daemon still shutting down");
                    }
                }
                ipc::Sent::NotRunning => {
                    eprintln!("translate: daemon not running");
                    // Already in the requested state: not an error.
                    let already = matches!(args[0].as_str(), "quit" | "hide" | "clear" | "forget" | "peek" | "select-text")
                        || cmd == "dub off";
                    if !already {
                        return Ok(ExitCode::FAILURE);
                    }
                }
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// `status --json`: the daemon's answer, or a stand-in when it isn't up.
/// Never spawns a daemon. Shaped for a waybar custom module (`text`,
/// `tooltip`, `class`), so it always prints exactly one JSON line; when
/// no daemon runs, `text` is empty, which hides the module.
fn status_json() -> String {
    let stand_in = |mode: &str, text: &str, tooltip: &str| {
        serde_json::json!({
            "running": mode != "stopped",
            "mode": mode,
            // Off in every new session.
            "dub": "off",
            "text": text,
            "tooltip": tooltip,
            "class": mode,
        })
        .to_string()
    };
    match ipc::query_status() {
        Some(Ok(json)) => json,
        Some(Err(e)) => stand_in("unknown", "TL ?", &shortcuts::markup_escape(&format!("translate: {e}"))),
        None if ipc::daemon_starting() => stand_in("starting", "TL ...", "translate: starting"),
        None => stand_in("stopped", "", "translate: not running"),
    }
}

/// The live part of plain `status`, from the daemon's status JSON.
fn print_live_status(json: &str) {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else {
        return;
    };
    let field = |k: &str| match v.get(k) {
        None | Some(serde_json::Value::Null) => "-".to_string(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    };
    let paused = if v["paused"] == true { " (paused: game window unfocused)" } else { "" };
    println!("mode:   {}{paused}", field("mode"));
    println!("output: {}", field("output"));
    println!("model:  {}", field("model"));
    println!("ocr:    {} (vertical: {})", field("ocr"), field("vertical"));
    println!("last frame: {} ms (OCR + MT)", field("last_latency_ms"));
    println!("vram:   {} MiB", field("vram_mib"));
    println!("subtitles: {}", field("audio"));
    let speaking = if v["speaking"] == true { ", speaking" } else { "" };
    println!("dub:    {}{speaking} ({} characters sent this session)", field("dub"), field("dub_chars"));
    println!("decision model: {}", field("decide"));
}

/// ORT resolves libonnxruntime_providers_*.so relative to argv[0], and
/// Hyprland binds run a bare `translate` (found via PATH), which would make
/// it search the cwd. Re-exec once with an absolute argv[0]; exec only
/// returns on failure, in which case carry on as-is. Must run before any
/// thread or fd exists.
#[cfg(unix)]
fn reexec_with_absolute_argv0() {
    use std::os::unix::process::CommandExt;
    let mut args = env::args_os();
    let Some(argv0) = args.next() else {
        return;
    };
    if argv0.as_encoded_bytes().contains(&b'/') {
        return;
    }
    let Ok(exe) = env::current_exe() else {
        return;
    };
    let _ = std::process::Command::new(&exe).arg0(&exe).args(args).exec();
}

fn run_daemon() -> Result<ExitCode, Box<dyn std::error::Error>> {
    match ipc::start_daemon_listener() {
        Ok(true) => {
            overlay::run()?;
            Ok(ExitCode::SUCCESS)
        }
        Ok(false) => {
            // Daemon up: nudge the tray in case bar started after the daemon.
            println!("translate: daemon already running");
            println!("  {ENDPOINT_LABEL} {}", ipc::endpoint());
            println!("  log:    {}", ipc::log_path().display());
            println!("  re-registering tray…");
            if let Err(e) = ipc::send_cli("ensure-tray") {
                eprintln!("  failed to send ensure-tray: {e}");
            }
            if cfg!(windows) {
                // Windows PowerShell 5.1 has no `&&`.
                println!("  tip: run `translate quit`, then `translate`, for a clean restart");
            } else {
                println!("  tip: `translate quit && translate` for a clean restart");
            }
            Ok(ExitCode::SUCCESS)
        }
        // Bail before any window exists: an overlay without a socket
        // can't be controlled or quit.
        Err(e) => Err(format!("cannot start daemon: {e}").into()),
    }
}
