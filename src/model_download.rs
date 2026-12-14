// HTTP model downloader with streaming progress.

use anyhow::{Context, Result, anyhow};
use futures::StreamExt;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::{Mutex, atomic::{AtomicBool, Ordering}};
use tokio::io::AsyncWriteExt;

#[derive(Debug, Clone)]
pub enum DownloadMsg {
    Progress { bytes: u64, total: Option<u64> },
    Done(Vec<PathBuf>),
    Error(String),
}

pub struct ModelPreset {
    pub label: &'static str,
    pub files: &'static [PresetFile],
    pub approx_size: u64,
    #[allow(dead_code)]
    pub kind: ModelKind,
}

#[derive(Debug, Clone, Copy)]
pub struct PresetFile {
    pub url: &'static str,
    pub relative_path: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum ModelKind {
    Llm,
    Ocr,
}

pub fn presets() -> &'static [ModelPreset] {
    &[
        ModelPreset {
            // Japanese-tuned Qwen3-8B: faster and lighter than Qwen3-14B with
            // better JA→EN output. (The 3B shisa can't follow the multi-box
            // [N] prompt format.)
            label: "shisa-v2.1-qwen3-8B  Q4_K_M  (≈5 GB — JP-tuned, light)",
            files: &[PresetFile {
                url: "https://huggingface.co/mradermacher/shisa-v2.1-qwen3-8b-GGUF/resolve/main/shisa-v2.1-qwen3-8b.Q4_K_M.gguf",
                relative_path: "shisa-v2.1-qwen3-8b.Q4_K_M.gguf",
            }],
            approx_size: 5_000_000_000,
            kind: ModelKind::Llm,
        },
        ModelPreset {
            label: "Qwen3-8B  Q4_K_M  (≈5 GB)",
            files: &[PresetFile {
                url: "https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF/resolve/main/Qwen_Qwen3-8B-Q4_K_M.gguf",
                relative_path: "Qwen3-8B-Q4_K_M.gguf",
            }],
            approx_size: 5_000_000_000,
            kind: ModelKind::Llm,
        },
        ModelPreset {
            label: "Qwen3-14B  Q4_K_M  (≈9 GB)",
            files: &[PresetFile {
                url: "https://huggingface.co/bartowski/Qwen_Qwen3-14B-GGUF/resolve/main/Qwen_Qwen3-14B-Q4_K_M.gguf",
                relative_path: "Qwen3-14B-Q4_K_M.gguf",
            }],
            approx_size: 9_000_000_000,
            kind: ModelKind::Llm,
        },
        ModelPreset {
            // MoE: 30B total params, 3B active per token — decodes at ~8B
            // speeds while reasoning at near-32B quality. Best latency/quality
            // tradeoff for an interactive overlay on 24GB.
            label: "Qwen3-30B-A3B  Q4_K_M  (≈18 GB — MoE, fast + smart)",
            files: &[PresetFile {
                url: "https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF/resolve/main/Qwen_Qwen3-30B-A3B-Q4_K_M.gguf",
                relative_path: "Qwen3-30B-A3B-Q4_K_M.gguf",
            }],
            approx_size: 18_000_000_000,
            kind: ModelKind::Llm,
        },
        ModelPreset {
            label: "Qwen3-32B  Q4_K_S  (≈18.5 GB — recommended dense for 24GB)",
            files: &[PresetFile {
                url: "https://huggingface.co/bartowski/Qwen_Qwen3-32B-GGUF/resolve/main/Qwen_Qwen3-32B-Q4_K_S.gguf",
                relative_path: "Qwen3-32B-Q4_K_S.gguf",
            }],
            approx_size: 18_500_000_000,
            kind: ModelKind::Llm,
        },
        ModelPreset {
            label: "Qwen3-32B  Q4_K_M  (≈20 GB — tight on 24GB)",
            files: &[PresetFile {
                url: "https://huggingface.co/bartowski/Qwen_Qwen3-32B-GGUF/resolve/main/Qwen_Qwen3-32B-Q4_K_M.gguf",
                relative_path: "Qwen3-32B-Q4_K_M.gguf",
            }],
            approx_size: 20_000_000_000,
            kind: ModelKind::Llm,
        },
        ModelPreset {
            label: "MeikiOCR  (det + rec + vertical rec, ≈46 MB — purpose-built for JP game text)",
            files: &[
                PresetFile {
                    url: "https://huggingface.co/rtr46/meiki.text.detect.v0/resolve/main/meiki.text.detect.v0.1.960x544.onnx",
                    relative_path: "meiki_det.onnx",
                },
                PresetFile {
                    url: "https://huggingface.co/rtr46/meiki.txt.recognition.v0/resolve/main/meiki.text.rec.v0.960x32.onnx",
                    relative_path: "meiki_rec.onnx",
                },
                // Vertical (tategaki) recognizer; upstream marks it beta.
                PresetFile {
                    url: "https://huggingface.co/rtr46/meiki.txt.recognition.v0/resolve/main/meiki.text.rec.v0.vertical.32x480.onnx",
                    relative_path: "meiki_rec_vertical.onnx",
                },
            ],
            approx_size: 46_000_000,
            kind: ModelKind::Ocr,
        },
        ModelPreset {
            // PaddleOCR PP-OCRv6 medium (Apache-2.0), pinned so the
            // recognizer and its character list (inference.yml) match.
            label: "English OCR  PP-OCRv6 medium  (det + rec + dict, ≈139 MB — for dubbing English games)",
            files: &[
                PresetFile {
                    url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx/resolve/61323801669c338b7891481ec7bac61ce31b576a/inference.onnx",
                    relative_path: "ocr-en/en_det.onnx",
                },
                PresetFile {
                    url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/50c7eacafc52fa7bcf4194e8cd08e46f8558504b/inference.onnx",
                    relative_path: "ocr-en/en_rec.onnx",
                },
                PresetFile {
                    url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/50c7eacafc52fa7bcf4194e8cd08e46f8558504b/inference.yml",
                    relative_path: "ocr-en/en_dict.yml",
                },
            ],
            approx_size: 138_738_396,
            kind: ModelKind::Ocr,
        },
    ]
}

static DOWNLOAD_TX: OnceLock<futures::channel::mpsc::UnboundedSender<DownloadMsg>> = OnceLock::new();
static DOWNLOAD_RX: Mutex<Option<futures::channel::mpsc::UnboundedReceiver<DownloadMsg>>> =
    Mutex::new(None);
static CANCEL: AtomicBool = AtomicBool::new(false);
static IN_FLIGHT: AtomicBool = AtomicBool::new(false);

pub fn init_channel() {
    if DOWNLOAD_TX.get().is_some() {
        return;
    }
    let (tx, rx) = futures::channel::mpsc::unbounded();
    let _ = DOWNLOAD_TX.set(tx);
    *DOWNLOAD_RX.lock().unwrap() = Some(rx);
}

pub fn take_receiver() -> Option<futures::channel::mpsc::UnboundedReceiver<DownloadMsg>> {
    DOWNLOAD_RX.lock().unwrap().take()
}

fn send(msg: DownloadMsg) {
    if let Some(tx) = DOWNLOAD_TX.get() {
        let _ = tx.unbounded_send(msg);
    }
}

pub fn cancel() {
    CANCEL.store(true, Ordering::SeqCst);
}

#[allow(dead_code)]
pub fn is_in_flight() -> bool {
    IN_FLIGHT.load(Ordering::SeqCst)
}

pub fn start_bundle(items: Vec<(String, PathBuf)>) {
    if IN_FLIGHT.swap(true, Ordering::SeqCst) {
        send(DownloadMsg::Error("another download is already in flight".into()));
        IN_FLIGHT.store(true, Ordering::SeqCst);
        return;
    }
    CANCEL.store(false, Ordering::SeqCst);
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                send(DownloadMsg::Error(format!("runtime: {e}")));
                IN_FLIGHT.store(false, Ordering::SeqCst);
                return;
            }
        };
        let results = rt.block_on(run_bundle(&items));
        match results {
            Ok(paths) => send(DownloadMsg::Done(paths)),
            Err(e) => send(DownloadMsg::Error(format!("{e:#}"))),
        }
        IN_FLIGHT.store(false, Ordering::SeqCst);
    });
}

async fn run_bundle(items: &[(String, PathBuf)]) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::with_capacity(items.len());
    let total_bytes_estimate = items.len() as u64;
    for (i, (url, dest)) in items.iter().enumerate() {
        eprintln!(
            "translate: downloading file {}/{} → {}",
            i + 1,
            items.len(),
            dest.display()
        );
        let _ = total_bytes_estimate;
        run_download(url, dest).await?;
        paths.push(dest.clone());
    }
    Ok(paths)
}

/// What the server says the finished file should be. Hugging Face reports
/// an LFS object's sha256 as `x-linked-etag` (and its size as
/// `x-linked-size`) on the resolve response, before redirecting to the CDN.
#[derive(Default)]
struct Expected {
    sha256: Option<String>,
    size: Option<u64>,
}

async fn probe(url: &str) -> Expected {
    let Ok(client) = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(30))
        .build()
    else {
        return Expected::default();
    };
    let Ok(resp) = client.head(url).send().await else {
        return Expected::default();
    };
    let h = resp.headers();
    let sha256 = header_str(h, "x-linked-etag")
        .map(|v| unquote_etag(&v).to_ascii_lowercase())
        .filter(|v| v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()));
    let size = header_str(h, "x-linked-size")
        .or_else(|| {
            // Only a final (non-redirect) response describes the file itself.
            resp.status()
                .is_success()
                .then(|| header_str(h, "content-length"))
                .flatten()
        })
        .and_then(|v| v.parse().ok());
    Expected { sha256, size }
}

fn header_str(h: &reqwest::header::HeaderMap, name: &str) -> Option<String> {
    h.get(name)?.to_str().ok().map(|v| v.trim().to_string())
}

fn unquote_etag(v: &str) -> &str {
    v.strip_prefix("W/").unwrap_or(v).trim_matches('"')
}

/// Validator for `If-Range`: a strong ETag, else Last-Modified.
fn range_validator(h: &reqwest::header::HeaderMap) -> Option<String> {
    header_str(h, "etag")
        .filter(|e| !e.starts_with("W/"))
        .or_else(|| header_str(h, "last-modified"))
}

/// First byte position of a `Content-Range: bytes START-END/TOTAL` header,
/// and TOTAL when known.
fn content_range(h: &reqwest::header::HeaderMap) -> Option<(u64, Option<u64>)> {
    let v = header_str(h, "content-range")?;
    let rest = v.strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let start = range.split_once('-')?.0.trim().parse().ok()?;
    Some((start, total.trim().parse().ok()))
}

fn sibling(dest: &Path, suffix: &str) -> PathBuf {
    let mut s = dest.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// Sidecar for `<file>.part`: the response validator the bytes came from,
/// and the sha256 they should end up with.
struct PartMeta {
    validator: String,
    sha256: Option<String>,
}

fn read_meta(path: &Path) -> Option<PartMeta> {
    let text = std::fs::read_to_string(path).ok()?;
    let field = |k: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(k)?.strip_prefix('='))
            .map(str::to_string)
            .filter(|v| !v.is_empty())
    };
    Some(PartMeta {
        validator: field("validator")?,
        sha256: field("sha256"),
    })
}

/// Feed `path`'s bytes into `hasher`, reporting progress. Returns the length.
fn hash_file(path: &Path, hasher: &mut Sha256, total: Option<u64>) -> Result<u64> {
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = vec![0u8; 1 << 20];
    let mut n_total = 0u64;
    let mut last_emit = std::time::Instant::now();
    loop {
        if CANCEL.load(Ordering::SeqCst) {
            return Err(anyhow!("cancelled"));
        }
        let n = f.read(&mut buf).context("read")?;
        if n == 0 {
            return Ok(n_total);
        }
        hasher.update(&buf[..n]);
        n_total += n as u64;
        if last_emit.elapsed() >= std::time::Duration::from_millis(100) {
            send(DownloadMsg::Progress {
                bytes: n_total,
                total,
            });
            last_emit = std::time::Instant::now();
        }
    }
}

/// Download `url` to `<dest>.part` (resuming a previous partial when the
/// server confirms via If-Range it's the same file), verify size and sha256
/// when the server published them, fsync, then rename onto `dest`.
async fn run_download(url: &str, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).context("create destination dir")?;
    }
    let part = sibling(dest, ".part");
    let meta_path = sibling(dest, ".part.meta");
    let expected = probe(url).await;

    // A finished file from an earlier run: keep it if it still matches.
    if let Ok(m) = std::fs::metadata(dest)
        && m.is_file()
        && expected.size == Some(m.len())
    {
        let ok = match &expected.sha256 {
            Some(want) => {
                let mut hasher = Sha256::new();
                hash_file(dest, &mut hasher, expected.size)?;
                format!("{:x}", hasher.finalize()) == *want
            }
            None => true,
        };
        if ok {
            eprintln!(
                "translate: {} already complete ({} bytes) — skipping download",
                dest.display(),
                m.len()
            );
            send(DownloadMsg::Progress {
                bytes: m.len(),
                total: expected.size,
            });
            return Ok(());
        }
    }

    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .read_timeout(std::time::Duration::from_secs(60))
        .pool_idle_timeout(std::time::Duration::from_secs(90))
        .build()?;

    // Second pass only after discarding a partial that turned out stale.
    for _attempt in 0..2 {
        // Resume only with a recorded validator and the same expected hash.
        let part_len = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let meta = read_meta(&meta_path)
            .filter(|m| part_len > 0 && (expected.sha256.is_none() || m.sha256 == expected.sha256));
        if part_len > 0 && meta.is_none() {
            eprintln!(
                "translate: {} can't be verified against the server — restarting",
                part.display()
            );
        }
        let want_sha = expected
            .sha256
            .clone()
            .or_else(|| meta.as_ref().and_then(|m| m.sha256.clone()));

        let mut req = client.get(url);
        if let Some(m) = &meta {
            req = req
                .header(reqwest::header::RANGE, format!("bytes={part_len}-"))
                .header(reqwest::header::IF_RANGE, m.validator.as_str());
        }
        let resp = req.send().await.with_context(|| format!("GET {url}"))?;
        let status = resp.status();
        let validator = range_validator(resp.headers());

        let (offset, total) = match status.as_u16() {
            206 if meta.is_some() => {
                // Some servers ignore If-Range; a changed validator or an
                // unexpected range means the partial can't be trusted.
                let range = content_range(resp.headers());
                let same_file =
                    validator.is_none() || validator == meta.as_ref().map(|m| m.validator.clone());
                if range.map(|r| r.0) != Some(part_len) || !same_file {
                    eprintln!("translate: server file changed — restarting download");
                    discard(&part, &meta_path).await;
                    continue;
                }
                let total = range
                    .and_then(|r| r.1)
                    .or_else(|| resp.content_length().map(|l| l + part_len));
                (part_len, total)
            }
            416 if meta.is_some() => {
                // Asked for bytes past the end: the partial is probably
                // complete. Verification below decides.
                (part_len, expected.size.or(Some(part_len)))
            }
            s if (200..300).contains(&s) && s != 206 => {
                if meta.is_some() {
                    eprintln!("translate: server sent the whole file — restarting download from 0");
                }
                tokio::fs::write(
                    &meta_path,
                    format!(
                        "validator={}\nsha256={}\n",
                        validator.as_deref().unwrap_or(""),
                        want_sha.as_deref().unwrap_or("")
                    ),
                )
                .await
                .context("write download metadata")?;
                (0, resp.content_length().or(expected.size))
            }
            _ => return Err(anyhow!("HTTP {status}")),
        };

        let mut hasher = Sha256::new();
        if offset > 0 && want_sha.is_some() {
            hash_file(&part, &mut hasher, total)?;
        }
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(offset == 0)
            .append(offset > 0)
            .open(&part)
            .await
            .with_context(|| format!("open {}", part.display()))?;

        let mut bytes_so_far = offset;
        send(DownloadMsg::Progress {
            bytes: bytes_so_far,
            total,
        });
        if status.as_u16() != 416 {
            let mut last_emit = std::time::Instant::now();
            let mut stream = resp.bytes_stream();
            while let Some(chunk) = stream.next().await {
                if CANCEL.load(Ordering::SeqCst) {
                    // Leave the partial (and its metadata) so Resume can pick it up.
                    return Err(anyhow!("cancelled"));
                }
                let chunk = chunk.context("read chunk")?;
                file.write_all(&chunk).await.context("write chunk")?;
                if want_sha.is_some() {
                    hasher.update(&chunk);
                }
                bytes_so_far += chunk.len() as u64;
                if last_emit.elapsed() >= std::time::Duration::from_millis(100) {
                    send(DownloadMsg::Progress {
                        bytes: bytes_so_far,
                        total,
                    });
                    last_emit = std::time::Instant::now();
                }
            }
        }
        file.flush().await.context("flush")?;
        file.sync_all().await.context("fsync")?;
        drop(file);
        send(DownloadMsg::Progress {
            bytes: bytes_so_far,
            total,
        });

        if let Some(size) = expected.size.or(total)
            && bytes_so_far != size
        {
            if bytes_so_far > size {
                discard(&part, &meta_path).await;
                continue;
            }
            return Err(anyhow!(
                "incomplete download: {bytes_so_far} of {size} bytes"
            ));
        }
        if let Some(want) = &want_sha {
            let got = format!("{:x}", hasher.finalize());
            if got != *want {
                discard(&part, &meta_path).await;
                if offset > 0 {
                    eprintln!(
                        "translate: resumed download failed sha256 check — restarting from 0"
                    );
                    continue;
                }
                return Err(anyhow!(
                    "sha256 mismatch for {} — download discarded, try again",
                    dest.display()
                ));
            }
        }
        tokio::fs::rename(&part, dest)
            .await
            .with_context(|| format!("rename {} → {}", part.display(), dest.display()))?;
        let _ = tokio::fs::remove_file(&meta_path).await;
        if let Some(parent) = dest.parent()
            && let Ok(d) = std::fs::File::open(parent)
        {
            let _ = d.sync_all();
        }
        return Ok(());
    }
    Err(anyhow!(
        "download kept changing on the server; try again later"
    ))
}

async fn discard(part: &Path, meta: &Path) {
    let _ = tokio::fs::remove_file(part).await;
    let _ = tokio::fs::remove_file(meta).await;
}
