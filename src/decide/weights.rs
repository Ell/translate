//! Weight loading from the HF safetensors shards: memory-mapped, linear
//! layers quantized on the CPU (several threads) and uploaded, embedding and
//! LM-head rows gathered straight from the mapping on demand (they never
//! occupy VRAM or anonymous RAM).

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use candle_core::quantized::{GgmlDType, QStorage, QTensor};
use mistralrs_quant::{GgufMatMul, QuantMethod, QuantMethodConfig};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor};

/// Storage type for the backbone's big linear layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quant {
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    Bf16,
}

impl Quant {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "q4k" | "q4_k" => Self::Q4K,
            "q5k" | "q5_k" => Self::Q5K,
            "q6k" | "q6_k" => Self::Q6K,
            "q8" | "q8_0" => Self::Q8_0,
            "bf16" => Self::Bf16,
            _ => return None,
        })
    }

    fn ggml(self) -> Option<GgmlDType> {
        match self {
            Self::Q4K => Some(GgmlDType::Q4K),
            Self::Q5K => Some(GgmlDType::Q5K),
            Self::Q6K => Some(GgmlDType::Q6K),
            Self::Q8_0 => Some(GgmlDType::Q8_0),
            Self::Bf16 => None,
        }
    }
}

/// A bias-free linear layer, quantized or dense bf16.
///
/// Quantized weights go through mistralrs-quant's `GgufMatMul`, never
/// candle's `QMatMul::forward`: in this binary candle's fast MMQ/MMVQ
/// launchers resolve to mistralrs-quant's same-named C symbols, whose
/// signatures differ (crash in cuLaunchKernel).
pub enum Linear {
    Q(GgufMatMul),
    Dense(Tensor),
}

fn gguf(qt: QTensor) -> Result<Linear> {
    Ok(Linear::Q(GgufMatMul::new(QuantMethodConfig::Gguf { q_weight: std::sync::Arc::new(qt), b: None })?))
}

impl Linear {
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        Ok(match self {
            Self::Q(m) => QuantMethod::forward(m, xs)?,
            Self::Dense(w) => {
                let w = match xs.rank() {
                    3 => w.broadcast_left(xs.dim(0)?)?.t()?,
                    _ => w.t()?,
                };
                xs.matmul(&w)?
            }
        })
    }
}

pub struct Store {
    st: MmapedSafetensors,
    files: Vec<std::path::PathBuf>,
}

impl Store {
    pub fn open(dir: &Path, files: &[&str]) -> Result<Self> {
        let paths: Vec<_> = files.iter().map(|f| dir.join(f)).collect();
        for p in &paths {
            if !p.exists() {
                bail!("missing model file {}", p.display());
            }
        }
        // SAFETY: read-only mapping of files we don't modify.
        let st = unsafe { MmapedSafetensors::multi(&paths) }.context("mapping safetensors")?;
        Ok(Self { st, files: paths })
    }

    /// All shard file names listed in model.safetensors.index.json.
    pub fn shard_names(dir: &Path) -> Result<Vec<String>> {
        let raw = std::fs::read(dir.join("model.safetensors.index.json")).context("reading safetensors index")?;
        let v: serde_json::Value = serde_json::from_slice(&raw)?;
        let map = v["weight_map"].as_object().ok_or_else(|| anyhow!("bad safetensors index"))?;
        let mut files: Vec<String> = map.values().filter_map(|f| f.as_str().map(str::to_string)).collect();
        files.sort();
        files.dedup();
        Ok(files)
    }

    /// Tensor on `dev` in `dtype`.
    pub fn load(&self, name: &str, dev: &Device, dtype: DType) -> Result<Tensor> {
        let t = self.st.load(name, &Device::Cpu).with_context(|| format!("tensor {name}"))?;
        Ok(t.to_dtype(dtype)?.to_device(dev)?)
    }

    /// Rows `ids` of a 2-D bf16 matrix (embedding table, LM head), gathered
    /// from the mapping and uploaded as bf16 `[ids.len(), cols]`.
    pub fn rows(&self, name: &str, ids: &[u32], dev: &Device) -> Result<Tensor> {
        let view = self.st.get(name).with_context(|| format!("tensor {name}"))?;
        let shape = view.shape().to_vec();
        if shape.len() != 2 || DType::try_from(view.dtype())? != DType::BF16 {
            bail!("{name}: expected a 2-D bf16 matrix");
        }
        let (rows, cols) = (shape[0], shape[1]);
        let data = view.data();
        let row_bytes = cols * 2;
        let mut out = Vec::with_capacity(ids.len() * row_bytes);
        for &id in ids {
            let id = id as usize;
            if id >= rows {
                bail!("{name}: row {id} out of range");
            }
            out.extend_from_slice(&data[id * row_bytes..(id + 1) * row_bytes]);
        }
        Ok(Tensor::from_raw_buffer(&out, DType::BF16, &[ids.len(), cols], dev)?)
    }

    /// Loads linear weights; each group's tensors are concatenated along
    /// the output dim (fused projections). Quantization runs on `threads`
    /// CPU threads; with `cache` set, the quantized blocks are read from /
    /// written to that file (best effort; keyed on quant + shard sizes/mtimes).
    pub fn linears(
        &self,
        groups: &[Vec<String>],
        quant: Quant,
        dev: &Device,
        threads: usize,
        cache: Option<&Path>,
    ) -> Result<Vec<Linear>> {
        let cpu_group = |names: &[String]| -> Result<Tensor> {
            let parts = names
                .iter()
                .map(|n| self.st.load(n, &Device::Cpu).with_context(|| format!("tensor {n}")))
                .collect::<Result<Vec<_>>>()?;
            Ok(if parts.len() == 1 { parts.into_iter().next().unwrap() } else { Tensor::cat(&parts, 0)? })
        };
        let Some(gg) = quant.ggml() else {
            return groups
                .iter()
                .map(|g| Ok(Linear::Dense(cpu_group(g)?.to_dtype(DType::BF16)?.to_device(dev)?)))
                .collect();
        };
        let key = self.cache_key(quant);
        if let Some(path) = cache
            && let Some(l) = read_cache(path, &key, groups, gg, dev)
        {
            return Ok(l);
        }
        let mut writer = cache.and_then(|p| CacheWriter::create(p, &key));
        let mut out: Vec<Option<Linear>> = (0..groups.len()).map(|_| None).collect();
        let threads = threads.max(1);
        for chunk_start in (0..groups.len()).step_by(threads) {
            let chunk = &groups[chunk_start..(chunk_start + threads).min(groups.len())];
            let quantized: Vec<Result<(Vec<u8>, Vec<usize>)>> = std::thread::scope(|s| {
                let handles: Vec<_> = chunk
                    .iter()
                    .map(|names| {
                        s.spawn(move || -> Result<(Vec<u8>, Vec<usize>)> {
                            let t = cpu_group(names)?;
                            let shape = t.dims().to_vec();
                            let q = QTensor::quantize(&t, gg).context("quantizing")?;
                            Ok((q.data()?.into_owned(), shape))
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("quantize thread panicked")))).collect()
            });
            for (i, r) in quantized.into_iter().enumerate() {
                let (bytes, shape) = r?;
                if let Some(w) = writer.as_mut()
                    && w.add(&groups[chunk_start + i].join("+"), &shape, &bytes).is_err()
                {
                    writer = None;
                }
                let storage = QStorage::from_data(std::borrow::Cow::Owned(bytes), dev, gg)?;
                out[chunk_start + i] = Some(gguf(QTensor::new(storage, shape)?)?);
            }
        }
        if let Some(w) = writer {
            let _ = w.finish();
        }
        Ok(out.into_iter().map(|l| l.expect("all linears loaded")).collect())
    }
}

impl Store {
    fn cache_key(&self, quant: Quant) -> String {
        let mut key = format!("v1 {quant:?}");
        for f in &self.files {
            let meta = std::fs::metadata(f).ok();
            let size = meta.as_ref().map_or(0, |m| m.len());
            let mtime = meta
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            key.push_str(&format!(" {name}:{size}:{mtime}"));
        }
        key
    }
}

/// Cache layout: blobs back to back, then a JSON index, then the index
/// length (u64 LE) and an 8-byte magic.
const CACHE_MAGIC: &[u8; 8] = b"CLEFQC01";

#[derive(serde::Serialize, serde::Deserialize)]
struct CacheIndex {
    key: String,
    entries: Vec<CacheEntry>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct CacheEntry {
    name: String,
    shape: Vec<usize>,
    offset: u64,
    len: u64,
}

fn read_cache(path: &Path, key: &str, groups: &[Vec<String>], gg: GgmlDType, dev: &Device) -> Option<Vec<Linear>> {
    let file = std::fs::File::open(path).ok()?;
    // SAFETY: read-only mapping; the cache is only replaced via rename.
    let map = unsafe { memmap2::Mmap::map(&file) }.ok()?;
    let n = map.len();
    if n < 16 || &map[n - 8..] != CACHE_MAGIC {
        return None;
    }
    let ilen = u64::from_le_bytes(map[n - 16..n - 8].try_into().ok()?) as usize;
    let index: CacheIndex = serde_json::from_slice(map.get(n.checked_sub(16 + ilen)?..n - 16)?).ok()?;
    if index.key != key {
        return None;
    }
    let by_name: std::collections::HashMap<&str, &CacheEntry> = index.entries.iter().map(|e| (e.name.as_str(), e)).collect();
    let mut out = Vec::with_capacity(groups.len());
    for g in groups {
        let e = by_name.get(g.join("+").as_str())?;
        let bytes = map.get(e.offset as usize..(e.offset + e.len) as usize)?;
        let storage = QStorage::from_data(std::borrow::Cow::Borrowed(bytes), dev, gg).ok()?;
        out.push(gguf(QTensor::new(storage, e.shape.clone()).ok()?).ok()?);
    }
    Some(out)
}

struct CacheWriter {
    tmp: std::path::PathBuf,
    dst: std::path::PathBuf,
    w: Option<std::io::BufWriter<std::fs::File>>,
    index: CacheIndex,
    offset: u64,
}

impl CacheWriter {
    fn create(dst: &Path, key: &str) -> Option<Self> {
        if let Some(dir) = dst.parent() {
            std::fs::create_dir_all(dir).ok()?;
        }
        let tmp = dst.with_extension("tmp");
        let f = std::fs::File::create(&tmp).ok()?;
        Some(Self {
            tmp,
            dst: dst.to_path_buf(),
            w: Some(std::io::BufWriter::with_capacity(1 << 20, f)),
            index: CacheIndex { key: key.to_string(), entries: Vec::new() },
            offset: 0,
        })
    }

    fn add(&mut self, name: &str, shape: &[usize], bytes: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        self.w.as_mut().ok_or_else(|| std::io::Error::other("closed"))?.write_all(bytes)?;
        self.index.entries.push(CacheEntry { name: name.into(), shape: shape.to_vec(), offset: self.offset, len: bytes.len() as u64 });
        self.offset += bytes.len() as u64;
        Ok(())
    }

    fn finish(mut self) -> std::io::Result<()> {
        use std::io::Write;
        let idx = serde_json::to_vec(&self.index).map_err(std::io::Error::other)?;
        let mut w = self.w.take().ok_or_else(|| std::io::Error::other("closed"))?;
        w.write_all(&idx)?;
        w.write_all(&(idx.len() as u64).to_le_bytes())?;
        w.write_all(CACHE_MAGIC)?;
        let f = w.into_inner().map_err(|e| e.into_error())?;
        f.sync_all()?;
        std::fs::rename(&self.tmp, &self.dst)
    }
}

impl Drop for CacheWriter {
    fn drop(&mut self) {
        // Leftover temp file after a failed/abandoned write.
        let _ = std::fs::remove_file(&self.tmp);
    }
}
