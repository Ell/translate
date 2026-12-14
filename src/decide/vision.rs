//! Qwen3.5 vision tower (Qwen3-VL style ViT without deepstack) and its
//! image preprocessing (Qwen2-VL smart resize, 16 px patches, 2×2 merge).
//! Weights stay dense bf16 (several dims aren't multiples of quant blocks).

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use image::RgbaImage;

use super::weights::Store;

#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    pub patch: usize,
    pub merge: usize,
    pub temporal: usize,
    pub num_pos: usize,
}

impl VisionConfig {
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let c = &v["vision_config"];
        let u = |k: &str| -> Result<usize> { c[k].as_u64().map(|x| x as usize).with_context(|| format!("vision config: {k}")) };
        Ok(Self {
            depth: u("depth")?,
            hidden: u("hidden_size")?,
            heads: u("num_heads")?,
            patch: u("patch_size")?,
            merge: u("spatial_merge_size")?,
            temporal: u("temporal_patch_size")?,
            num_pos: u("num_position_embeddings")?,
        })
    }
}

/// Preprocessed image: flattened patches in merge order plus the patch grid.
pub struct Patches {
    pub data: Vec<f32>,
    pub grid_h: usize,
    pub grid_w: usize,
}

impl Patches {
    /// Number of `<|image_pad|>` tokens (after the 2×2 merge).
    pub fn tokens(&self, merge: usize) -> usize {
        self.grid_h * self.grid_w / (merge * merge)
    }
}

fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 { 2.0 * (x / 2.0).round() } else { r }
}

/// transformers' `smart_resize` (factor = patch × merge).
pub fn smart_resize(h: u32, w: u32, factor: u32, min_pixels: u64, max_pixels: u64) -> Result<(u32, u32)> {
    let (hf, wf, f) = (h as f64, w as f64, factor as f64);
    if h == 0 || w == 0 || hf.max(wf) / hf.min(wf) > 200.0 {
        bail!("unsupported image aspect");
    }
    let mut hb = (round_half_even(hf / f) * f).max(f);
    let mut wb = (round_half_even(wf / f) * f).max(f);
    if hb * wb > max_pixels as f64 {
        let beta = (hf * wf / max_pixels as f64).sqrt();
        hb = f.max((hf / beta / f).floor() * f);
        wb = f.max((wf / beta / f).floor() * f);
    } else if hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        hb = (hf * beta / f).ceil() * f;
        wb = (wf * beta / f).ceil() * f;
    }
    Ok((hb as u32, wb as u32))
}

pub fn preprocess(img: &RgbaImage, cfg: &VisionConfig, max_pixels: u64) -> Result<Patches> {
    let factor = (cfg.patch * cfg.merge) as u32;
    let (h, w) = smart_resize(img.height(), img.width(), factor, 65536, max_pixels)?;
    let resized = image::imageops::resize(img, w, h, image::imageops::FilterType::CatmullRom);
    let (p, m, t) = (cfg.patch, cfg.merge, cfg.temporal);
    let (gh, gw) = (h as usize / p, w as usize / p);
    let dim = 3 * t * p * p;
    let mut data = Vec::with_capacity(gh * gw * dim);
    let px = |x: usize, y: usize, c: usize| -> f32 {
        let v = resized.get_pixel(x as u32, y as u32).0[c] as f32 / 255.0;
        (v - 0.5) / 0.5
    };
    for bh in 0..gh / m {
        for bw in 0..gw / m {
            for mh in 0..m {
                for mw in 0..m {
                    let (y0, x0) = ((bh * m + mh) * p, (bw * m + mw) * p);
                    for c in 0..3 {
                        // A still image is its own temporal pair.
                        for _ in 0..t {
                            for yy in 0..p {
                                for xx in 0..p {
                                    data.push(px(x0 + xx, y0 + yy, c));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Patches { data, grid_h: gh, grid_w: gw })
}

struct Ln {
    w: Tensor,
    b: Tensor,
}

impl Ln {
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        Ok(candle_nn::ops::layer_norm(&x.to_dtype(DType::F32)?.contiguous()?, &self.w, &self.b, 1e-6)?.to_dtype(DType::BF16)?)
    }
}

struct Lin {
    w: Tensor,
    b: Tensor,
}

impl Lin {
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.matmul(&self.w.t()?)?.broadcast_add(&self.b)?)
    }
}

struct Block {
    norm1: Ln,
    norm2: Ln,
    qkv: Lin,
    proj: Lin,
    fc1: Lin,
    fc2: Lin,
}

pub struct VisionModel {
    pub cfg: VisionConfig,
    patch_embed: Lin,
    /// pos_embed table on the CPU (f32), interpolated per image.
    pos_table: Vec<f32>,
    blocks: Vec<Block>,
    merger_norm: Ln,
    merger_fc1: Lin,
    merger_fc2: Lin,
    dev: Device,
}

const P: &str = "model.visual";

impl VisionModel {
    pub fn load(store: &Store, cfg: VisionConfig, dev: &Device) -> Result<Self> {
        let bf = |n: String| store.load(&n, dev, DType::BF16);
        let f32v = |n: String| store.load(&n, dev, DType::F32);
        let lin = |p: String| -> Result<Lin> { Ok(Lin { w: bf(format!("{p}.weight"))?, b: bf(format!("{p}.bias"))? }) };
        let ln = |p: String| -> Result<Ln> { Ok(Ln { w: f32v(format!("{p}.weight"))?, b: f32v(format!("{p}.bias"))? }) };
        let pw = store.load(&format!("{P}.patch_embed.proj.weight"), dev, DType::BF16)?;
        let out = pw.dim(0)?;
        let patch_embed = Lin { w: pw.reshape((out, ()))?, b: bf(format!("{P}.patch_embed.proj.bias"))? };
        let pos_table = store
            .load(&format!("{P}.pos_embed.weight"), &Device::Cpu, DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let blocks = (0..cfg.depth)
            .map(|i| {
                let b = format!("{P}.blocks.{i}");
                Ok(Block {
                    norm1: ln(format!("{b}.norm1"))?,
                    norm2: ln(format!("{b}.norm2"))?,
                    qkv: lin(format!("{b}.attn.qkv"))?,
                    proj: lin(format!("{b}.attn.proj"))?,
                    fc1: lin(format!("{b}.mlp.linear_fc1"))?,
                    fc2: lin(format!("{b}.mlp.linear_fc2"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch_embed,
            pos_table,
            blocks,
            merger_norm: ln(format!("{P}.merger.norm"))?,
            merger_fc1: lin(format!("{P}.merger.linear_fc1"))?,
            merger_fc2: lin(format!("{P}.merger.linear_fc2"))?,
            cfg,
            dev: dev.clone(),
        })
    }

    /// Merged image embeddings `[tokens, out_hidden]` bf16.
    pub fn forward(&self, p: &Patches) -> Result<Tensor> {
        let c = &self.cfg;
        let (gh, gw, m) = (p.grid_h, p.grid_w, c.merge);
        let n = gh * gw;
        let dim = p.data.len() / n;
        let x = Tensor::from_slice(&p.data, (n, dim), &self.dev)?.to_dtype(DType::BF16)?;
        let mut x = self.patch_embed.fwd(&x)?;
        // Bilinear-interpolated learned position embeddings, in merge order.
        let side = (c.num_pos as f64).sqrt() as usize;
        let lin = |k: usize, steps: usize| -> f32 {
            if steps == 1 { 0.0 } else { k as f32 * (side - 1) as f32 / (steps - 1) as f32 }
        };
        let hd = c.hidden;
        let mut pos = vec![0f32; n * hd];
        let mut rows = Vec::with_capacity(n);
        let mut idx = 0;
        for bh in 0..gh / m {
            for bw in 0..gw / m {
                for mh in 0..m {
                    for mw in 0..m {
                        let (r, col) = (bh * m + mh, bw * m + mw);
                        rows.push((r, col));
                        let (hg, wg) = (lin(r, gh), lin(col, gw));
                        let (hf, wf) = (hg as usize, wg as usize);
                        let (hc, wc) = ((hf + 1).min(side - 1), (wf + 1).min(side - 1));
                        let (dh, dw) = (hg - hf as f32, wg - wf as f32);
                        let corners = [
                            (hf * side + wf, (1.0 - dh) * (1.0 - dw)),
                            (hf * side + wc, (1.0 - dh) * dw),
                            (hc * side + wf, dh * (1.0 - dw)),
                            (hc * side + wc, dh * dw),
                        ];
                        let dst = &mut pos[idx * hd..(idx + 1) * hd];
                        for (ci, cw) in corners {
                            let src = &self.pos_table[ci * hd..(ci + 1) * hd];
                            for (d, s) in dst.iter_mut().zip(src) {
                                *d += cw * *s;
                            }
                        }
                        idx += 1;
                    }
                }
            }
        }
        let pos = Tensor::from_vec(pos, (n, hd), &self.dev)?.to_dtype(DType::BF16)?;
        x = (x + pos)?;
        // 2-D rotary tables (row, col), head_dim/2 frequencies each half.
        let head_dim = hd / c.heads;
        let rd = head_dim / 2;
        let inv: Vec<f32> = (0..rd / 2).map(|j| 1.0 / 10000f32.powf(2.0 * j as f32 / rd as f32)).collect();
        let mut cos = Vec::with_capacity(n * head_dim);
        let mut sin = Vec::with_capacity(n * head_dim);
        for &(r, col) in &rows {
            let freqs: Vec<f32> = inv.iter().map(|f| r as f32 * f).chain(inv.iter().map(|f| col as f32 * f)).collect();
            for _ in 0..2 {
                cos.extend(freqs.iter().map(|f| f.cos()));
                sin.extend(freqs.iter().map(|f| f.sin()));
            }
        }
        let cos = Tensor::from_vec(cos, (n, 1, head_dim), &self.dev)?;
        let sin = Tensor::from_vec(sin, (n, 1, head_dim), &self.dev)?;
        for b in &self.blocks {
            let h = b.norm1.fwd(&x)?;
            let qkv = b.qkv.fwd(&h)?.reshape((n, 3, c.heads, head_dim))?;
            let rot = |t: Tensor| -> Result<Tensor> {
                let t = t.to_dtype(DType::F32)?;
                let half = head_dim / 2;
                let rh = Tensor::cat(&[t.narrow(2, half, half)?.neg()?, t.narrow(2, 0, half)?], 2)?;
                Ok((t.broadcast_mul(&cos)? + rh.broadcast_mul(&sin)?)?.to_dtype(DType::BF16)?)
            };
            let q = rot(qkv.get_on_dim(1, 0)?)?.transpose(0, 1)?.contiguous()?;
            let k = rot(qkv.get_on_dim(1, 1)?)?.transpose(0, 1)?.contiguous()?;
            let v = qkv.get_on_dim(1, 2)?.transpose(0, 1)?.contiguous()?;
            let o = full_attention(&q, &k, &v, (head_dim as f64).powf(-0.5))?;
            let o = o.transpose(0, 1)?.reshape((n, hd))?;
            x = (x + b.proj.fwd(&o)?)?;
            let h = b.norm2.fwd(&x)?;
            x = (&x + b.fc2.fwd(&b.fc1.fwd(&h)?.gelu()?)?)?;
        }
        let h = self.merger_norm.fwd(&x)?.reshape((n / (m * m), hd * m * m))?;
        self.merger_fc2.fwd(&self.merger_fc1.fwd(&h)?.gelu_erf()?)
    }
}

fn full_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    let (_, n, _) = q.dims3()?;
    let kt = k.t()?.contiguous()?;
    let block = 512usize;
    let mut outs = Vec::new();
    let mut r0 = 0;
    while r0 < n {
        let r = block.min(n - r0);
        let s = (q.narrow(1, r0, r)?.matmul(&kt)?.to_dtype(DType::F32)? * scale)?;
        let p = candle_nn::ops::softmax_last_dim(&s)?.to_dtype(DType::BF16)?;
        outs.push(p.matmul(v)?);
        r0 += r;
    }
    Ok(Tensor::cat(&outs, 1)?)
}
