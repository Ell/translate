//! Qwen3.5 text backbone (hybrid Gated DeltaNet / gated full attention),
//! prefill only: one sequence in, the final-norm hidden state of every token
//! out. No KV cache, no logits — Clef's head reads hidden states directly.

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, Tensor};

use super::weights::{Linear, Quant, Store};

#[derive(Clone, Debug)]
pub struct TextConfig {
    pub intermediate: usize,
    pub full_attention: Vec<bool>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub lin_k_heads: usize,
    pub lin_v_heads: usize,
    pub lin_k_dim: usize,
    pub lin_v_dim: usize,
    pub conv_kernel: usize,
    pub eps: f64,
}

impl TextConfig {
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let t = &v["text_config"];
        let u = |k: &str| -> Result<usize> { t[k].as_u64().map(|x| x as usize).with_context(|| format!("config: {k}")) };
        let layer_types = t["layer_types"].as_array().context("config: layer_types")?;
        let rope = &t["rope_parameters"];
        let head_dim = u("head_dim")?;
        let partial = rope["partial_rotary_factor"].as_f64().unwrap_or(1.0);
        let sec: Vec<usize> = rope["mrope_section"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect())
            .unwrap_or_else(|| vec![11, 11, 10]);
        if sec.len() != 3 {
            bail!("config: mrope_section");
        }
        Ok(Self {
            intermediate: u("intermediate_size")?,
            full_attention: layer_types.iter().map(|x| x.as_str() == Some("full_attention")).collect(),
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim,
            rotary_dim: (head_dim as f64 * partial) as usize,
            rope_theta: rope["rope_theta"].as_f64().unwrap_or(1e7),
            mrope_section: [sec[0], sec[1], sec[2]],
            lin_k_heads: u("linear_num_key_heads")?,
            lin_v_heads: u("linear_num_value_heads")?,
            lin_k_dim: u("linear_key_head_dim")?,
            lin_v_dim: u("linear_value_head_dim")?,
            conv_kernel: u("linear_conv_kernel_dim")?,
            eps: t["rms_norm_eps"].as_f64().unwrap_or(1e-6),
        })
    }
}

struct Gdn {
    in_qkvz: Linear,
    /// `[b | a]` projections, dense bf16 (tiny, and the gates are sensitive).
    in_ba: Linear,
    conv_w: Vec<Tensor>,
    /// `-exp(A_log)`, f32 `[Hv]`
    neg_a: Tensor,
    dt_bias: Tensor,
    norm_w: Tensor,
    out_proj: Linear,
}

struct Attn {
    qkv: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
    o_proj: Linear,
}

enum Mixer {
    Gdn(Gdn),
    Attn(Attn),
}

struct Layer {
    in_norm: Tensor,
    post_norm: Tensor,
    mixer: Mixer,
    gate_up: Linear,
    down: Linear,
}

pub struct TextModel {
    pub cfg: TextConfig,
    layers: Vec<Layer>,
    final_norm: Tensor,
    inv_freq: Vec<f32>,
    dev: Device,
}

const P: &str = "model.language_model";

impl TextModel {
    pub fn load(store: &Store, cfg: TextConfig, quant: Quant, dev: &Device, threads: usize, cache: Option<&std::path::Path>) -> Result<Self> {
        // One fused weight group per big projection, quantized together.
        let mut groups: Vec<Vec<String>> = Vec::new();
        for (i, &full) in cfg.full_attention.iter().enumerate() {
            let l = format!("{P}.layers.{i}");
            if full {
                groups.push(vec![
                    format!("{l}.self_attn.q_proj.weight"),
                    format!("{l}.self_attn.k_proj.weight"),
                    format!("{l}.self_attn.v_proj.weight"),
                ]);
                groups.push(vec![format!("{l}.self_attn.o_proj.weight")]);
            } else {
                groups.push(vec![format!("{l}.linear_attn.in_proj_qkv.weight"), format!("{l}.linear_attn.in_proj_z.weight")]);
                groups.push(vec![format!("{l}.linear_attn.out_proj.weight")]);
            }
            groups.push(vec![format!("{l}.mlp.gate_proj.weight"), format!("{l}.mlp.up_proj.weight")]);
            groups.push(vec![format!("{l}.mlp.down_proj.weight")]);
        }
        let mut linears = store.linears(&groups, quant, dev, threads, cache)?.into_iter();
        let f32v = |name: String| store.load(&name, dev, DType::F32);
        let norm1p = |name: String| -> Result<Tensor> { Ok((store.load(&name, dev, DType::F32)? + 1.0)?) };
        let mut layers = Vec::with_capacity(cfg.full_attention.len());
        for (i, &full) in cfg.full_attention.iter().enumerate() {
            let l = format!("{P}.layers.{i}");
            let mut next = || linears.next().context("linear count mismatch");
            let mixer = if full {
                Mixer::Attn(Attn {
                    qkv: next()?,
                    o_proj: next()?,
                    q_norm: norm1p(format!("{l}.self_attn.q_norm.weight"))?,
                    k_norm: norm1p(format!("{l}.self_attn.k_norm.weight"))?,
                })
            } else {
                let in_qkvz = next()?;
                let out_proj = next()?;
                let b = store.load(&format!("{l}.linear_attn.in_proj_b.weight"), dev, DType::BF16)?;
                let a = store.load(&format!("{l}.linear_attn.in_proj_a.weight"), dev, DType::BF16)?;
                // conv1d.weight [C, 1, K] → K column vectors [1, C]
                let w = f32v(format!("{l}.linear_attn.conv1d.weight"))?;
                let w = w.squeeze(1)?;
                let conv_w = (0..cfg.conv_kernel)
                    .map(|j| Ok(w.narrow(1, j, 1)?.t()?.contiguous()?))
                    .collect::<Result<Vec<_>>>()?;
                Mixer::Gdn(Gdn {
                    in_qkvz,
                    in_ba: Linear::Dense(Tensor::cat(&[b, a], 0)?),
                    conv_w,
                    neg_a: f32v(format!("{l}.linear_attn.A_log"))?.exp()?.neg()?,
                    dt_bias: f32v(format!("{l}.linear_attn.dt_bias"))?,
                    norm_w: f32v(format!("{l}.linear_attn.norm.weight"))?,
                    out_proj,
                })
            };
            layers.push(Layer {
                in_norm: norm1p(format!("{l}.input_layernorm.weight"))?,
                post_norm: norm1p(format!("{l}.post_attention_layernorm.weight"))?,
                mixer,
                gate_up: next()?,
                down: next()?,
            });
        }
        let half = cfg.rotary_dim / 2;
        let inv_freq = (0..half)
            .map(|j| 1.0 / cfg.rope_theta.powf(2.0 * j as f64 / cfg.rotary_dim as f64) as f32)
            .collect();
        Ok(Self { final_norm: norm1p(format!("{P}.norm.weight"))?, cfg, layers, inv_freq, dev: dev.clone() })
    }

    /// `embeds` `[N, hidden]` bf16, `pos` = (t, h, w) M-RoPE positions per
    /// token. Returns the final-norm hidden states `[N, hidden]` bf16.
    pub fn forward(&self, embeds: &Tensor, pos: &[[u32; 3]]) -> Result<Tensor> {
        let n = embeds.dim(0)?;
        if pos.len() != n {
            bail!("position count mismatch");
        }
        let (cos, sin) = self.rope_tables(pos)?;
        let mut x = embeds.clone();
        for layer in &self.layers {
            let h = rms_norm_1p(&x, &layer.in_norm, self.cfg.eps)?;
            let h = match &layer.mixer {
                Mixer::Gdn(g) => self.gdn(g, &h)?,
                Mixer::Attn(a) => self.attn(a, &h, &cos, &sin)?,
            };
            x = (x + h)?;
            let h = rms_norm_1p(&x, &layer.post_norm, self.cfg.eps)?;
            let gu = layer.gate_up.forward(&h)?;
            let inter = self.cfg.intermediate;
            let act = (candle_nn::ops::silu(&gu.narrow(1, 0, inter)?)? * gu.narrow(1, inter, inter)?)?;
            x = (x + layer.down.forward(&act)?)?;
        }
        rms_norm_1p(&x, &self.final_norm, self.cfg.eps)
    }

    fn rope_tables(&self, pos: &[[u32; 3]]) -> Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let [_, sh, sw] = self.cfg.mrope_section;
        let mut cos = Vec::with_capacity(pos.len() * half * 2);
        let mut sin = Vec::with_capacity(pos.len() * half * 2);
        let mut freqs = vec![0f32; half];
        for p in pos {
            for (j, f) in freqs.iter_mut().enumerate() {
                // Interleaved M-RoPE: T everywhere except H at j≡1, W at j≡2 (mod 3)
                // within the H/W sections.
                let axis = if j % 3 == 1 && j < sh * 3 {
                    1
                } else if j % 3 == 2 && j < sw * 3 {
                    2
                } else {
                    0
                };
                *f = p[axis] as f32 * self.inv_freq[j];
            }
            for _ in 0..2 {
                cos.extend(freqs.iter().map(|f| f.cos()));
                sin.extend(freqs.iter().map(|f| f.sin()));
            }
        }
        let shape = (pos.len(), half * 2);
        Ok((Tensor::from_vec(cos, shape, &self.dev)?, Tensor::from_vec(sin, shape, &self.dev)?))
    }

    fn attn(&self, a: &Attn, h: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let c = &self.cfg;
        let n = h.dim(0)?;
        let (hq, hk, hd) = (c.heads, c.kv_heads, c.head_dim);
        let proj = a.qkv.forward(h)?;
        let qg = proj.narrow(1, 0, hq * hd * 2)?.reshape((n, hq, hd * 2))?;
        let q = qg.narrow(2, 0, hd)?;
        let gate = qg.narrow(2, hd, hd)?.reshape((n, hq * hd))?;
        let k = proj.narrow(1, hq * hd * 2, hk * hd)?.reshape((n, hk, hd))?;
        let v = proj.narrow(1, hq * hd * 2 + hk * hd, hk * hd)?.reshape((n, hk, hd))?;
        let q = rope(&rms_norm_1p(&q, &a.q_norm, c.eps)?, cos, sin, c.rotary_dim)?;
        let k = rope(&rms_norm_1p(&k, &a.k_norm, c.eps)?, cos, sin, c.rotary_dim)?;
        let rep = hq / hk;
        let expand = |t: Tensor| -> Result<Tensor> {
            // [N, Hk, D] → [Hq, N, D], query head i uses kv head i / rep
            let t = t.transpose(0, 1)?.contiguous()?;
            Ok(t.unsqueeze(1)?.expand((hk, rep, n, hd))?.reshape((hq, n, hd))?)
        };
        let q = q.transpose(0, 1)?.contiguous()?;
        let k = expand(k)?;
        let v = expand(v)?;
        let out = causal_attention(&q, &k, &v, (hd as f64).powf(-0.5))?; // [Hq, N, D]
        let out = out.transpose(0, 1)?.reshape((n, hq * hd))?;
        let out = (out * candle_nn::ops::sigmoid(&gate)?)?;
        a.o_proj.forward(&out)
    }

    fn gdn(&self, g: &Gdn, h: &Tensor) -> Result<Tensor> {
        let c = &self.cfg;
        let n = h.dim(0)?;
        let (hk, hv, dk, dv) = (c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim);
        let key_dim = hk * dk;
        let conv_dim = key_dim * 2 + hv * dv;
        let proj = g.in_qkvz.forward(h)?;
        let qkv = proj.narrow(1, 0, conv_dim)?.to_dtype(DType::F32)?;
        let z = proj.narrow(1, conv_dim, hv * dv)?;
        let ba = g.in_ba.forward(h)?.to_dtype(DType::F32)?;
        let b = ba.narrow(1, 0, hv)?;
        let a = ba.narrow(1, hv, hv)?;
        // Depthwise causal conv over time, then SiLU.
        let kk = c.conv_kernel;
        let padded = qkv.pad_with_zeros(0, kk - 1, 0)?;
        let mut acc = padded.narrow(0, 0, n)?.broadcast_mul(&g.conv_w[0])?;
        for j in 1..kk {
            acc = (acc + padded.narrow(0, j, n)?.broadcast_mul(&g.conv_w[j])?)?;
        }
        let mixed = candle_nn::ops::silu(&acc)?;
        let q = mixed.narrow(1, 0, key_dim)?.reshape((n, hk, dk))?;
        let k = mixed.narrow(1, key_dim, key_dim)?.reshape((n, hk, dk))?;
        let v = mixed.narrow(1, key_dim * 2, hv * dv)?.reshape((n, hv, dv))?;
        let beta = candle_nn::ops::sigmoid(&b)?;
        let gl = softplus(&a.broadcast_add(&g.dt_bias)?)?.broadcast_mul(&g.neg_a)?;
        let rep = hv / hk;
        let widen = |t: Tensor| -> Result<Tensor> {
            // repeat_interleave on the head dim: v head i uses k head i / rep
            Ok(t.unsqueeze(2)?.expand((n, hk, rep, dk))?.reshape((n, hv, dk))?)
        };
        let q = (l2norm(&widen(q)?)? * (dk as f64).powf(-0.5))?;
        let k = l2norm(&widen(k)?)?;
        let out = if self.dev.is_cuda() && super::kernels::available() {
            super::kernels::gated_delta(&q, &k, &v, &gl, &beta)?
        } else {
            chunk_gated_delta(&q, &k, &v, &gl, &beta)?
        }; // [N, Hv, Dv] f32
        // Gated RMSNorm per value head.
        let out = rms_norm_plain(&out, &g.norm_w, c.eps)?;
        let gate = candle_nn::ops::silu(&z.to_dtype(DType::F32)?.reshape((n, hv, dv))?)?;
        let out = (out * gate)?.reshape((n, hv * dv))?.to_dtype(DType::BF16)?;
        g.out_proj.forward(&out)
    }
}

/// Qwen3.5 RMSNorm: `x / rms(x) * (1 + w)` in f32, back to the input dtype.
/// `w1p` already holds `1 + w`.
fn rms_norm_1p(x: &Tensor, w1p: &Tensor, eps: f64) -> Result<Tensor> {
    let dt = x.dtype();
    let y = candle_nn::ops::rms_norm(&x.to_dtype(DType::F32)?.contiguous()?, w1p, eps as f32)?;
    Ok(y.to_dtype(dt)?)
}

fn rms_norm_plain(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(candle_nn::ops::rms_norm(&x.contiguous()?, w, eps as f32)?)
}

fn l2norm(x: &Tensor) -> Result<Tensor> {
    let inv = (x.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&inv)?)
}

fn softplus(x: &Tensor) -> Result<Tensor> {
    // max(x, 0) + log1p(exp(-|x|))
    Ok((x.relu()? + (x.abs()?.neg()?.exp()? + 1.0)?.log()?)?)
}

/// Rotates the first `rot` dims of `x` `[N, H, D]` (f32 math, input dtype out).
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor, rot: usize) -> Result<Tensor> {
    let dt = x.dtype();
    let d = x.dim(2)?;
    let x = x.to_dtype(DType::F32)?;
    let xr = x.narrow(2, 0, rot)?;
    let half = rot / 2;
    let rotated = Tensor::cat(&[xr.narrow(2, half, half)?.neg()?, xr.narrow(2, 0, half)?], 2)?;
    let cos = cos.unsqueeze(1)?;
    let sin = sin.unsqueeze(1)?;
    let xr = (xr.broadcast_mul(&cos)? + rotated.broadcast_mul(&sin)?)?;
    let out = if rot < d { Tensor::cat(&[xr, x.narrow(2, rot, d - rot)?], 2)? } else { xr };
    Ok(out.to_dtype(dt)?)
}

/// Softmax attention `[H, N, D]` with a causal mask, query rows in blocks to
/// bound the f32 score matrix.
fn causal_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    let (_, n, _) = q.dims3()?;
    let dev = q.device();
    let block = 1024usize;
    let kt = k.transpose(1, 2)?.contiguous()?;
    let cols = Tensor::arange(0u32, n as u32, dev)?.unsqueeze(0)?;
    let mut outs = Vec::new();
    let mut r0 = 0;
    while r0 < n {
        let r = block.min(n - r0);
        let qb = q.narrow(1, r0, r)?;
        let scores = (qb.matmul(&kt)?.to_dtype(DType::F32)? * scale)?;
        let rows = Tensor::arange(r0 as u32, (r0 + r) as u32, dev)?.unsqueeze(1)?;
        let masked = cols.broadcast_gt(&rows)?.unsqueeze(0)?.broadcast_as(scores.shape())?;
        let neg = Tensor::new(f32::NEG_INFINITY, dev)?.broadcast_as(scores.shape())?;
        let scores = masked.where_cond(&neg, &scores)?;
        let p = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(v.dtype())?;
        outs.push(p.matmul(v)?);
        r0 += r;
    }
    Ok(Tensor::cat(&outs, 1)?)
}

/// Chunked gated delta rule (same math as transformers'
/// `torch_chunk_gated_delta_rule`, chunk 64, f32). q is already l2-normed and
/// scaled, k l2-normed. q, k `[T, H, Dk]`, v `[T, H, Dv]`, g, beta `[T, H]`.
/// The per-chunk triangular solve `(I - A)^-1` uses repeated squaring
/// (A is strictly lower triangular, so A^64 = 0).
pub fn chunk_gated_delta(q: &Tensor, k: &Tensor, v: &Tensor, g: &Tensor, beta: &Tensor) -> Result<Tensor> {
    const C: usize = 64;
    let (t, h, dk) = q.dims3()?;
    let dv = v.dim(2)?;
    let dev = q.device();
    let pad = (C - t % C) % C;
    let nc = (t + pad) / C;
    // → [Nc, H, C, X], each chunk contiguous
    let chunks4 = |x: &Tensor, d: usize| -> Result<Tensor> {
        Ok(x.pad_with_zeros(0, 0, pad)?.reshape((nc, C, h, d))?.transpose(1, 2)?.contiguous()?)
    };
    let chunks3 = |x: &Tensor| -> Result<Tensor> {
        Ok(x.pad_with_zeros(0, 0, pad)?.reshape((nc, C, h))?.transpose(1, 2)?.contiguous()?)
    };
    let q = chunks4(q, dk)?;
    let k = chunks4(k, dk)?;
    let v = chunks4(v, dv)?;
    let beta = chunks3(beta)?.unsqueeze(3)?;
    let g = chunks3(g)?.cumsum(2)?; // [Nc, H, C]
    let v_beta = v.broadcast_mul(&beta)?;
    let k_beta = k.broadcast_mul(&beta)?;
    let lower = Tensor::tril2(C, DType::F32, dev)?;
    let eye = Tensor::eye(C, DType::F32, dev)?;
    let strict = (&lower - &eye)?;
    let diff = g.unsqueeze(3)?.broadcast_sub(&g.unsqueeze(2)?)?; // g_i - g_j
    let decay = diff.broadcast_mul(&lower)?.exp()?.broadcast_mul(&lower)?;
    let kt = k.transpose(2, 3)?.contiguous()?;
    let a = k_beta.matmul(&kt)?.mul(&decay)?.broadcast_mul(&strict)?.neg()?;
    // (I - A)^-1 = (I + A)(I + A^2)(I + A^4)...(I + A^32)
    let mut inv = a.broadcast_add(&eye)?;
    let mut p = a;
    for _ in 0..5 {
        p = p.matmul(&p)?;
        inv = (&inv + inv.matmul(&p)?)?;
    }
    let value = inv.matmul(&v_beta)?;
    let eg = g.exp()?.unsqueeze(3)?;
    let k_cumdecay = inv.matmul(&k_beta.broadcast_mul(&eg)?)?;
    let attn = q.matmul(&kt)?.mul(&decay)?;
    let qg = q.broadcast_mul(&eg)?;
    let glast = g.narrow(2, C - 1, 1)?; // [Nc, H, 1]
    let kd = k.broadcast_mul(&glast.broadcast_sub(&g)?.exp()?.unsqueeze(3)?)?;
    let kd_t = kd.transpose(2, 3)?.contiguous()?;
    let state_decay = glast.exp()?.unsqueeze(3)?; // [Nc, H, 1, 1]
    let mut s = Tensor::zeros((h, dk, dv), DType::F32, dev)?;
    let mut outs = Vec::with_capacity(nc);
    for i in 0..nc {
        let v_new = (value.get(i)? - k_cumdecay.get(i)?.matmul(&s)?)?;
        outs.push((qg.get(i)?.matmul(&s)? + attn.get(i)?.matmul(&v_new)?)?);
        s = (s.broadcast_mul(&state_decay.get(i)?)? + kd_t.get(i)?.matmul(&v_new)?)?;
    }
    // [Nc, H, C, Dv] → [T, H, Dv]
    let out = Tensor::stack(&outs, 0)?.transpose(1, 2)?.reshape((nc * C, h, dv))?;
    Ok(out.narrow(0, 0, t)?)
}
