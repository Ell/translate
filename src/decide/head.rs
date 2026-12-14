//! Clef's joint schema head (`JointSchemaHead` in joint_schema_model.py):
//! routes evidence from the backbone's hidden states to every option of
//! every question, then scores options jointly. Weights bf16, matmuls in
//! bf16 like the reference, norms/softmax/elementwise in f32.

use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{D, DType, Device, Tensor};

pub struct HeadQuestion {
    /// 0 noul, 1 choice, 2 score
    pub qtype: u32,
    pub span: (usize, usize),
    pub option_spans: Vec<(usize, usize)>,
    /// Mean LM-head row of each option's tokens, f32 `[n_options, hidden]`.
    pub lexical: Tensor,
}

struct Ln {
    w: Tensor,
    b: Tensor,
}

impl Ln {
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        Ok(candle_nn::ops::layer_norm(&x.contiguous()?, &self.w, &self.b, 1e-5)?)
    }
}

struct Lin {
    w: Tensor,
    b: Option<Tensor>,
}

impl Lin {
    /// f32 in, f32 out, bf16 matmul.
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.to_dtype(DType::BF16)?.matmul(&self.w.t()?)?.to_dtype(DType::F32)?;
        Ok(match &self.b {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }
}

struct Mha {
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    heads: usize,
}

impl Mha {
    fn fwd(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let (lq, e) = q.dims2()?;
        let lk = k.dim(0)?;
        let hd = e / self.heads;
        let split = |x: Tensor, l: usize| -> Result<Tensor> { Ok(x.reshape((l, self.heads, hd))?.transpose(0, 1)?.contiguous()?) };
        let q = split(self.q.fwd(q)?, lq)?;
        let k = split(self.k.fwd(k)?, lk)?;
        let v = split(self.v.fwd(v)?, lk)?;
        let scores = (q.to_dtype(DType::BF16)?.matmul(&k.to_dtype(DType::BF16)?.t()?)?.to_dtype(DType::F32)?
            * (hd as f64).powf(-0.5))?;
        let p = candle_nn::ops::softmax_last_dim(&scores)?;
        let o = p.to_dtype(DType::BF16)?.matmul(&v.to_dtype(DType::BF16)?)?.to_dtype(DType::F32)?;
        self.out.fwd(&o.transpose(0, 1)?.reshape((lq, e))?)
    }
}

struct Routing {
    query_norm: Ln,
    memory_norm: Ln,
    attn: Mha,
    ff_norm: Ln,
    ff1: Lin,
    ff2: Lin,
}

struct Decoder {
    norm1: Ln,
    norm2: Ln,
    norm3: Ln,
    self_attn: Mha,
    cross_attn: Mha,
    lin1: Lin,
    lin2: Lin,
}

pub struct JointHead {
    hidden_norm: Ln,
    memory_projection: Lin,
    question_projection: Lin,
    option_question_projection: Lin,
    global_projection: Lin,
    option_context_projection: Lin,
    option_lexical_projection: Lin,
    type_embedding: Tensor,
    evidence: Vec<Routing>,
    option_summary_norm: Ln,
    layers: Vec<Decoder>,
    field_norm: Ln,
    option_norm: Ln,
    scorer1: Lin,
    scorer2: Lin,
    prior_scale: f32,
    joint_scale: f32,
    gate: f32,
}

impl JointHead {
    pub fn load(path: &Path, cfg: &serde_json::Value, dev: &Device) -> Result<Self> {
        let w = candle_core::safetensors::load(path, &Device::Cpu).context("reading joint head")?;
        let get = |n: &str, dt: DType| -> Result<Tensor> {
            Ok(w.get(n).with_context(|| format!("joint head tensor {n}"))?.to_dtype(dt)?.to_device(dev)?)
        };
        let ln = |p: &str| -> Result<Ln> { Ok(Ln { w: get(&format!("{p}.weight"), DType::F32)?, b: get(&format!("{p}.bias"), DType::F32)? }) };
        let lin = |p: &str, bias: bool| -> Result<Lin> {
            Ok(Lin {
                w: get(&format!("{p}.weight"), DType::BF16)?,
                b: if bias { Some(get(&format!("{p}.bias"), DType::F32)?) } else { None },
            })
        };
        let heads = cfg["heads"].as_u64().unwrap_or(16) as usize;
        let width = cfg["width"].as_u64().unwrap_or(1024) as usize;
        let mha = |p: &str| -> Result<Mha> {
            let iw = get(&format!("{p}.in_proj_weight"), DType::BF16)?;
            let ib = get(&format!("{p}.in_proj_bias"), DType::F32)?;
            let part = |i: usize| -> Result<Lin> {
                Ok(Lin { w: iw.narrow(0, i * width, width)?.contiguous()?, b: Some(ib.narrow(0, i * width, width)?.contiguous()?) })
            };
            Ok(Mha { q: part(0)?, k: part(1)?, v: part(2)?, out: lin(&format!("{p}.out_proj"), true)?, heads })
        };
        let n_routing = cfg["routing_layers"].as_u64().unwrap_or(2) as usize;
        let n_layers = cfg["layers"].as_u64().unwrap_or(4) as usize;
        let evidence = (0..n_routing)
            .map(|i| {
                let p = format!("evidence_layers.{i}");
                Ok(Routing {
                    query_norm: ln(&format!("{p}.query_norm"))?,
                    memory_norm: ln(&format!("{p}.memory_norm"))?,
                    attn: mha(&format!("{p}.attention"))?,
                    ff_norm: ln(&format!("{p}.feedforward_norm"))?,
                    ff1: lin(&format!("{p}.feedforward.0"), true)?,
                    ff2: lin(&format!("{p}.feedforward.3"), true)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let layers = (0..n_layers)
            .map(|i| {
                let p = format!("layers.{i}");
                Ok(Decoder {
                    norm1: ln(&format!("{p}.norm1"))?,
                    norm2: ln(&format!("{p}.norm2"))?,
                    norm3: ln(&format!("{p}.norm3"))?,
                    self_attn: mha(&format!("{p}.self_attn"))?,
                    cross_attn: mha(&format!("{p}.multihead_attn"))?,
                    lin1: lin(&format!("{p}.linear1"), true)?,
                    lin2: lin(&format!("{p}.linear2"), true)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let scalar = |n: &str| -> Result<f32> { Ok(w.get(n).with_context(|| format!("joint head tensor {n}"))?.to_dtype(DType::F32)?.to_scalar::<f32>()?) };
        Ok(Self {
            hidden_norm: ln("hidden_norm")?,
            memory_projection: lin("memory_projection", false)?,
            question_projection: lin("question_projection", false)?,
            option_question_projection: lin("option_question_projection", false)?,
            global_projection: lin("global_projection", false)?,
            option_context_projection: lin("option_context_projection", false)?,
            option_lexical_projection: lin("option_lexical_projection", false)?,
            type_embedding: get("type_embedding.weight", DType::F32)?,
            evidence,
            option_summary_norm: ln("option_summary_norm")?,
            layers,
            field_norm: ln("field_norm")?,
            option_norm: ln("option_norm")?,
            scorer1: lin("residual_scorer.0", true)?,
            scorer2: lin("residual_scorer.3", true)?,
            prior_scale: scalar("prior_logit_scale")?,
            joint_scale: scalar("joint_logit_scale")?,
            gate: scalar("residual_gate")?,
        })
    }

    /// `hidden` = backbone final hidden states `[N, hidden]`. Returns one
    /// logit vector per question.
    pub fn forward(&self, hidden: &Tensor, questions: &[HeadQuestion]) -> Result<Vec<Vec<f32>>> {
        let dev = hidden.device();
        let nh = self.hidden_norm.fwd(&hidden.to_dtype(DType::F32)?)?;
        let n = nh.dim(0)?;
        let memory = self.memory_projection.fwd(&nh)?;
        let global = nh.get(n - 1)?;
        let mean_span = |s: (usize, usize)| -> Result<Tensor> { Ok(nh.narrow(0, s.0, s.1 - s.0)?.mean(0)?) };
        let qvec = Tensor::stack(&questions.iter().map(|q| mean_span(q.span)).collect::<Result<Vec<_>>>()?, 0)?;
        let counts: Vec<usize> = questions.iter().map(|q| q.option_spans.len()).collect();
        let mut queries = Vec::with_capacity(questions.len());
        for (qi, q) in questions.iter().enumerate() {
            let ctx = Tensor::stack(&q.option_spans.iter().map(|&s| mean_span(s)).collect::<Result<Vec<_>>>()?, 0)?;
            let oq = (self.option_context_projection.fwd(&ctx)? + self.option_lexical_projection.fwd(&q.lexical)?)?
                .broadcast_add(&self.option_question_projection.fwd(&qvec.narrow(0, qi, 1)?)?)?;
            queries.push(oq);
        }
        let mut routed = Tensor::cat(&queries, 0)?;
        for layer in &self.evidence {
            let nq = layer.query_norm.fwd(&routed)?;
            let nm = layer.memory_norm.fwd(&memory)?;
            routed = (&routed + layer.attn.fwd(&nq, &nm, &nm)?)?;
            let ff = layer.ff2.fwd(&layer.ff1.fwd(&layer.ff_norm.fwd(&routed)?)?.gelu_erf()?)?;
            routed = (routed + ff)?;
        }
        let mut split = Vec::with_capacity(questions.len());
        let mut off = 0;
        for &c in &counts {
            split.push(routed.narrow(0, off, c)?);
            off += c;
        }
        let base = self.question_projection.fwd(&qvec)?;
        let width = base.dim(1)?;
        let mut summaries = Vec::with_capacity(questions.len());
        for (qi, opts) in split.iter().enumerate() {
            let field = base.get(qi)?;
            let w = (opts.matmul(&field.unsqueeze(1)?)?.squeeze(1)? / (width as f64).sqrt())?;
            let w = candle_nn::ops::softmax(&w, 0)?;
            summaries.push(opts.broadcast_mul(&w.unsqueeze(1)?)?.sum(0)?);
        }
        let types = Tensor::new(questions.iter().map(|q| q.qtype).collect::<Vec<u32>>(), dev)?;
        let mut fields = (base
            + self.option_summary_norm.fwd(&Tensor::stack(&summaries, 0)?)?)?
            .broadcast_add(&self.global_projection.fwd(&global.unsqueeze(0)?)?)?
            .add(&self.type_embedding.index_select(&types, 0)?)?;
        for l in &self.layers {
            let x = l.norm1.fwd(&fields)?;
            fields = (&fields + l.self_attn.fwd(&x, &x, &x)?)?;
            let x = l.norm2.fwd(&fields)?;
            fields = (&fields + l.cross_attn.fwd(&x, &memory, &memory)?)?;
            let x = l.norm3.fwd(&fields)?;
            fields = (&fields + l.lin2.fwd(&l.lin1.fwd(&x)?.gelu_erf()?)?)?;
        }
        let fields = self.field_norm.fwd(&fields)?;
        let prior_scale = self.prior_scale.min(100f32.ln()).exp() as f64;
        let joint_scale = self.joint_scale.min(100f32.ln()).exp() as f64;
        let gate = 1.0 / (1.0 + (-self.gate as f64).exp());
        let mut out = Vec::with_capacity(questions.len());
        for (qi, q) in questions.iter().enumerate() {
            let anchor = normalize(&(qvec.get(qi)? + &global)?)?;
            let lex = normalize(&q.lexical)?;
            let prior = (lex.matmul(&anchor.unsqueeze(1)?)?.squeeze(1)? * prior_scale)?;
            let opts = self.option_norm.fwd(&split[qi])?;
            let field = fields.get(qi)?.unsqueeze(0)?.broadcast_as(opts.shape())?.contiguous()?;
            let cos = cosine(&field, &opts)?;
            let feats = Tensor::cat(&[&field, &opts, &(&field * &opts)?, &(&field - &opts)?.abs()?], 1)?;
            let residual = self.scorer2.fwd(&self.scorer1.fwd(&feats)?.gelu_erf()?)?.squeeze(1)?;
            let joint = ((cos * joint_scale)? + residual)?;
            let logits = (prior + (joint * gate)?)?;
            out.push(logits.to_vec1::<f32>()?);
        }
        Ok(out)
    }
}

fn normalize(x: &Tensor) -> Result<Tensor> {
    let norm = x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.clamp(1e-12, f64::MAX)?;
    Ok(x.broadcast_div(&norm)?)
}

fn cosine(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let dot = (a * b)?.sum(D::Minus1)?;
    let na = a.sqr()?.sum(D::Minus1)?.sqrt()?;
    let nb = b.sqr()?.sum(D::Minus1)?.sqrt()?;
    Ok((dot / (na * nb)?.clamp(1e-8, f64::MAX)?)?)
}
