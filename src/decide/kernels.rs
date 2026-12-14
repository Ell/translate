//! Fused recurrent gated-delta-rule kernel (compiled once with NVRTC). The
//! chunked candle-ops version in text.rs is launch-bound at our sequence
//! lengths (dozens of small kernels per layer); this one keeps each value
//! column of the 128×128 state in registers and walks the sequence once.

use std::sync::OnceLock;

use candle_core::backend::BackendStorage;
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::cudarc::nvrtc;
use candle_core::{CudaStorage, CustomOp3, Layout, Result, Shape, Tensor};

const DK: usize = 128;

const SRC: &str = r#"
#define DK 128
extern "C" __global__ void gdn_recurrent_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ out,
    int T, int H, int DV)
{
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const int j = blockIdx.y * 32 + lane;
    __shared__ __align__(16) float sk[DK];
    __shared__ __align__(16) float sq[DK];
    float S[DK];
    #pragma unroll
    for (int i = 0; i < DK; ++i) S[i] = 0.f;
    const float4* q4 = reinterpret_cast<const float4*>(q);
    const float4* k4 = reinterpret_cast<const float4*>(k);
    float4 nq = q4[(size_t)h * (DK / 4) + lane];
    float4 nk = k4[(size_t)h * (DK / 4) + lane];
    for (int t = 0; t < T; ++t) {
        __syncwarp();
        reinterpret_cast<float4*>(sq)[lane] = nq;
        reinterpret_cast<float4*>(sk)[lane] = nk;
        __syncwarp();
        const size_t th = (size_t)t * H + h;
        if (t + 1 < T) {
            nq = q4[(th + H) * (DK / 4) + lane];
            nk = k4[(th + H) * (DK / 4) + lane];
        }
        const float decay = expf(g[th]);
        const float b = beta[th];
        const float vv = v[th * DV + j];
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        #pragma unroll
        for (int i = 0; i < DK; i += 4) {
            S[i] *= decay; S[i + 1] *= decay; S[i + 2] *= decay; S[i + 3] *= decay;
            a0 += S[i] * sk[i]; a1 += S[i + 1] * sk[i + 1]; a2 += S[i + 2] * sk[i + 2]; a3 += S[i + 3] * sk[i + 3];
        }
        const float delta = (vv - ((a0 + a1) + (a2 + a3))) * b;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
        #pragma unroll
        for (int i = 0; i < DK; i += 4) {
            S[i] += sk[i] * delta; S[i + 1] += sk[i + 1] * delta; S[i + 2] += sk[i + 2] * delta; S[i + 3] += sk[i + 3] * delta;
            o0 += S[i] * sq[i]; o1 += S[i + 1] * sq[i + 1]; o2 += S[i + 2] * sq[i + 2]; o3 += S[i + 3] * sq[i + 3];
        }
        out[th * DV + j] = (o0 + o1) + (o2 + o3);
    }
}
"#;

fn ptx() -> std::result::Result<&'static str, String> {
    static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    PTX.get_or_init(|| {
        nvrtc::compile_ptx_with_opts(SRC, nvrtc::CompileOptions { name: Some("decide_gdn.cu".into()), ..Default::default() })
            .map(|p| p.to_src())
            .map_err(|e| format!("nvrtc: {e:?}"))
    })
    .as_ref()
    .map(String::as_str)
    .map_err(Clone::clone)
}

/// True when the kernel compiled (NVRTC present).
pub fn available() -> bool {
    ptx().is_ok()
}

struct GdnOp {
    g: Tensor,
    beta: Tensor,
}

fn slice<'a>(s: &'a CudaStorage, l: &Layout) -> Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, f32>> {
    let sl = s.as_cuda_slice::<f32>()?;
    match l.contiguous_offsets() {
        Some((a, b)) => Ok(sl.slice(a..b)),
        None => candle_core::bail!("gdn kernel: input must be contiguous"),
    }
}

impl CustomOp3 for GdnOp {
    fn name(&self) -> &'static str {
        "gdn-recurrent"
    }

    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> Result<(candle_core::CpuStorage, Shape)> {
        candle_core::bail!("gdn kernel is CUDA-only")
    }

    fn cuda_fwd(&self, qs: &CudaStorage, ql: &Layout, ks: &CudaStorage, kl: &Layout, vs: &CudaStorage, vl: &Layout) -> Result<(CudaStorage, Shape)> {
        let (t, h, dk) = ql.shape().dims3()?;
        let dv = vl.shape().dims3()?.2;
        if dk != DK || dv % 32 != 0 || kl.shape() != ql.shape() {
            candle_core::bail!("gdn kernel: unsupported shapes");
        }
        let dev = qs.device().clone();
        let (gs, gl) = self.g.storage_and_layout();
        let (bs, bl) = self.beta.storage_and_layout();
        let (candle_core::Storage::Cuda(gs), candle_core::Storage::Cuda(bs)) = (&*gs, &*bs) else {
            candle_core::bail!("gdn kernel: g/beta must be on CUDA")
        };
        let (q, k, v, g, b) = (slice(qs, ql)?, slice(ks, kl)?, slice(vs, vl)?, slice(gs, gl)?, slice(bs, bl)?);
        let out = unsafe { dev.alloc::<f32>(t * h * dv) }?;
        let ptx = ptx().map_err(candle_core::Error::msg)?;
        let func = dev.get_or_load_custom_func("gdn_recurrent_f32", "decide_gdn", ptx)?;
        let cfg = LaunchConfig { grid_dim: (h as u32, (dv / 32) as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let (ti, hi, dvi) = (t as i32, h as i32, dv as i32);
        let mut builder = func.builder();
        builder.arg(&q);
        builder.arg(&k);
        builder.arg(&v);
        builder.arg(&g);
        builder.arg(&b);
        builder.arg(&out);
        builder.arg(&ti);
        builder.arg(&hi);
        builder.arg(&dvi);
        unsafe { builder.launch(cfg) }.map_err(|e| candle_core::Error::msg(format!("gdn launch: {e:?}")))?;
        Ok((CudaStorage::wrap_cuda_slice(out, dev), Shape::from((t, h, dv))))
    }
}

/// Same contract as `text::chunk_gated_delta` (f32, contiguous inputs).
pub fn gated_delta(q: &Tensor, k: &Tensor, v: &Tensor, g: &Tensor, beta: &Tensor) -> Result<Tensor> {
    let op = GdnOp { g: g.contiguous()?, beta: beta.contiguous()? };
    q.contiguous()?.apply_op3_no_bwd(&k.contiguous()?, &v.contiguous()?, &op)
}
