//! Pure-Rust `Candle` implementation of `VieNeuV3TurboForTTS`:
//! - 12-layer Qwen3 GQA Semantic Backbone (`hidden=768, heads=12, kv_heads=4, head_dim=64`,
//!   per-head QK-RMSNorm + half-split RoPE + KV-cache)
//! - Local Acoustic Decoder (`local_num_hidden_layers` 1 or 2 read dynamically from `config.json`,
//!   `heads=8, head_dim=96`, learned `slot_pos_emb [17, 768]`, QK-RMSNorm, KV-cache)
//! - Tied `text_embeddings` (`[419, 768]`), `audio_embeddings.{0..15}` (`[1024, 768]`), and
//!   `xvec_proj` (`Linear(192->768) + LayerNorm(768)`).
//!
//! Loads transparently from:
//! - HuggingFace `.safetensors` checkpoints (`update/model.safetensors` or root `model.safetensors`),
//! - Packed `audiocpp` `.gguf` checkpoints (`vieneu-v3-turbo-q8_0.gguf`, `vieneu-v3-turbo-bf16.gguf`).

use candle_core::{D, DType, Device, Storage, StorageRef, Tensor};
use candle_nn::ops::{silu, softmax_last_dim};
use safetensors::SafeTensors;
use serde_json::Value;
use std::path::Path;

use crate::audiocpp_gguf::{AudiocppGguf, CandleLinear, WeightStore};
use crate::fast_f32 as ff;

// ============================================================================
// 1. Device & Accelerator Selection Helpers
// ============================================================================

pub fn candle_compiled_accelerators() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut acc = vec!["CPU"];
    #[cfg(feature = "accelerate")]
    acc.push("Accelerate");
    #[cfg(feature = "metal")]
    acc.push("Metal");
    #[cfg(feature = "cuda")]
    acc.push("CUDA");
    acc
}

/// True when this binary was compiled with a Candle GPU backend (`cuda` or `metal`).
pub fn candle_has_compiled_gpu() -> bool {
    cfg!(any(feature = "cuda", feature = "metal"))
}

pub fn select_candle_device(want_gpu: bool) -> (Device, DType, &'static str) {
    if want_gpu {
        #[cfg(feature = "cuda")]
        {
            if let Ok(dev) = Device::new_cuda_with_stream(0).or_else(|_| Device::new_cuda(0)) {
                if let Ok(cdev) = dev.as_cuda_device() {
                    // Single dedicated CudaStream owns all weights & ops on the engine worker
                    // thread; disabling per-slice CUevent tracking prevents
                    // CUDA_ERROR_STREAM_CAPTURE_ISOLATION (901).
                    unsafe {
                        cdev.disable_event_tracking();
                    }
                }
                let dtype = DType::BF16;
                return (dev, dtype, "CUDA");
            }
        }
        #[cfg(feature = "metal")]
        {
            if let Ok(dev) = Device::new_metal(0) {
                return (dev, DType::F16, "Metal");
            }
        }
    }
    #[cfg(feature = "accelerate")]
    {
        return (Device::Cpu, DType::F32, "CPU (Accelerate)");
    }
    #[cfg(not(feature = "accelerate"))]
    {
        (Device::Cpu, DType::F32, "CPU")
    }
}

// ============================================================================
// 2. Model Config & Normalization Primitives
// ============================================================================

#[derive(Debug, Clone)]
pub struct CandleTurboConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub max_pos: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub n_vq: usize,
    pub text_vocab_size: usize,
    pub audio_vocab_size: usize,
    pub local_num_hidden_layers: usize,
    pub local_num_attention_heads: usize,
    pub local_head_dim: usize,
}

impl CandleTurboConfig {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let c: Value =
            serde_json::from_str(raw).map_err(|e| format!("config.json lỗi JSON: {e}"))?;
        let get_u = |k: &str, d: usize| c.get(k).and_then(Value::as_u64).map(|v| v as usize).unwrap_or(d);
        let get_f = |k: &str, d: f64| c.get(k).and_then(Value::as_f64).unwrap_or(d);

        let hidden_size = get_u("hidden_size", 768);
        let num_attention_heads = get_u("num_attention_heads", 12);
        let num_key_value_heads = get_u("num_key_value_heads", 4);
        let head_dim = get_u("head_dim", hidden_size / num_attention_heads.max(1));
        let raw_rotary = if let Some(rd) = c.get("rotary_dim").and_then(Value::as_u64) {
            rd as usize
        } else if let Some(f) = c.get("partial_rotary_factor").and_then(Value::as_f64) {
            (head_dim as f64 * f).round() as usize
        } else {
            head_dim
        };
        let mut rotary_dim = raw_rotary.min(head_dim) & !1;
        if rotary_dim == 0 && head_dim >= 2 {
            rotary_dim = head_dim & !1;
        }
        let max_pos = get_u("max_position_embeddings", get_u("max_pos", 2048)).clamp(32, 2048);
        let intermediate_size = get_u("intermediate_size", hidden_size * 3);
        let local_num_attention_heads = get_u("local_num_attention_heads", 8);
        let local_head_dim = hidden_size / local_num_attention_heads.max(1);

        Ok(Self {
            hidden_size,
            num_hidden_layers: get_u("num_hidden_layers", 12),
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rotary_dim,
            max_pos,
            intermediate_size,
            rms_norm_eps: get_f("rms_norm_eps", 1e-6),
            rope_theta: get_f("rope_theta", 10_000.0),
            n_vq: get_u("n_vq", 16),
            text_vocab_size: get_u("text_vocab_size", get_u("vocab_size", 419)),
            audio_vocab_size: get_u("audio_vocab_size", 1024),
            local_num_hidden_layers: get_u("local_num_hidden_layers", 1),
            local_num_attention_heads,
            local_head_dim,
        })
    }
}

struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn load(
        store: &WeightStore<'_>,
        name: &str,
        eps: f64,
        device: &Device,
        dtype: DType,
    ) -> Result<Self, String> {
        let weight = store.load_tensor(name, device, dtype)?;
        Ok(Self { weight, eps })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = if orig_dtype != DType::F32 {
            x.to_dtype(DType::F32)?
        } else {
            x.clone()
        };
        let var = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (var + self.eps)?.sqrt()?.recip()?;
        let normed = x_f32.broadcast_mul(&inv_rms)?;
        let normed = if orig_dtype != DType::F32 {
            normed.to_dtype(orig_dtype)?
        } else {
            normed
        };
        normed.broadcast_mul(&self.weight)
    }
}

// ============================================================================
// 2b. Host FP32 decode-step helpers (CPU / FP32 / dense weights only)
// ============================================================================
//
// Autoregressive decoding feeds one token at a time, so every linear is an `m = 1` GEMV over
// weights that do not fit in cache. The helpers below run those steps directly on host
// slices (`crate::fast_f32`: SIMD FMA dot products split over the rayon pool, fused SwiGLU,
// append-only KV cache) instead of building ~60 small Candle ops per layer. Math stays FP32;
// only the summation order differs from `gemm`. Prefill (`seq > 1`) keeps using Candle.

/// Zero-copy FP32 view of a contiguous CPU tensor (holds the storage read lock).
struct F32View<'a> {
    guard: StorageRef<'a>,
    start: usize,
    len: usize,
}

impl<'a> F32View<'a> {
    fn new(t: &'a Tensor) -> Result<Self, String> {
        let (guard, layout) = t.storage_and_layout();
        if !layout.is_contiguous() {
            return Err("host FP32 kernel: tensor không contiguous".to_string());
        }
        let view = Self {
            start: layout.start_offset(),
            len: layout.shape().elem_count(),
            guard,
        };
        view.try_get()?;
        Ok(view)
    }

    fn try_get(&self) -> Result<&[f32], String> {
        match &*self.guard {
            Storage::Cpu(cpu) => cpu
                .as_slice::<f32>()
                .ok()
                .and_then(|s| s.get(self.start..self.start + self.len))
                .ok_or_else(|| "host FP32 kernel: tensor không phải FP32".to_string()),
            _ => Err("host FP32 kernel: tensor không nằm trên CPU".to_string()),
        }
    }

    #[inline]
    fn get(&self) -> &[f32] {
        // Validated in `new`; storage cannot change while the read guard is held.
        self.try_get().unwrap_or(&[])
    }
}

/// Host view of a bias-free linear weight: FP32 tensor storage or raw GGUF Q8_0 blocks.
enum LinView<'a> {
    F32(F32View<'a>),
    Q8(std::borrow::Cow<'a, [u8]>),
}

impl LinView<'_> {
    #[inline]
    fn get(&self) -> ff::W<'_> {
        match self {
            LinView::F32(v) => ff::W::F32(v.get()),
            LinView::Q8(b) => ff::W::Q8(b),
        }
    }
}

/// The Q8_0 CPU tensor behind a bias-free quantized linear whose rows are whole blocks.
fn linear_q8(lin: &CandleLinear) -> Option<&candle_core::quantized::QTensor> {
    use candle_core::quantized::{GgmlDType, QMatMul};
    match lin {
        CandleLinear::Quantized {
            qmatmul: QMatMul::QTensor(qt),
            bias: None,
        } if qt.dtype() == GgmlDType::Q8_0
            && qt.device().is_cpu()
            && qt.rank() == 2
            && qt.shape().dims()[1].is_multiple_of(ff::Q8_BLOCK) =>
        {
            Some(qt)
        }
        _ => None,
    }
}

fn linear_view(lin: &CandleLinear) -> Result<LinView<'_>, String> {
    if let Some(qt) = linear_q8(lin) {
        let data = qt
            .data()
            .map_err(|e| format!("host Q8_0 kernel: không đọc được trọng số: {e}"))?;
        let dims = qt.shape().dims();
        let need = dims[0] * dims[1] / ff::Q8_BLOCK * ff::Q8_BLOCK_BYTES;
        if data.len() < need {
            return Err("host Q8_0 kernel: kích thước trọng số không khớp".to_string());
        }
        return Ok(LinView::Q8(data));
    }
    let w = lin
        .dense_weight_no_bias()
        .ok_or_else(|| "host kernel: linear không phải dense/Q8_0 không bias".to_string())?;
    F32View::new(w).map(LinView::F32)
}

fn linear_host_ok(lin: &CandleLinear) -> bool {
    linear_q8(lin).is_some()
        || lin
            .dense_weight_no_bias()
            .is_some_and(|w| w.dtype() == DType::F32 && w.device().is_cpu() && w.is_contiguous())
}

/// Append-only host KV cache of one layer: per KV head a row-major `[len, head_dim]` buffer.
#[derive(Clone, Default)]
struct HostKv {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

impl HostKv {
    fn new(heads: usize) -> Self {
        Self {
            k: vec![Vec::new(); heads],
            v: vec![Vec::new(); heads],
            len: 0,
        }
    }

    /// Imports a Candle cache entry of shape `[1, heads, seq, head_dim]`.
    fn from_tensors(k: &Tensor, v: &Tensor) -> candle_core::Result<Self> {
        let (_, heads, seq, hd) = k.dims4()?;
        let split = |t: &Tensor| -> candle_core::Result<Vec<Vec<f32>>> {
            let flat = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            Ok(flat.chunks(seq * hd).map(|c| c.to_vec()).collect())
        };
        let out = Self {
            k: split(k)?,
            v: split(v)?,
            len: seq,
        };
        debug_assert_eq!(out.k.len(), heads);
        Ok(out)
    }

    /// Appends one position: `k` / `v` are `[heads * head_dim]`.
    fn push(&mut self, k: &[f32], v: &[f32], hd: usize) {
        for (dst, src) in self.k.iter_mut().zip(k.chunks_exact(hd)) {
            dst.extend_from_slice(src);
        }
        for (dst, src) in self.v.iter_mut().zip(v.chunks_exact(hd)) {
            dst.extend_from_slice(src);
        }
        self.len += 1;
    }
}

/// Reusable buffers for the host decode steps.
#[derive(Default)]
struct HostScratch {
    h: Vec<f32>,
    qkv: Vec<f32>,
    attn: Vec<f32>,
    act: Vec<f32>,
    gate: Vec<f32>,
    out: Vec<f32>,
    scores: Vec<f32>,
}

fn resize(buf: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if buf.len() != n {
        buf.resize(n, 0.0);
    }
    &mut buf[..]
}

/// In-place per-head RMSNorm over `head_dim` chunks.
fn rms_norm_heads(x: &mut [f32], weight: &[f32], eps: f32, hd: usize) {
    for head in x.chunks_exact_mut(hd) {
        let inv = 1.0 / (ff::dot(head, head) / hd as f32 + eps).sqrt();
        for (v, w) in head.iter_mut().zip(weight) {
            *v = *v * inv * w;
        }
    }
}

/// In-place half-split RoPE of every `head_dim` chunk at absolute position `pos`.
fn rope_heads(x: &mut [f32], inv_freq: &[f64], pos: usize, hd: usize) {
    let half = hd / 2;
    for head in x.chunks_exact_mut(hd) {
        let (x1, x2) = head.split_at_mut(half);
        for d in 0..half {
            let ang = pos as f64 * inv_freq[d];
            let (cos, sin) = (ang.cos() as f32, ang.sin() as f32);
            let (a, b) = (x1[d], x2[d]);
            x1[d] = a * cos - b * sin;
            x2[d] = b * cos + a * sin;
        }
    }
}

/// Single-query attention over the host cache: `q` is `[q_heads * hd]`, query head `j`
/// attends KV head `j / n_rep` (same mapping as `repeat_kv`). Writes `[q_heads * hd]`.
fn host_attend(q: &[f32], kv: &HostKv, n_rep: usize, hd: usize, scores: &mut Vec<f32>, out: &mut [f32]) {
    let scale = (1.0 / (hd as f64).sqrt()) as f32;
    let len = kv.len;
    let scores = resize(scores, len);
    for (j, (qh, oh)) in q.chunks_exact(hd).zip(out.chunks_exact_mut(hd)).enumerate() {
        let kh = j / n_rep;
        ff::gemv_serial(&kv.k[kh], qh, scores);
        for s in scores.iter_mut() {
            *s *= scale;
        }
        ff::softmax_inplace(scores);
        ff::weighted_rows_sum(scores, &kv.v[kh], hd, oh);
    }
}

// ============================================================================
// 3. Qwen3 Semantic Backbone (with Per-Head QK-RMSNorm & Half-Split RoPE)
// ============================================================================

struct Qwen3Layer {
    input_layernorm: RmsNorm,
    q_proj: CandleLinear,
    k_proj: CandleLinear,
    v_proj: CandleLinear,
    o_proj: CandleLinear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    gate_proj: CandleLinear,
    up_proj: CandleLinear,
    down_proj: CandleLinear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

pub struct SemanticKvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
    /// Host copy used by the FP32 decode kernels; when non-empty it supersedes `layers`.
    host: Vec<HostKv>,
    scratch: HostScratch,
}

impl SemanticKvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
            host: Vec::new(),
            scratch: HostScratch::default(),
        }
    }

    pub fn seq_len(&self) -> usize {
        if let Some(kv) = self.host.first() {
            return kv.len;
        }
        self.layers
            .first()
            .and_then(|opt| opt.as_ref())
            .and_then(|(k, _)| k.dim(2).ok())
            .unwrap_or(0)
    }
}

fn repeat_kv(x: &Tensor, n_rep: usize) -> candle_core::Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, kv_heads, seq, head_dim) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, kv_heads, n_rep, seq, head_dim))?
        .reshape((b, kv_heads * n_rep, seq, head_dim))?
        .contiguous()
}

/// Applies standard Qwen3/Llama half-split RoPE to `[B, H, S, D]`:
/// `out = [x1 * cos - x2 * sin, x2 * cos + x1 * sin]`.
fn apply_half_split_rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> candle_core::Result<Tensor> {
    let d = x.dim(3)?;
    let half = d / 2;
    let x1 = x.narrow(3, 0, half)?;
    let x2 = x.narrow(3, half, half)?;
    let o1 = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
    let o2 = (x2.broadcast_mul(cos)? + x1.broadcast_mul(sin)?)?;
    Tensor::cat(&[&o1, &o2], 3)
}

impl Qwen3Layer {
    fn load(
        store: &WeightStore<'_>,
        layer_idx: usize,
        cfg: &CandleTurboConfig,
        device: &Device,
        dtype: DType,
    ) -> Result<Self, String> {
        let p = format!("semantic_backbone.layers.{layer_idx}");
        Ok(Self {
            input_layernorm: RmsNorm::load(
                store,
                &format!("{p}.input_layernorm.weight"),
                cfg.rms_norm_eps,
                device,
                dtype,
            )?,
            q_proj: store.load_linear(
                &format!("{p}.self_attn.q_proj.weight"),
                None,
                device,
                dtype,
            )?,
            k_proj: store.load_linear(
                &format!("{p}.self_attn.k_proj.weight"),
                None,
                device,
                dtype,
            )?,
            v_proj: store.load_linear(
                &format!("{p}.self_attn.v_proj.weight"),
                None,
                device,
                dtype,
            )?,
            o_proj: store.load_linear(
                &format!("{p}.self_attn.o_proj.weight"),
                None,
                device,
                dtype,
            )?,
            q_norm: RmsNorm::load(
                store,
                &format!("{p}.self_attn.q_norm.weight"),
                cfg.rms_norm_eps,
                device,
                dtype,
            )?,
            k_norm: RmsNorm::load(
                store,
                &format!("{p}.self_attn.k_norm.weight"),
                cfg.rms_norm_eps,
                device,
                dtype,
            )?,
            post_attention_layernorm: RmsNorm::load(
                store,
                &format!("{p}.post_attention_layernorm.weight"),
                cfg.rms_norm_eps,
                device,
                dtype,
            )?,
            gate_proj: store.load_linear(
                &format!("{p}.mlp.gate_proj.weight"),
                None,
                device,
                dtype,
            )?,
            up_proj: store.load_linear(&format!("{p}.mlp.up_proj.weight"), None, device, dtype)?,
            down_proj: store.load_linear(
                &format!("{p}.mlp.down_proj.weight"),
                None,
                device,
                dtype,
            )?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        causal_mask: Option<&Tensor>,
        kv_slot: &mut Option<(Tensor, Tensor)>,
    ) -> candle_core::Result<Tensor> {
        let (b, s, hidden) = x.dims3()?;
        let dtype = x.dtype();
        let h = self.input_layernorm.forward(x)?;

        let q = self
            .q_proj
            .forward(&h)?
            .reshape((b, s, self.num_heads, self.head_dim))?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;

        let k = self
            .k_proj
            .forward(&h)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;

        let v = self
            .v_proj
            .forward(&h)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_half_split_rope(&q, cos, sin)?;
        let k = apply_half_split_rope(&k, cos, sin)?;

        let (k_all, v_all) = match kv_slot.take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            None => (k, v),
        };
        *kv_slot = Some((k_all.clone(), v_all.clone()));

        let n_rep = self.num_heads / self.num_kv_heads;
        let k_rep = repeat_kv(&k_all, n_rep)?;
        let v_rep = repeat_kv(&v_all, n_rep)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let q_f32 = if dtype != DType::F32 {
            q.to_dtype(DType::F32)?
        } else {
            q
        };
        let k_f32 = if dtype != DType::F32 {
            k_rep.to_dtype(DType::F32)?
        } else {
            k_rep
        };
        let v_f32 = if dtype != DType::F32 {
            v_rep.to_dtype(DType::F32)?
        } else {
            v_rep
        };

        let mut scores = (q_f32 * scale)?.matmul(&k_f32.transpose(2, 3)?.contiguous()?)?;
        if let Some(mask) = causal_mask {
            scores = scores.broadcast_add(mask)?;
        }
        let probs = softmax_last_dim(&scores)?;
        let attn = probs
            .matmul(&v_f32)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, hidden))?;
        let attn = if dtype != DType::F32 {
            attn.to_dtype(dtype)?
        } else {
            attn
        };
        let x = (x + self.o_proj.forward(&attn)?)?;

        let mlp_in = self.post_attention_layernorm.forward(&x)?;
        let gate = silu(&self.gate_proj.forward(&mlp_in)?)?;
        let up = self.up_proj.forward(&mlp_in)?;
        let mlp_out = self.down_proj.forward(&(gate * up)?)?;
        x + mlp_out
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_batched(
        &self,
        model: &CandleV3Turbo,
        x: &Tensor,
        pos_u32: &Tensor,
        attn_bias_5d: &Tensor,
    ) -> candle_core::Result<(Tensor, (Tensor, Tensor))> {
        let (b, t_max, _) = x.dims3()?;
        let h_q = self.num_heads;
        let h_kv = self.num_kv_heads;
        let d = self.head_dim;
        let g = h_q / h_kv;
        let scale = 1.0 / (d as f64).sqrt();

        let h = candle_nn::ops::rms_norm(
            &x.contiguous()?,
            &self.input_layernorm.weight,
            self.input_layernorm.eps as f32,
        )?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((b, t_max, h_q, d))?
            .contiguous()?;
        let q = candle_nn::ops::rms_norm(&q, &self.q_norm.weight, self.q_norm.eps as f32)?
            .transpose(1, 2)?
            .contiguous()?;

        let k = self
            .k_proj
            .forward(&h)?
            .reshape((b, t_max, h_kv, d))?
            .contiguous()?;
        let k = candle_nn::ops::rms_norm(&k, &self.k_norm.weight, self.k_norm.eps as f32)?
            .transpose(1, 2)?
            .contiguous()?;

        let v = self
            .v_proj
            .forward(&h)?
            .reshape((b, t_max, h_kv, d))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = model.apply_batched_rope(&q, pos_u32)?;
        let k = model.apply_batched_rope(&k, pos_u32)?;

        // 5D GQA Query-Folding: zero repeat_kv copies, zero k.t().contiguous(), stays in model dtype.
        let q_fold = q.reshape((b, h_kv, g * t_max, d))?;
        let scores_5d = (q_fold * scale)?
            .matmul(&k.t()?)?
            .reshape((b, h_kv, g, t_max, t_max))?
            .broadcast_add(attn_bias_5d)?;
        let probs = softmax_last_dim(&scores_5d.reshape((b, h_kv, g * t_max, t_max))?)?;
        let attn = probs
            .matmul(&v)?
            .reshape((b, h_q, t_max, d))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t_max, h_q * d))?;
        let x = (x + self.o_proj.forward(&attn)?)?;

        let mlp_in = candle_nn::ops::rms_norm(
            &x.contiguous()?,
            &self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps as f32,
        )?;
        let gate = silu(&self.gate_proj.forward(&mlp_in)?)?;
        let up = self.up_proj.forward(&mlp_in)?;
        let mlp_out = self.down_proj.forward(&(gate * up)?)?;
        let out = (x + mlp_out)?;
        Ok((out, (k, v)))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step_scatter(
        &self,
        model: &CandleV3Turbo,
        x_step: &Tensor,
        rope_pos_u32: &Tensor,
        kv_scatter_idx: &Tensor,
        attn_bias_4d: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let (b, _, _) = x_step.dims3()?;
        let h_q = self.num_heads;
        let h_kv = self.num_kv_heads;
        let d = self.head_dim;
        let g = h_q / h_kv;
        let scale = 1.0 / (d as f64).sqrt();

        let h = candle_nn::ops::rms_norm(
            &x_step.contiguous()?,
            &self.input_layernorm.weight,
            self.input_layernorm.eps as f32,
        )?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((b, 1, h_q, d))?
            .contiguous()?;
        let q = candle_nn::ops::rms_norm(&q, &self.q_norm.weight, self.q_norm.eps as f32)?
            .transpose(1, 2)?
            .contiguous()?;

        let k = self
            .k_proj
            .forward(&h)?
            .reshape((b, 1, h_kv, d))?
            .contiguous()?;
        let k = candle_nn::ops::rms_norm(&k, &self.k_norm.weight, self.k_norm.eps as f32)?
            .transpose(1, 2)?
            .contiguous()?;

        let v = self
            .v_proj
            .forward(&h)?
            .reshape((b, 1, h_kv, d))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = model.apply_batched_rope(&q, rope_pos_u32)?;
        let k = model.apply_batched_rope(&k, rope_pos_u32)?;

        k_cache.scatter_set(kv_scatter_idx, &k, 2)?;
        v_cache.scatter_set(kv_scatter_idx, &v, 2)?;

        // 4D GQA Query-Folding (Q == 1): zero-copy over persistent KV cache.
        let q_fold = q.reshape((b, h_kv, g, d))?;
        let scores = (q_fold * scale)?
            .matmul(&k_cache.t()?)?
            .broadcast_add(attn_bias_4d)?;
        let probs = softmax_last_dim(&scores)?;
        let attn = probs.matmul(v_cache)?.reshape((b, 1, h_q * d))?;
        let x = (x_step + self.o_proj.forward(&attn)?)?;

        let mlp_in = candle_nn::ops::rms_norm(
            &x.contiguous()?,
            &self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps as f32,
        )?;
        let gate = silu(&self.gate_proj.forward(&mlp_in)?)?;
        let up = self.up_proj.forward(&mlp_in)?;
        let mlp_out = self.down_proj.forward(&(gate * up)?)?;
        x + mlp_out
    }
}

impl Qwen3Layer {
    fn host_ok(&self) -> bool {
        [
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ]
        .into_iter()
        .all(linear_host_ok)
    }

    /// One decode step (`seq == 1`) on host FP32 buffers; updates the residual `x` in place.
    fn host_step(
        &self,
        x: &mut [f32],
        pos: usize,
        inv_freq: &[f64],
        kv: &mut HostKv,
        s: &mut HostScratch,
    ) -> Result<(), String> {
        let hidden = x.len();
        let hd = self.head_dim;
        let (nq, nkv) = (self.num_heads * hd, self.num_kv_heads * hd);
        let eps = self.input_layernorm.eps as f32;

        let ln1 = F32View::new(&self.input_layernorm.weight)?;
        let ln2 = F32View::new(&self.post_attention_layernorm.weight)?;
        let qn = F32View::new(&self.q_norm.weight)?;
        let kn = F32View::new(&self.k_norm.weight)?;
        let (wq, wk, wv) = (
            linear_view(&self.q_proj)?,
            linear_view(&self.k_proj)?,
            linear_view(&self.v_proj)?,
        );
        let wo = linear_view(&self.o_proj)?;
        let (wg, wu, wd) = (
            linear_view(&self.gate_proj)?,
            linear_view(&self.up_proj)?,
            linear_view(&self.down_proj)?,
        );

        // Attention
        let h = resize(&mut s.h, hidden);
        ff::rms_norm(x, ln1.get(), eps, h);
        let qkv = resize(&mut s.qkv, nq + 2 * nkv);
        let (q, rest) = qkv.split_at_mut(nq);
        let (k, v) = rest.split_at_mut(nkv);
        ff::gemv3_w(
            [wq.get(), wk.get(), wv.get()],
            h,
            [&mut *q, &mut *k, &mut *v],
        );
        rms_norm_heads(q, qn.get(), eps, hd);
        rms_norm_heads(k, kn.get(), eps, hd);
        rope_heads(q, inv_freq, pos, hd);
        rope_heads(k, inv_freq, pos, hd);
        kv.push(k, v, hd);

        let attn = resize(&mut s.attn, nq);
        host_attend(q, kv, self.num_heads / self.num_kv_heads, hd, &mut s.scores, attn);
        let out = resize(&mut s.out, hidden);
        ff::gemv_w(wo.get(), attn, out);
        for (xv, o) in x.iter_mut().zip(out.iter()) {
            *xv += o;
        }

        // SwiGLU MLP
        ff::rms_norm(x, ln2.get(), eps, h);
        let inter = wg.get().rows(hidden);
        let act = resize(&mut s.act, inter);
        let gate = resize(&mut s.gate, inter);
        ff::gemv_silu_gate_w(wg.get(), wu.get(), h, act, gate);
        ff::gemv_w(wd.get(), act, out);
        for (xv, o) in x.iter_mut().zip(out.iter()) {
            *xv += o;
        }
        Ok(())
    }
}

// ============================================================================
// 4. Local Acoustic Decoder (No RoPE, Learned slot_pos_emb, QK-RMSNorm)
// ============================================================================

struct AcousticLayer {
    norm1: RmsNorm,
    qkv: CandleLinear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    o_proj: CandleLinear,
    norm2: RmsNorm,
    ff_gate: CandleLinear,
    ff_up: CandleLinear,
    ff_down: CandleLinear,
    num_heads: usize,
    head_dim: usize,
}

impl AcousticLayer {
    fn load(
        store: &WeightStore<'_>,
        layer_idx: usize,
        cfg: &CandleTurboConfig,
        device: &Device,
        dtype: DType,
    ) -> Result<Self, String> {
        let p = format!("acoustic_decoder.layers.{layer_idx}");
        Ok(Self {
            norm1: RmsNorm::load(
                store,
                &format!("{p}.norm1.weight"),
                cfg.rms_norm_eps,
                device,
                dtype,
            )?,
            qkv: store.load_linear(&format!("{p}.attn.qkv.weight"), None, device, dtype)?,
            q_norm: RmsNorm::load(
                store,
                &format!("{p}.attn.q_norm.weight"),
                cfg.rms_norm_eps,
                device,
                dtype,
            )?,
            k_norm: RmsNorm::load(
                store,
                &format!("{p}.attn.k_norm.weight"),
                cfg.rms_norm_eps,
                device,
                dtype,
            )?,
            o_proj: store.load_linear(&format!("{p}.attn.o_proj.weight"), None, device, dtype)?,
            norm2: RmsNorm::load(
                store,
                &format!("{p}.norm2.weight"),
                cfg.rms_norm_eps,
                device,
                dtype,
            )?,
            ff_gate: store.load_linear(&format!("{p}.ff_gate.weight"), None, device, dtype)?,
            ff_up: store.load_linear(&format!("{p}.ff_up.weight"), None, device, dtype)?,
            ff_down: store.load_linear(&format!("{p}.ff_down.weight"), None, device, dtype)?,
            num_heads: cfg.local_num_attention_heads,
            head_dim: cfg.local_head_dim,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        causal_mask: Option<&Tensor>,
        kv_slot: &mut Option<(Tensor, Tensor)>,
    ) -> candle_core::Result<Tensor> {
        let (b, s, hidden) = x.dims3()?;
        let dtype = x.dtype();
        let h = self.norm1.forward(x)?;
        let qkv = self
            .qkv
            .forward(&h)?
            .reshape((b, s, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?; // [b, s, heads, hd]
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;

        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;

        let (k_all, v_all) = match kv_slot.take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            None => (k, v),
        };
        *kv_slot = Some((k_all.clone(), v_all.clone()));

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let q_f32 = if dtype != DType::F32 {
            q.to_dtype(DType::F32)?
        } else {
            q
        };
        let k_f32 = if dtype != DType::F32 {
            k_all.to_dtype(DType::F32)?
        } else {
            k_all
        };
        let v_f32 = if dtype != DType::F32 {
            v_all.to_dtype(DType::F32)?
        } else {
            v_all
        };

        let mut scores = (q_f32 * scale)?.matmul(&k_f32.transpose(2, 3)?.contiguous()?)?;
        if let Some(mask) = causal_mask {
            scores = scores.broadcast_add(mask)?;
        }
        let probs = softmax_last_dim(&scores)?;
        let attn = probs
            .matmul(&v_f32)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, hidden))?;
        let attn = if dtype != DType::F32 {
            attn.to_dtype(dtype)?
        } else {
            attn
        };
        let x = (x + self.o_proj.forward(&attn)?)?;

        let ff_in = self.norm2.forward(&x)?;
        let gate = silu(&self.ff_gate.forward(&ff_in)?)?;
        let up = self.ff_up.forward(&ff_in)?;
        let ff_out = self.ff_down.forward(&(gate * up)?)?;
        x + ff_out
    }

    fn forward_step0_batched(
        &self,
        x: &Tensor,
        ac_step0_mask: &Tensor,
        ac_k: &Tensor,
        ac_v: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let (b, _, _) = x.dims3()?;
        let h_ac = self.num_heads;
        let d = self.head_dim;
        let scale = 1.0 / (d as f64).sqrt();

        let h_in = candle_nn::ops::rms_norm(&x.contiguous()?, &self.norm1.weight, self.norm1.eps as f32)?;
        let qkv = self.qkv.forward(&h_in)?.reshape((b, 2, 3, h_ac, d))?;
        let q_raw = qkv.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
        let k_raw = qkv.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;

        let q = candle_nn::ops::rms_norm(&q_raw, &self.q_norm.weight, self.q_norm.eps as f32)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = candle_nn::ops::rms_norm(&k_raw, &self.k_norm.weight, self.k_norm.eps as f32)?
            .transpose(1, 2)?
            .contiguous()?;

        ac_k.slice_set(&k, 2, 0)?;
        ac_v.slice_set(&v, 2, 0)?;

        let scores = (q * scale)?.matmul(&k.t()?)?.broadcast_add(ac_step0_mask)?;
        let probs = softmax_last_dim(&scores)?;
        let attn = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, 2, h_ac * d))?;
        let x = (x + self.o_proj.forward(&attn)?)?;

        let ff_in = candle_nn::ops::rms_norm(&x.contiguous()?, &self.norm2.weight, self.norm2.eps as f32)?;
        let gate = silu(&self.ff_gate.forward(&ff_in)?)?;
        let up = self.ff_up.forward(&ff_in)?;
        let ff_out = self.ff_down.forward(&(gate * up)?)?;
        x + ff_out
    }

    fn forward_step_ch_batched(
        &self,
        x: &Tensor,
        pos_idx: usize,
        ac_k: &Tensor,
        ac_v: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let (b, _, _) = x.dims3()?;
        let h_ac = self.num_heads;
        let d = self.head_dim;
        let scale = 1.0 / (d as f64).sqrt();

        let h_in = candle_nn::ops::rms_norm(&x.contiguous()?, &self.norm1.weight, self.norm1.eps as f32)?;
        let qkv = self.qkv.forward(&h_in)?.reshape((b, 1, 3, h_ac, d))?;
        let q_raw = qkv.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
        let k_raw = qkv.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;

        let q = candle_nn::ops::rms_norm(&q_raw, &self.q_norm.weight, self.q_norm.eps as f32)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = candle_nn::ops::rms_norm(&k_raw, &self.k_norm.weight, self.k_norm.eps as f32)?
            .transpose(1, 2)?
            .contiguous()?;

        ac_k.slice_set(&k, 2, pos_idx)?;
        ac_v.slice_set(&v, 2, pos_idx)?;

        let k_sub = ac_k.narrow(2, 0, pos_idx + 1)?;
        let v_sub = ac_v.narrow(2, 0, pos_idx + 1)?;
        let scores = (q * scale)?.matmul(&k_sub.t()?)?;
        let probs = softmax_last_dim(&scores)?;
        let attn = probs.matmul(&v_sub)?.reshape((b, 1, h_ac * d))?;
        let x = (x + self.o_proj.forward(&attn)?)?;

        let ff_in = candle_nn::ops::rms_norm(&x.contiguous()?, &self.norm2.weight, self.norm2.eps as f32)?;
        let gate = silu(&self.ff_gate.forward(&ff_in)?)?;
        let up = self.ff_up.forward(&ff_in)?;
        let ff_out = self.ff_down.forward(&(gate * up)?)?;
        x + ff_out
    }
}

impl AcousticLayer {
    fn host_ok(&self) -> bool {
        [&self.qkv, &self.o_proj, &self.ff_gate, &self.ff_up, &self.ff_down]
            .into_iter()
            .all(linear_host_ok)
    }

    /// One codebook step (`seq == 1`) on host FP32 buffers; updates `x` in place.
    fn host_step(&self, x: &mut [f32], kv: &mut HostKv, s: &mut HostScratch) -> Result<(), String> {
        let hidden = x.len();
        let hd = self.head_dim;
        let n = self.num_heads * hd;
        let eps = self.norm1.eps as f32;

        let n1 = F32View::new(&self.norm1.weight)?;
        let n2 = F32View::new(&self.norm2.weight)?;
        let qn = F32View::new(&self.q_norm.weight)?;
        let kn = F32View::new(&self.k_norm.weight)?;
        let wqkv = linear_view(&self.qkv)?;
        let wo = linear_view(&self.o_proj)?;
        let (wg, wu, wd) = (
            linear_view(&self.ff_gate)?,
            linear_view(&self.ff_up)?,
            linear_view(&self.ff_down)?,
        );

        let h = resize(&mut s.h, hidden);
        ff::rms_norm(x, n1.get(), eps, h);
        // `qkv` rows are laid out as [q | k | v], each `[heads * head_dim]`.
        let qkv = resize(&mut s.qkv, 3 * n);
        ff::gemv_w(wqkv.get(), h, qkv);
        let (q, rest) = qkv.split_at_mut(n);
        let (k, v) = rest.split_at_mut(n);
        rms_norm_heads(q, qn.get(), eps, hd);
        rms_norm_heads(k, kn.get(), eps, hd);
        kv.push(k, v, hd);

        let attn = resize(&mut s.attn, n);
        host_attend(q, kv, 1, hd, &mut s.scores, attn);
        let out = resize(&mut s.out, hidden);
        ff::gemv_w(wo.get(), attn, out);
        for (xv, o) in x.iter_mut().zip(out.iter()) {
            *xv += o;
        }

        ff::rms_norm(x, n2.get(), eps, h);
        let inter = wg.get().rows(hidden);
        let act = resize(&mut s.act, inter);
        let gate = resize(&mut s.gate, inter);
        ff::gemv_silu_gate_w(wg.get(), wu.get(), h, act, gate);
        ff::gemv_w(wd.get(), act, out);
        for (xv, o) in x.iter_mut().zip(out.iter()) {
            *xv += o;
        }
        Ok(())
    }
}

pub struct AcousticKvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
    host: Vec<HostKv>,
    scratch: HostScratch,
}

impl AcousticKvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
            host: Vec::new(),
            scratch: HostScratch::default(),
        }
    }
}

// ============================================================================
// 5. Public CandleV3Turbo Engine Core
// ============================================================================

pub struct CandleV3Turbo {
    pub device: Device,
    pub dtype: DType,
    pub cfg: CandleTurboConfig,
    pub backend_label: String,
    pub is_quantized: bool,
    // CPU-side FP32 embeddings & xvec projection for fast, exact host-side lookup & head matvec
    pub text_emb_f32: Vec<f32>,  // [text_vocab, hidden]
    pub audio_emb_f32: Vec<f32>, // [n_vq, audio_vocab, hidden]
    pub text_vocab: usize,
    pub audio_vocab: usize,
    pub xvec_w: Option<Vec<f32>>,    // [hidden, spk_dim]
    pub xvec_b: Option<Vec<f32>>,    // [hidden]
    pub xvec_ln_w: Option<Vec<f32>>, // [hidden]
    pub xvec_ln_b: Option<Vec<f32>>, // [hidden]
    pub spk_dim: usize,
    // Device-side model weights
    semantic_layers: Vec<Qwen3Layer>,
    semantic_norm: RmsNorm,
    inv_freq: Vec<f64>,
    slot_pos_emb: Tensor, // [17, hidden] in compute dtype
    acoustic_layers: Vec<AcousticLayer>,
    acoustic_norm: RmsNorm,
    /// CPU / FP32 / dense weights: decode steps run on the host FP32 kernels.
    host_fast: bool,
    slot_pos_emb_f32: Vec<f32>, // [17 * hidden], only filled when `host_fast`
    // Precomputed device-resident tables for zero-HtoD batched decode & CUDA Graphs
    rope_cos_dev: Tensor,       // [max_pos, rotary_dim / 2] in compute dtype
    rope_sin_dev: Tensor,       // [max_pos, rotary_dim / 2] in compute dtype
    slot_pos_rows: Vec<Tensor>, // each [1, 1, hidden] contiguous in compute dtype
    ac_step0_mask: Tensor,      // [1, 1, 2, 2] in compute dtype
}

impl CandleV3Turbo {
    pub fn load_from_safetensors_dir(
        checkpoint_dir: &Path,
        want_gpu: bool,
    ) -> Result<(Self, String, String), String> {
        // Prefer `update/` (1-layer fast acoustic decoder) over root directory (2-layer)
        let sub_dir = if checkpoint_dir.join("update").join("model.safetensors").is_file() {
            checkpoint_dir.join("update")
        } else if checkpoint_dir.join("model.safetensors").is_file() {
            checkpoint_dir.to_path_buf()
        } else {
            return Err(format!(
                "Không tìm thấy `update/model.safetensors` hoặc `model.safetensors` tại {}.",
                checkpoint_dir.display()
            ));
        };

        let cfg_raw = std::fs::read_to_string(sub_dir.join("config.json")).or_else(|_| {
            std::fs::read_to_string(checkpoint_dir.join("config.json"))
                .map_err(|e| format!("Không đọc được config.json trong {}: {e}", sub_dir.display()))
        })?;
        let tok_raw = std::fs::read_to_string(sub_dir.join("tokenizer.json")).or_else(|_| {
            std::fs::read_to_string(checkpoint_dir.join("tokenizer.json")).map_err(|e| {
                format!("Không đọc được tokenizer.json trong {}: {e}", sub_dir.display())
            })
        })?;

        let st_bytes = std::fs::read(sub_dir.join("model.safetensors")).map_err(|e| {
            format!(
                "Không đọc được {}: {e}",
                sub_dir.join("model.safetensors").display()
            )
        })?;
        let st = SafeTensors::deserialize(&st_bytes)
            .map_err(|e| format!("Lỗi đọc safetensors: {e}"))?;
        let store = WeightStore::from_safetensors(st, "");
        let model = Self::load_with_store(&cfg_raw, &store, want_gpu, None)?;
        Ok((model, cfg_raw, tok_raw))
    }

    pub fn load_from_gguf(
        gguf: &AudiocppGguf,
        want_gpu: bool,
    ) -> Result<(Self, String, String), String> {
        let cfg_raw = gguf.embedded_file_utf8("config.json")?;
        let tok_raw = gguf.embedded_file_utf8("tokenizer.json")?;
        let store = WeightStore::from_gguf(gguf, "model_weights/");
        let wt_tag = gguf.weight_type.to_ascii_uppercase();
        let model = Self::load_with_store(&cfg_raw, &store, want_gpu, Some(wt_tag.as_str()))?;
        Ok((model, cfg_raw, tok_raw))
    }

    fn load_with_store(
        cfg_raw: &str,
        store: &WeightStore<'_>,
        want_gpu: bool,
        gguf_weight_tag: Option<&str>,
    ) -> Result<Self, String> {
        let cfg = CandleTurboConfig::from_json_str(cfg_raw)?;
        let (device, dtype, dev_label) = select_candle_device(want_gpu);

        // Embeddings (loaded to CPU F32 for fast host-side lookup & tied LM heads)
        let text_emb_t = store.load_tensor("text_embeddings.weight", &Device::Cpu, DType::F32)?;
        let t_dims = text_emb_t.dims();
        if t_dims.len() != 2 {
            return Err(format!("text_embeddings.weight shape không hợp lệ: {t_dims:?}"));
        }
        let text_vocab = t_dims[0];
        let hidden = t_dims[1];
        let text_emb_f32 = text_emb_t
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| format!("Lỗi đọc text_embeddings: {e}"))?;

        let mut audio_emb_f32 = Vec::with_capacity(cfg.n_vq * cfg.audio_vocab_size * hidden);
        let mut audio_vocab = cfg.audio_vocab_size;
        for ch in 0..cfg.n_vq {
            let a_t = store.load_tensor(
                &format!("audio_embeddings.{ch}.weight"),
                &Device::Cpu,
                DType::F32,
            )?;
            let a_dims = a_t.dims();
            if a_dims.len() != 2 || a_dims[1] != hidden {
                return Err(format!(
                    "audio_embeddings.{ch}.weight shape không hợp lệ: {a_dims:?}"
                ));
            }
            audio_vocab = a_dims[0];
            let v = a_t
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| format!("Lỗi đọc audio_embeddings.{ch}: {e}"))?;
            audio_emb_f32.extend_from_slice(&v);
        }

        // Optional xvec_proj (Linear(192->768) + LayerNorm(768))
        let (xvec_w, xvec_b, xvec_ln_w, xvec_ln_b, spk_dim) =
            if store.contains("xvec_proj.0.weight") {
                let w_t = store.load_tensor("xvec_proj.0.weight", &Device::Cpu, DType::F32)?;
                let spk_dim = w_t.dims().get(1).copied().unwrap_or(192);
                let w = w_t
                    .flatten_all()
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| format!("Lỗi đọc xvec_proj.0.weight: {e}"))?;
                let b = store
                    .load_tensor("xvec_proj.0.bias", &Device::Cpu, DType::F32)?
                    .flatten_all()
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| format!("Lỗi đọc xvec_proj.0.bias: {e}"))?;
                let ln_w = store
                    .load_tensor("xvec_proj.1.weight", &Device::Cpu, DType::F32)?
                    .flatten_all()
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| format!("Lỗi đọc xvec_proj.1.weight: {e}"))?;
                let ln_b = store
                    .load_tensor("xvec_proj.1.bias", &Device::Cpu, DType::F32)?
                    .flatten_all()
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| format!("Lỗi đọc xvec_proj.1.bias: {e}"))?;
                (Some(w), Some(b), Some(ln_w), Some(ln_b), spk_dim)
            } else {
                (None, None, None, None, 192)
            };

        let mut semantic_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            semantic_layers.push(Qwen3Layer::load(store, i, &cfg, &device, dtype)?);
        }
        let semantic_norm = RmsNorm::load(
            store,
            "semantic_backbone.norm.weight",
            cfg.rms_norm_eps,
            &device,
            dtype,
        )?;

        let slot_pos_emb =
            store.load_tensor("acoustic_decoder.slot_pos_emb.weight", &device, dtype)?;
        let mut acoustic_layers = Vec::with_capacity(cfg.local_num_hidden_layers);
        for i in 0..cfg.local_num_hidden_layers {
            acoustic_layers.push(AcousticLayer::load(store, i, &cfg, &device, dtype)?);
        }
        let acoustic_norm = RmsNorm::load(
            store,
            "acoustic_decoder.norm.weight",
            cfg.rms_norm_eps,
            &device,
            dtype,
        )?;

        let half_dim = cfg.head_dim / 2;
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|d| 1.0 / cfg.rope_theta.powf((2 * d) as f64 / (cfg.head_dim as f64)))
            .collect();

        let host_fast = ff::enabled()
            && device.is_cpu()
            && dtype == DType::F32
            && semantic_layers.iter().all(|l| l.host_ok())
            && acoustic_layers.iter().all(|l| l.host_ok());
        let slot_pos_emb_f32 = if host_fast {
            slot_pos_emb
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| format!("Lỗi đọc slot_pos_emb: {e}"))?
        } else {
            Vec::new()
        };

        let is_quantized = semantic_layers
            .first()
            .map(|l| l.q_proj.is_quantized())
            .unwrap_or(false);
        let dtype_str = match dtype {
            DType::BF16 => "BF16",
            DType::F16 => "FP16",
            _ => "FP32",
        };
        let backend_label = if let Some(tag) = gguf_weight_tag {
            format!("Candle / {dev_label} / {tag} (GGUF)")
        } else {
            format!("Candle / {dev_label} / {dtype_str}")
        };

        let (rope_cos_dev, rope_sin_dev, slot_pos_rows, ac_step0_mask) =
            Self::build_batched_precomputed(&cfg, &slot_pos_emb, &device, dtype)?;

        Ok(Self {
            device,
            dtype,
            cfg,
            backend_label,
            is_quantized,
            text_emb_f32,
            audio_emb_f32,
            text_vocab,
            audio_vocab,
            xvec_w,
            xvec_b,
            xvec_ln_w,
            xvec_ln_b,
            spk_dim,
            semantic_layers,
            semantic_norm,
            inv_freq,
            slot_pos_emb,
            acoustic_layers,
            acoustic_norm,
            host_fast,
            slot_pos_emb_f32,
            rope_cos_dev,
            rope_sin_dev,
            slot_pos_rows,
            ac_step0_mask,
        })
    }

    fn build_batched_precomputed(
        cfg: &CandleTurboConfig,
        slot_pos_emb: &Tensor,
        device: &Device,
        dtype: DType,
    ) -> Result<(Tensor, Tensor, Vec<Tensor>, Tensor), String> {
        let half_rot = cfg.rotary_dim / 2;
        let rot_denom = cfg.rotary_dim.max(2) as f64;
        let rot_inv_freq: Vec<f64> = (0..half_rot)
            .map(|d| 1.0 / cfg.rope_theta.powf((2 * d) as f64 / rot_denom))
            .collect();
        let mut cos_v = Vec::with_capacity(cfg.max_pos * half_rot);
        let mut sin_v = Vec::with_capacity(cfg.max_pos * half_rot);
        for p in 0..cfg.max_pos {
            let pf = p as f64;
            for &freq in &rot_inv_freq {
                let ang = pf * freq;
                cos_v.push(ang.cos() as f32);
                sin_v.push(ang.sin() as f32);
            }
        }
        let rope_cos_dev = Tensor::from_vec(cos_v, (cfg.max_pos, half_rot), device)
            .and_then(|t| if dtype != DType::F32 { t.to_dtype(dtype) } else { Ok(t) })
            .and_then(|t| t.contiguous())
            .map_err(|e| format!("Candle rope_cos_dev lỗi: {e}"))?;
        let rope_sin_dev = Tensor::from_vec(sin_v, (cfg.max_pos, half_rot), device)
            .and_then(|t| if dtype != DType::F32 { t.to_dtype(dtype) } else { Ok(t) })
            .and_then(|t| t.contiguous())
            .map_err(|e| format!("Candle rope_sin_dev lỗi: {e}"))?;

        let slot_pos_dev = slot_pos_emb
            .contiguous()
            .map_err(|e| format!("Candle slot_pos_dev contiguous lỗi: {e}"))?;
        let slot_count = slot_pos_dev
            .dim(0)
            .map_err(|e| format!("Candle slot_pos_dev dim(0) lỗi: {e}"))?;
        let mut slot_pos_rows = Vec::with_capacity(slot_count);
        for i in 0..slot_count {
            let row = slot_pos_dev
                .narrow(0, i, 1)
                .and_then(|t| t.unsqueeze(0))
                .and_then(|t| t.contiguous())
                .map_err(|e| format!("Candle slot_pos_rows[{i}] lỗi: {e}"))?;
            slot_pos_rows.push(row);
        }

        let ac_step0_mask = Tensor::from_vec(
            vec![0.0f32, f32::NEG_INFINITY, 0.0f32, 0.0f32],
            (1, 1, 2, 2),
            device,
        )
        .and_then(|t| if dtype != DType::F32 { t.to_dtype(dtype) } else { Ok(t) })
        .and_then(|t| t.contiguous())
        .map_err(|e| format!("Candle ac_step0_mask lỗi: {e}"))?;

        Ok((
            rope_cos_dev,
            rope_sin_dev,
            slot_pos_rows,
            ac_step0_mask,
        ))
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn is_host_fast(&self) -> bool {
        self.host_fast
    }

    pub fn cfg(&self) -> &CandleTurboConfig {
        &self.cfg
    }

    /// Pre-allocates Candle's per-device quantized CUDA workspaces (`fast_mmvq` / `fast_mmq`)
    /// up to `max_batch_tokens` so pointers captured inside CUDA Graphs never reallocate.
    pub fn prewarm_quantized_cuda(&self, max_batch_tokens: usize) -> Result<(), String> {
        if !self.device.is_cuda() {
            return Ok(());
        }
        fn consider<'a>(
            max_lin: &mut Option<(&'a CandleLinear, usize)>,
            lin: &'a CandleLinear,
            fallback_dim: usize,
        ) {
            if lin.is_quantized() {
                let in_dim = lin.in_features().unwrap_or(fallback_dim);
                if max_lin.is_none_or(|(_, cur)| in_dim > cur) {
                    *max_lin = Some((lin, in_dim));
                }
            }
        }
        let mut max_lin: Option<(&CandleLinear, usize)> = None;
        let fb = self.cfg.intermediate_size;
        for l in &self.semantic_layers {
            consider(&mut max_lin, &l.q_proj, fb);
            consider(&mut max_lin, &l.k_proj, fb);
            consider(&mut max_lin, &l.v_proj, fb);
            consider(&mut max_lin, &l.o_proj, fb);
            consider(&mut max_lin, &l.gate_proj, fb);
            consider(&mut max_lin, &l.up_proj, fb);
            consider(&mut max_lin, &l.down_proj, fb);
        }
        for l in &self.acoustic_layers {
            consider(&mut max_lin, &l.qkv, fb);
            consider(&mut max_lin, &l.o_proj, fb);
            consider(&mut max_lin, &l.ff_gate, fb);
            consider(&mut max_lin, &l.ff_up, fb);
            consider(&mut max_lin, &l.ff_down, fb);
        }
        if let Some((lin, in_dim)) = max_lin {
            lin.warm_cuda_workspace(max_batch_tokens, in_dim, self.dtype, &self.device)
                .map_err(|e| format!("Prewarm quantized CUDA workspace lỗi: {e}"))?;
            self.device
                .synchronize()
                .map_err(|e| format!("CUDA synchronize sau prewarm lỗi: {e}"))?;
        }
        Ok(())
    }

    /// Applies per-batch, per-token half-split RoPE (full or partial `rotary_dim <= head_dim`)
    /// to `x: [B, H, S, head_dim]` using precomputed device tables and `pos_u32: [B, S]`.
    pub fn apply_batched_rope(&self, x: &Tensor, pos_u32: &Tensor) -> candle_core::Result<Tensor> {
        let (b, s) = pos_u32.dims2()?;
        let half_dim = self.cfg.rotary_dim / 2;
        if half_dim == 0 {
            return Ok(x.clone());
        }
        let pos_flat = pos_u32.flatten_all()?;
        let cos = self
            .rope_cos_dev
            .index_select(&pos_flat, 0)?
            .reshape((b, s, half_dim))?
            .contiguous()?;
        let sin = self
            .rope_sin_dev
            .index_select(&pos_flat, 0)?
            .reshape((b, s, half_dim))?
            .contiguous()?;
        if self.cfg.rotary_dim == self.cfg.head_dim {
            candle_nn::rotary_emb::rope(x, &cos, &sin)
        } else {
            let cos4 = cos.unsqueeze(1)?;
            let sin4 = sin.unsqueeze(1)?;
            let x1 = x.narrow(3, 0, half_dim)?;
            let x2 = x.narrow(3, half_dim, half_dim)?;
            let x_pass = x.narrow(3, self.cfg.rotary_dim, self.cfg.head_dim - self.cfg.rotary_dim)?;
            let o1 = (x1.broadcast_mul(&cos4)? - x2.broadcast_mul(&sin4)?)?;
            let o2 = (x2.broadcast_mul(&cos4)? + x1.broadcast_mul(&sin4)?)?;
            Tensor::cat(&[&o1, &o2, &x_pass], 3)
        }
    }

    /// Runs left-padded batched semantic prefill on `embeds: [B, T_max, H]`, returning
    /// `(h_last [B, 1, H], per_layer_kv)` where each KV tensor is `[B, H_kv, T_max, D]`.
    pub fn semantic_prefill_batched(
        &self,
        embeds: &Tensor,
        pos_u32: &Tensor,
        attn_bias_5d: &Tensor,
    ) -> Result<(Tensor, Vec<(Tensor, Tensor)>), String> {
        let (_, t_max, _) = embeds
            .dims3()
            .map_err(|e| format!("semantic_prefill_batched embeds shape lỗi: {e}"))?;
        let mut x = embeds.clone();
        let mut kv_per_layer = Vec::with_capacity(self.semantic_layers.len());
        for (i, layer) in self.semantic_layers.iter().enumerate() {
            let (next_x, kv) = layer
                .forward_prefill_batched(self, &x, pos_u32, attn_bias_5d)
                .map_err(|e| format!("Candle batched semantic prefill layer {i} lỗi: {e}"))?;
            x = next_x;
            kv_per_layer.push(kv);
        }
        let h_last_in = x
            .narrow(1, t_max - 1, 1)
            .and_then(|t| t.contiguous())
            .map_err(|e| format!("Candle batched semantic prefill narrow lỗi: {e}"))?;
        let h_last = candle_nn::ops::rms_norm(
            &h_last_in,
            &self.semantic_norm.weight,
            self.semantic_norm.eps as f32,
        )
        .and_then(|t| t.contiguous())
        .map_err(|e| format!("Candle batched semantic final norm lỗi: {e}"))?;
        Ok((h_last, kv_per_layer))
    }

    /// Runs one batched semantic decode step (`S == 1`), scattering new K/V into persistent
    /// caches `[B, H_kv, K_max, D]` with zero cache reallocation (CUDA Graph safe).
    #[allow(clippy::too_many_arguments)]
    pub fn semantic_step_scatter(
        &self,
        x_step: &Tensor,
        rope_pos_u32: &Tensor,
        kv_scatter_idx: &Tensor,
        attn_bias_4d: &Tensor,
        k_cache: &[Tensor],
        v_cache: &[Tensor],
    ) -> candle_core::Result<Tensor> {
        let mut x = x_step.clone();
        for (i, layer) in self.semantic_layers.iter().enumerate() {
            x = layer.forward_step_scatter(
                self,
                &x,
                rope_pos_u32,
                kv_scatter_idx,
                attn_bias_4d,
                &k_cache[i],
                &v_cache[i],
            )?;
        }
        candle_nn::ops::rms_norm(
            &x.contiguous()?,
            &self.semantic_norm.weight,
            self.semantic_norm.eps as f32,
        )?
        .contiguous()
    }

    /// Runs batched acoustic step 0 (`[h_cond, sgs_emb]` at slots `[0, 1]`), returning
    /// `(slot0 [B, H], hidden1 [B, H])` and populating acoustic KV slots `0..2`.
    pub fn acoustic_step0_batched(
        &self,
        h_cond: &Tensor,
        sgs_emb: &Tensor,
        ac_k: &[Tensor],
        ac_v: &[Tensor],
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let (b, _, h) = h_cond.dims3()?;
        let tok0 = h_cond.broadcast_add(&self.slot_pos_rows[0])?;
        let tok1 = sgs_emb
            .broadcast_as((b, 1, h))?
            .broadcast_add(&self.slot_pos_rows[1])?;
        let mut x = Tensor::cat(&[&tok0, &tok1], 1)?;
        for (i, layer) in self.acoustic_layers.iter().enumerate() {
            x = layer.forward_step0_batched(&x, &self.ac_step0_mask, &ac_k[i], &ac_v[i])?;
        }
        let hid = candle_nn::ops::rms_norm(
            &x.contiguous()?,
            &self.acoustic_norm.weight,
            self.acoustic_norm.eps as f32,
        )?;
        let slot0 = hid.narrow(1, 0, 1)?.squeeze(1)?.contiguous()?;
        let hidden1 = hid.narrow(1, 1, 1)?.squeeze(1)?.contiguous()?;
        Ok((slot0, hidden1))
    }

    /// Runs batched acoustic step for codebook `ch` (`1..n_vq`, slot position `ch + 1`),
    /// returning `[B, H]` contiguous and updating acoustic KV slot `ch + 1`.
    pub fn acoustic_step_ch_batched(
        &self,
        prev_audio_emb: &Tensor,
        ch: usize,
        ac_k: &[Tensor],
        ac_v: &[Tensor],
    ) -> candle_core::Result<Tensor> {
        let pos_idx = ch + 1;
        let mut x = prev_audio_emb.broadcast_add(&self.slot_pos_rows[pos_idx])?;
        for (i, layer) in self.acoustic_layers.iter().enumerate() {
            x = layer.forward_step_ch_batched(&x, pos_idx, &ac_k[i], &ac_v[i])?;
        }
        candle_nn::ops::rms_norm(
            &x.contiguous()?,
            &self.acoustic_norm.weight,
            self.acoustic_norm.eps as f32,
        )?
        .squeeze(1)?
        .contiguous()
    }

    /// Number of rows in `acoustic_decoder.slot_pos_emb.weight`.
    pub fn slot_pos_count(&self) -> usize {
        self.slot_pos_rows.len()
    }

    /// Builds a tiny deterministic dense FP32 `CandleV3Turbo` on `Device::Cpu` for unit tests.
    #[cfg(test)]
    pub(crate) fn new_synthetic_for_test(cfg: CandleTurboConfig, seed: u64) -> Result<Self, String> {
        use rand::{Rng, SeedableRng, rngs::StdRng};

        let dev = Device::Cpu;
        let dtype = DType::F32;
        let mut rng = StdRng::seed_from_u64(seed);
        fn rand_vec(rng: &mut StdRng, n: usize, scale: f32) -> Vec<f32> {
            (0..n)
                .map(|_| (rng.r#gen::<f32>() * 2.0 - 1.0) * scale)
                .collect()
        }
        fn rand_lin(
            rng: &mut StdRng,
            out_d: usize,
            in_d: usize,
            dev: &Device,
        ) -> Result<CandleLinear, String> {
            let scale = 0.25 / (in_d.max(1) as f32).sqrt();
            let w = Tensor::from_vec(rand_vec(rng, out_d * in_d, scale), (out_d, in_d), dev)
                .map_err(|e| e.to_string())?;
            CandleLinear::from_dense(w, None)
        }
        fn rand_norm(
            rng: &mut StdRng,
            dim: usize,
            eps: f64,
            dev: &Device,
        ) -> Result<RmsNorm, String> {
            let vals: Vec<f32> = (0..dim).map(|_| 0.8 + rng.r#gen::<f32>() * 0.4).collect();
            let w = Tensor::from_vec(vals, dim, dev).map_err(|e| e.to_string())?;
            Ok(RmsNorm { weight: w, eps })
        }

        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let text_vocab = cfg.text_vocab_size;
        let audio_vocab = cfg.audio_vocab_size;
        let text_emb_f32 = rand_vec(&mut rng, text_vocab * h, 0.35);
        let audio_emb_f32 = rand_vec(&mut rng, cfg.n_vq * audio_vocab * h, 0.25);

        let spk_dim = 8usize;
        let xvec_w = Some(rand_vec(&mut rng, h * spk_dim, 0.25));
        let xvec_b = Some(rand_vec(&mut rng, h, 0.05));
        let xvec_ln_w = Some((0..h).map(|_| 0.9 + rng.r#gen::<f32>() * 0.2).collect());
        let xvec_ln_b = Some(rand_vec(&mut rng, h, 0.05));

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let mut semantic_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            semantic_layers.push(Qwen3Layer {
                input_layernorm: rand_norm(&mut rng, h, eps, &dev)?,
                q_proj: rand_lin(&mut rng, q_dim, h, &dev)?,
                k_proj: rand_lin(&mut rng, kv_dim, h, &dev)?,
                v_proj: rand_lin(&mut rng, kv_dim, h, &dev)?,
                o_proj: rand_lin(&mut rng, h, q_dim, &dev)?,
                q_norm: rand_norm(&mut rng, cfg.head_dim, eps, &dev)?,
                k_norm: rand_norm(&mut rng, cfg.head_dim, eps, &dev)?,
                post_attention_layernorm: rand_norm(&mut rng, h, eps, &dev)?,
                gate_proj: rand_lin(&mut rng, inter, h, &dev)?,
                up_proj: rand_lin(&mut rng, inter, h, &dev)?,
                down_proj: rand_lin(&mut rng, h, inter, &dev)?,
                num_heads: cfg.num_attention_heads,
                num_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
            });
        }
        let semantic_norm = rand_norm(&mut rng, h, eps, &dev)?;

        let slot_count = cfg.n_vq + 1;
        let slot_pos_emb_f32 = rand_vec(&mut rng, slot_count * h, 0.15);
        let slot_pos_emb = Tensor::from_vec(slot_pos_emb_f32.clone(), (slot_count, h), &dev)
            .map_err(|e| e.to_string())?;
        let ac_dim = cfg.local_num_attention_heads * cfg.local_head_dim;
        let mut acoustic_layers = Vec::with_capacity(cfg.local_num_hidden_layers);
        for _ in 0..cfg.local_num_hidden_layers {
            acoustic_layers.push(AcousticLayer {
                norm1: rand_norm(&mut rng, h, eps, &dev)?,
                qkv: rand_lin(&mut rng, 3 * ac_dim, h, &dev)?,
                q_norm: rand_norm(&mut rng, cfg.local_head_dim, eps, &dev)?,
                k_norm: rand_norm(&mut rng, cfg.local_head_dim, eps, &dev)?,
                o_proj: rand_lin(&mut rng, h, ac_dim, &dev)?,
                norm2: rand_norm(&mut rng, h, eps, &dev)?,
                ff_gate: rand_lin(&mut rng, inter, h, &dev)?,
                ff_up: rand_lin(&mut rng, inter, h, &dev)?,
                ff_down: rand_lin(&mut rng, h, inter, &dev)?,
                num_heads: cfg.local_num_attention_heads,
                head_dim: cfg.local_head_dim,
            });
        }
        let acoustic_norm = rand_norm(&mut rng, h, eps, &dev)?;

        let half_dim = cfg.head_dim / 2;
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|d| 1.0 / cfg.rope_theta.powf((2 * d) as f64 / (cfg.head_dim as f64)))
            .collect();
        let (rope_cos_dev, rope_sin_dev, slot_pos_rows, ac_step0_mask) =
            Self::build_batched_precomputed(&cfg, &slot_pos_emb, &dev, dtype)?;

        Ok(Self {
            device: dev,
            dtype,
            cfg,
            backend_label: "Synthetic CPU FP32".to_string(),
            is_quantized: false,
            text_emb_f32,
            audio_emb_f32,
            text_vocab,
            audio_vocab,
            xvec_w,
            xvec_b,
            xvec_ln_w,
            xvec_ln_b,
            spk_dim,
            semantic_layers,
            semantic_norm,
            inv_freq,
            slot_pos_emb,
            acoustic_layers,
            acoustic_norm,
            host_fast: false,
            slot_pos_emb_f32,
            rope_cos_dev,
            rope_sin_dev,
            slot_pos_rows,
            ac_step0_mask,
        })
    }

    /// Whether decode steps run on the host kernels (CPU / FP32 activations / dense FP32 or
    /// GGUF Q8_0 weights).
    pub fn host_kernels_active(&self) -> bool {
        self.host_fast
    }

    /// Switches the host FP32 decode kernels on or off for this model (A/B comparisons and
    /// parity tests). Returns the resulting state: `true` is only possible on CPU / FP32
    /// with dense FP32 or Q8_0 weights. Do not toggle while a KV cache is in use.
    pub fn set_host_kernels(&mut self, on: bool) -> bool {
        let eligible = self.device.is_cpu()
            && self.dtype == DType::F32
            && self.semantic_layers.iter().all(|l| l.host_ok())
            && self.acoustic_layers.iter().all(|l| l.host_ok());
        self.host_fast = on && eligible;
        if self.host_fast && self.slot_pos_emb_f32.is_empty() {
            self.slot_pos_emb_f32 = self
                .slot_pos_emb
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .unwrap_or_default();
            self.host_fast = !self.slot_pos_emb_f32.is_empty();
        }
        self.host_fast
    }

    pub fn new_semantic_cache(&self) -> SemanticKvCache {
        SemanticKvCache::new(self.cfg.num_hidden_layers)
    }

    pub fn new_acoustic_cache(&self) -> AcousticKvCache {
        AcousticKvCache::new(self.cfg.local_num_hidden_layers)
    }

    fn build_rope_cos_sin(&self, pos_start: usize, seq: usize) -> candle_core::Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let mut cos_v = Vec::with_capacity(seq * half);
        let mut sin_v = Vec::with_capacity(seq * half);
        for si in 0..seq {
            let p = (pos_start + si) as f64;
            for &freq in &self.inv_freq {
                let ang = p * freq;
                cos_v.push(ang.cos() as f32);
                sin_v.push(ang.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos_v, (1, 1, seq, half), &self.device)?.to_dtype(self.dtype)?;
        let sin = Tensor::from_vec(sin_v, (1, 1, seq, half), &self.device)?.to_dtype(self.dtype)?;
        Ok((cos, sin))
    }

    fn build_causal_mask(&self, q_len: usize, past_len: usize) -> candle_core::Result<Option<Tensor>> {
        if q_len <= 1 {
            return Ok(None);
        }
        let k_len = past_len + q_len;
        let mut mask = vec![0.0f32; q_len * k_len];
        for qi in 0..q_len {
            let pos_q = past_len + qi;
            for ki in 0..k_len {
                if ki > pos_q {
                    mask[qi * k_len + ki] = f32::NEG_INFINITY;
                }
            }
        }
        Ok(Some(Tensor::from_vec(
            mask,
            (1, 1, q_len, k_len),
            &self.device,
        )?))
    }

    /// Runs `semantic_backbone` for prefill (`seq > 1`) or decode (`seq == 1`) on host F32
    /// embeddings `[seq * hidden]` and returns the last hidden vector `[hidden]` in F32.
    pub fn semantic_forward_last(
        &self,
        embeds_f32: &[f32],
        seq_len: usize,
        cache: &mut SemanticKvCache,
    ) -> Result<Vec<f32>, String> {
        let _p = crate::prof::scope(if seq_len > 1 {
            crate::prof::Stage::SemPrefill
        } else {
            crate::prof::Stage::SemStep
        });
        let h = self.cfg.hidden_size;
        if self.host_fast && (seq_len == 1 || !cache.host.is_empty()) {
            return self.semantic_host_steps(embeds_f32, seq_len, cache);
        }
        let past_len = cache.seq_len();
        let mut x = Tensor::from_slice(embeds_f32, (1, seq_len, h), &self.device)
            .and_then(|t| {
                if self.dtype != DType::F32 {
                    t.to_dtype(self.dtype)
                } else {
                    Ok(t)
                }
            })
            .map_err(|e| format!("Candle semantic input tensor lỗi: {e}"))?;

        let (cos, sin) = self
            .build_rope_cos_sin(past_len, seq_len)
            .map_err(|e| format!("Candle RoPE lỗi: {e}"))?;
        let mask = self
            .build_causal_mask(seq_len, past_len)
            .map_err(|e| format!("Candle causal mask lỗi: {e}"))?;

        for (i, layer) in self.semantic_layers.iter().enumerate() {
            x = layer
                .forward(&x, &cos, &sin, mask.as_ref(), &mut cache.layers[i])
                .map_err(|e| format!("Candle semantic layer {i} lỗi: {e}"))?;
        }
        let x = self
            .semantic_norm
            .forward(&x)
            .map_err(|e| format!("Candle semantic final norm lỗi: {e}"))?;

        let last = x
            .narrow(1, seq_len - 1, 1)
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| format!("Candle đọc hidden semantic lỗi: {e}"))?;
        Ok(last)
    }

    /// Host FP32 decode: feeds `seq_len` tokens one at a time through the KV cache (identical
    /// to a causal batched forward) and returns the last hidden vector.
    fn semantic_host_steps(
        &self,
        embeds_f32: &[f32],
        seq_len: usize,
        cache: &mut SemanticKvCache,
    ) -> Result<Vec<f32>, String> {
        let h = self.cfg.hidden_size;
        if embeds_f32.len() < seq_len * h || seq_len == 0 {
            return Err("Candle semantic input có kích thước không hợp lệ.".to_string());
        }
        if cache.host.is_empty() {
            // Import the Candle prefill cache once (or start empty when there was no prefill).
            let mut host = Vec::with_capacity(self.semantic_layers.len());
            for slot in cache.layers.iter_mut() {
                host.push(match slot.take() {
                    Some((k, v)) => HostKv::from_tensors(&k, &v)
                        .map_err(|e| format!("Candle KV cache -> host lỗi: {e}"))?,
                    None => HostKv::new(self.cfg.num_key_value_heads),
                });
            }
            cache.host = host;
        }
        let eps = self.semantic_norm.eps as f32;
        let norm_w = F32View::new(&self.semantic_norm.weight)?;
        let mut x = vec![0.0f32; h];
        for tok in embeds_f32[..seq_len * h].chunks_exact(h) {
            x.copy_from_slice(tok);
            let pos = cache.host[0].len;
            for (layer, kv) in self.semantic_layers.iter().zip(cache.host.iter_mut()) {
                layer.host_step(&mut x, pos, &self.inv_freq, kv, &mut cache.scratch)?;
            }
        }
        let mut out = vec![0.0f32; h];
        ff::rms_norm(&x, norm_w.get(), eps, &mut out);
        Ok(out)
    }

    fn acoustic_host_steps(
        &self,
        embeds_f32: &[f32],
        position_ids: &[u32],
        cache: &mut AcousticKvCache,
    ) -> Result<Vec<f32>, String> {
        let h = self.cfg.hidden_size;
        let seq_len = position_ids.len();
        if embeds_f32.len() < seq_len * h {
            return Err("Candle acoustic input có kích thước không hợp lệ.".to_string());
        }
        if cache.host.is_empty() {
            cache.host = vec![HostKv::new(self.cfg.local_num_attention_heads); self.acoustic_layers.len()];
        }
        let eps = self.acoustic_norm.eps as f32;
        let norm_w = F32View::new(&self.acoustic_norm.weight)?;
        let mut out = vec![0.0f32; seq_len * h];
        let mut x = vec![0.0f32; h];
        for ((tok, &pos), dst) in embeds_f32
            .chunks_exact(h)
            .zip(position_ids)
            .zip(out.chunks_exact_mut(h))
        {
            let pos_emb = self
                .slot_pos_emb_f32
                .get(pos as usize * h..(pos as usize + 1) * h)
                .ok_or_else(|| format!("Candle slot_pos_emb: position {pos} ngoài phạm vi"))?;
            for ((xv, t), p) in x.iter_mut().zip(tok).zip(pos_emb) {
                *xv = t + p;
            }
            for (layer, kv) in self.acoustic_layers.iter().zip(cache.host.iter_mut()) {
                layer.host_step(&mut x, kv, &mut cache.scratch)?;
            }
            ff::rms_norm(&x, norm_w.get(), eps, dst);
        }
        Ok(out)
    }

    /// Runs `acoustic_decoder` step on `[seq * hidden]` F32 embeddings at `position_ids`
    /// (`&[0, 1]` for prefill step 0, `&[ch + 1]` for subsequent codebook steps),
    /// returning `[seq * hidden]` F32 output vectors.
    pub fn acoustic_forward(
        &self,
        embeds_f32: &[f32],
        position_ids: &[u32],
        cache: &mut AcousticKvCache,
    ) -> Result<Vec<f32>, String> {
        let _p = crate::prof::scope(crate::prof::Stage::Acoustic);
        let seq_len = position_ids.len();
        let h = self.cfg.hidden_size;
        if self.host_fast {
            return self.acoustic_host_steps(embeds_f32, position_ids, cache);
        }
        let x_in = Tensor::from_slice(embeds_f32, (1, seq_len, h), &self.device)
            .and_then(|t| {
                if self.dtype != DType::F32 {
                    t.to_dtype(self.dtype)
                } else {
                    Ok(t)
                }
            })
            .map_err(|e| format!("Candle acoustic input tensor lỗi: {e}"))?;

        let pos_t = Tensor::from_slice(position_ids, seq_len, &self.device)
            .map_err(|e| format!("Candle acoustic pos tensor lỗi: {e}"))?;
        let pos_emb = self
            .slot_pos_emb
            .index_select(&pos_t, 0)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("Candle slot_pos_emb lỗi: {e}"))?;

        let mut x = (x_in + pos_emb).map_err(|e| format!("Candle slot_pos_emb add lỗi: {e}"))?;

        let past_len = cache
            .layers
            .first()
            .and_then(|o| o.as_ref())
            .and_then(|(k, _)| k.dim(2).ok())
            .unwrap_or(0);
        let mask = self
            .build_causal_mask(seq_len, past_len)
            .map_err(|e| format!("Candle acoustic causal mask lỗi: {e}"))?;

        for (i, layer) in self.acoustic_layers.iter().enumerate() {
            x = layer
                .forward(&x, mask.as_ref(), &mut cache.layers[i])
                .map_err(|e| format!("Candle acoustic layer {i} lỗi: {e}"))?;
        }
        let x = self
            .acoustic_norm
            .forward(&x)
            .map_err(|e| format!("Candle acoustic norm lỗi: {e}"))?;

        x.to_dtype(DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| format!("Candle đọc hidden acoustic lỗi: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_split_rope_matches_qwen3_formula() {
        let dev = Device::Cpu;
        // x = [x1_0, x1_1, x2_0, x2_1] = [1, 2, 3, 4]
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 1, 4), &dev).unwrap();
        let cos = Tensor::from_vec(vec![0.6f32, 0.8], (1, 1, 1, 2), &dev).unwrap();
        let sin = Tensor::from_vec(vec![0.8f32, 0.6], (1, 1, 1, 2), &dev).unwrap();
        let out = apply_half_split_rope(&x, &cos, &sin)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // [1*0.6 - 3*0.8, 2*0.8 - 4*0.6, 3*0.6 + 1*0.8, 4*0.8 + 2*0.6]
        assert!((out[0] - (-1.8)).abs() < 1e-5);
        assert!((out[1] - (-0.8)).abs() < 1e-5);
        assert!((out[2] - 2.6).abs() < 1e-5);
        assert!((out[3] - 4.4).abs() < 1e-5);
    }

    #[test]
    fn rms_norm_matches_exact_formula() {
        let dev = Device::Cpu;
        let rn = RmsNorm {
            weight: Tensor::from_vec(vec![1.0f32, 2.0], 2, &dev).unwrap(),
            eps: 1e-6,
        };
        let x = Tensor::from_vec(vec![3.0f32, 4.0], (1, 2), &dev).unwrap();
        // rms = sqrt((9 + 16)/2) = sqrt(12.5)
        let rms = (12.5f32 + 1e-6).sqrt();
        let y = rn
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!((y[0] - 3.0 / rms).abs() < 1e-5);
        assert!((y[1] - (4.0 / rms) * 2.0).abs() < 1e-5);
    }
}
