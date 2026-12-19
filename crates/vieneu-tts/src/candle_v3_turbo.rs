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

use candle_core::{D, DType, Device, Tensor};
use candle_nn::ops::{silu, softmax_last_dim};
use safetensors::SafeTensors;
use serde_json::Value;
use std::path::Path;

use crate::audiocpp_gguf::{AudiocppGguf, CandleLinear, WeightStore};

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

pub fn select_candle_device(want_gpu: bool) -> (Device, DType, &'static str) {
    if want_gpu {
        #[cfg(feature = "cuda")]
        {
            if let Ok(dev) = Device::new_cuda(0) {
                let bf16_ok = Tensor::zeros((2, 2), DType::BF16, &dev)
                    .and_then(|t| t.matmul(&t))
                    .is_ok();
                let dtype = if bf16_ok { DType::BF16 } else { DType::F16 };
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
        let local_num_attention_heads = get_u("local_num_attention_heads", 8);
        let local_head_dim = hidden_size / local_num_attention_heads.max(1);

        Ok(Self {
            hidden_size,
            num_hidden_layers: get_u("num_hidden_layers", 12),
            num_attention_heads,
            num_key_value_heads,
            head_dim,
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
}

impl SemanticKvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
        }
    }

    pub fn seq_len(&self) -> usize {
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
}

pub struct AcousticKvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
}

impl AcousticKvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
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
        })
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
        let h = self.cfg.hidden_size;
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

    /// Runs `acoustic_decoder` step on `[seq * hidden]` F32 embeddings at `position_ids`
    /// (`&[0, 1]` for prefill step 0, `&[ch + 1]` for subsequent codebook steps),
    /// returning `[seq * hidden]` F32 output vectors.
    pub fn acoustic_forward(
        &self,
        embeds_f32: &[f32],
        position_ids: &[u32],
        cache: &mut AcousticKvCache,
    ) -> Result<Vec<f32>, String> {
        let seq_len = position_ids.len();
        let h = self.cfg.hidden_size;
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
