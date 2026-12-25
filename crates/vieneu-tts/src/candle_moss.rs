//! Pure-Rust `Candle` implementation of `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano`
//! (48 kHz causal streaming RVQ audio codec).
//!
//! Supports:
//! - Loading from `model-00001-of-00001.safetensors` / `model.safetensors` + `config.json`, OR
//!   from a packed `audiocpp` `.gguf` (`speech_tokenizer_weights/*` + embedded
//!   `speech_tokenizer/config.json`).
//! - Lossless FP32 audio waveform reconstruction (`decode_full` & low-latency stateful
//!   streaming `MossDecodeSession::decode_step`).
//! - Pure-Rust reference audio RVQ encoding (`encode_wav_48k`) for zero-shot voice cloning.

use candle_core::{DType, Device, Tensor};
use candle_nn::ops::{layer_norm, softmax_last_dim};
use safetensors::SafeTensors;
use serde::Deserialize;
use std::path::Path;

use crate::audiocpp_gguf::{AudiocppGguf, CandleLinear, WeightStore};

const MOSS_STREAM_CHUNK_FRAMES: usize = 32;
pub const MOSS_BATCH_CHUNK_FRAMES: usize = 16;
const MOSS_ROPE_CACHE_LEN: usize = 1024;
const MOSS_ARANGE_U32_PREALLOC_CAP: usize = 65_536;

// ============================================================================
// 1. Config Schema (`OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano/config.json`)
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct MossCodecConfig {
    #[serde(default = "default_sr")]
    pub sampling_rate: usize,
    #[serde(default = "default_downsample")]
    pub downsample_rate: usize,
    #[serde(default = "default_channels")]
    pub number_channels: usize,
    #[serde(default = "default_true")]
    pub enable_channel_interleave: bool,
    #[serde(default = "default_ctx_dur")]
    pub causal_transformer_context_duration: f64,
    pub encoder_kwargs: Vec<MossModuleConfig>,
    pub decoder_kwargs: Vec<MossModuleConfig>,
    pub quantizer_kwargs: MossQuantizerConfig,
}

fn default_sr() -> usize {
    48_000
}
fn default_downsample() -> usize {
    3_840
}
fn default_channels() -> usize {
    2
}
fn default_true() -> bool {
    true
}
fn default_ctx_dur() -> f64 {
    10.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct MossModuleConfig {
    pub module_type: String,
    #[serde(default)]
    pub patch_size: Option<usize>,
    #[serde(default)]
    pub d_model: Option<usize>,
    #[serde(default)]
    pub num_heads: Option<usize>,
    #[serde(default)]
    pub num_layers: Option<usize>,
    #[serde(default)]
    pub context_duration: Option<f64>,
    #[serde(default = "default_max_period")]
    pub max_period: f64,
    #[serde(default = "default_true")]
    pub causal: bool,
    #[serde(default)]
    pub input_dimension: Option<usize>,
    #[serde(default)]
    pub output_dimension: Option<usize>,
}

fn default_max_period() -> f64 {
    10_000.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct MossQuantizerConfig {
    pub input_dim: usize,
    #[serde(default)]
    pub rvq_dim: Option<usize>,
    #[serde(default)]
    pub output_dim: Option<usize>,
    pub num_quantizers: usize,
    pub codebook_size: usize,
    pub codebook_dim: usize,
}

// ============================================================================
// 2. Weight-Normalized 1x1 Conv1d & Residual LFQ Quantizer
// ============================================================================

struct WnConv1d1x1 {
    linear: CandleLinear,
}

impl WnConv1d1x1 {
    fn load(store: &WeightStore<'_>, prefix: &str, device: &Device) -> Result<Self, String> {
        let orig0_key = format!("{prefix}.parametrizations.weight.original0");
        let orig1_key = format!("{prefix}.parametrizations.weight.original1");
        let raw_w_key = format!("{prefix}.weight");
        let bias_key = format!("{prefix}.bias");

        let w_2d = if store.contains(&orig0_key) && store.contains(&orig1_key) {
            let g_t = store.load_tensor(&orig0_key, &Device::Cpu, DType::F32)?;
            let v_t = store.load_tensor(&orig1_key, &Device::Cpu, DType::F32)?;
            let v_dims = v_t.dims();
            if v_dims.len() != 3 || v_dims[2] != 1 {
                return Err(format!(
                    "WNConv1d `{prefix}` yêu cầu kernel_size=1, nhận shape {v_dims:?}"
                ));
            }
            let out_ch = v_dims[0];
            let in_ch = v_dims[1];
            let g = g_t
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| format!("Lỗi đọc original0 `{prefix}`: {e}"))?;
            let v = v_t
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| format!("Lỗi đọc original1 `{prefix}`: {e}"))?;
            if g.len() != out_ch || v.len() != out_ch * in_ch {
                return Err(format!(
                    "Kích thước weight_norm `{prefix}` không khớp: g={}, v={}",
                    g.len(),
                    v.len()
                ));
            }
            let mut w = Vec::with_capacity(out_ch * in_ch);
            for o in 0..out_ch {
                let row = &v[o * in_ch..(o + 1) * in_ch];
                let norm_sq: f64 = row.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let inv_norm = (g[o] as f64) / norm_sq.sqrt().max(1e-12);
                for &x in row {
                    w.push(((x as f64) * inv_norm) as f32);
                }
            }
            Tensor::from_vec(w, (out_ch, in_ch), device)
                .map_err(|e| format!("Lỗi tạo tensor WNConv1d `{prefix}`: {e}"))?
        } else {
            let w_t = store.load_tensor(&raw_w_key, device, DType::F32)?;
            if w_t.rank() == 3 {
                w_t.squeeze(2)
                    .map_err(|e| format!("Lỗi squeeze WNConv1d `{prefix}`: {e}"))?
            } else {
                w_t
            }
        };

        let bias = if store.contains(&bias_key) {
            Some(store.load_tensor(&bias_key, device, DType::F32)?)
        } else {
            None
        };

        Ok(Self {
            linear: CandleLinear::from_dense(w_2d, bias)?,
        })
    }

    /// Forward on `[B, C_in, T]` -> `[B, C_out, T]`.
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let xt = x.transpose(1, 2)?.contiguous()?;
        let yt = self.linear.forward(&xt)?;
        yt.transpose(1, 2)?.contiguous()
    }

    /// Pointwise forward on `[B, T, C_in]` -> `[B, T, C_out]` without transposing.
    fn forward_btc(&self, x_btc: &Tensor) -> candle_core::Result<Tensor> {
        self.linear.forward(x_btc)
    }
}

struct MossLfqStage {
    in_proj: Option<WnConv1d1x1>,
    out_proj: Option<WnConv1d1x1>,
    codebook: Tensor,        // [codebook_size, codebook_dim] F32
    codebook_norm_t: Tensor, // [codebook_dim, codebook_size] F32 (row-L2-normalized, transposed)
}

impl MossLfqStage {
    fn load(
        store: &WeightStore<'_>,
        prefix: &str,
        rvq_dim: usize,
        codebook_dim: usize,
        device: &Device,
    ) -> Result<Self, String> {
        let (in_proj, out_proj) = if rvq_dim != codebook_dim {
            (
                Some(WnConv1d1x1::load(
                    store,
                    &format!("{prefix}.in_proj"),
                    device,
                )?),
                Some(WnConv1d1x1::load(
                    store,
                    &format!("{prefix}.out_proj"),
                    device,
                )?),
            )
        } else {
            (None, None)
        };
        let codebook = store.load_tensor(&format!("{prefix}.codebook.weight"), device, DType::F32)?;
        let norm = codebook
            .sqr()
            .and_then(|t| t.sum_keepdim(1))
            .and_then(|t| t.sqrt())
            .and_then(|t| t.clamp(1e-12f32, f32::MAX))
            .map_err(|e| format!("Lỗi chuẩn hoá codebook `{prefix}`: {e}"))?;
        let codebook_norm_t = codebook
            .broadcast_div(&norm)
            .and_then(|t| t.t())
            .and_then(|t| t.contiguous())
            .map_err(|e| format!("Lỗi chuyển vị codebook_norm `{prefix}`: {e}"))?;

        Ok(Self {
            in_proj,
            out_proj,
            codebook,
            codebook_norm_t,
        })
    }

    fn decode_code(&self, indices: &Tensor) -> candle_core::Result<Tensor> {
        // indices: [T] u32 -> [T, codebook_dim] -> [1, codebook_dim, T] -> out_proj -> [1, rvq_dim, T]
        let emb = self.codebook.index_select(indices, 0)?;
        let z_q = emb.t()?.contiguous()?.unsqueeze(0)?;
        if let Some(proj) = &self.out_proj {
            proj.forward(&z_q)
        } else {
            Ok(z_q)
        }
    }

    fn decode_code_btc(
        &self,
        indices_flat: &Tensor,
        b: usize,
        t: usize,
    ) -> candle_core::Result<Tensor> {
        // indices_flat: [B * T] u32 -> [B, T, codebook_dim] -> out_proj -> [B, T, rvq_dim]
        let cb_dim = self.codebook.dim(1)?;
        let emb = self
            .codebook
            .index_select(indices_flat, 0)?
            .reshape((b, t, cb_dim))?;
        if let Some(proj) = &self.out_proj {
            proj.forward_btc(&emb)
        } else {
            Ok(emb)
        }
    }

    fn quantize_residual(&self, residual: &Tensor) -> candle_core::Result<(Tensor, Vec<i64>)> {
        // residual: [1, rvq_dim, T]
        let z_e = if let Some(proj) = &self.in_proj {
            proj.forward(residual)?
        } else {
            residual.clone()
        };
        // encodings: [T, codebook_dim]
        let enc = z_e.squeeze(0)?.t()?.contiguous()?;
        let norm = enc.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12f32, f32::MAX)?;
        let enc_norm = enc.broadcast_div(&norm)?;
        // Maximize cosine similarity == minimize L2 distance on unit vectors
        let sim = enc_norm.matmul(&self.codebook_norm_t)?; // [T, codebook_size]
        let indices_u32 = sim.argmax(1)?; // [T] u32
        let z_q = self.decode_code(&indices_u32)?;
        let idx_vec: Vec<i64> = indices_u32
            .to_vec1::<u32>()?
            .into_iter()
            .map(|v| v as i64)
            .collect();
        Ok((z_q, idx_vec))
    }
}

struct MossResidualLfq {
    rvq_dim: usize,
    output_dim: usize,
    codebook_size: usize,
    num_quantizers: usize,
    input_proj: Option<WnConv1d1x1>,
    output_proj: Option<WnConv1d1x1>,
    quantizers: Vec<MossLfqStage>,
}

impl MossResidualLfq {
    fn load(
        store: &WeightStore<'_>,
        cfg: &MossQuantizerConfig,
        device: &Device,
    ) -> Result<Self, String> {
        let rvq_dim = cfg.rvq_dim.unwrap_or(cfg.input_dim);
        let output_dim = cfg.output_dim.unwrap_or(cfg.input_dim);
        let input_proj = if cfg.input_dim != rvq_dim {
            Some(WnConv1d1x1::load(store, "quantizer.input_proj", device)?)
        } else {
            None
        };
        let output_proj = if rvq_dim != output_dim {
            Some(WnConv1d1x1::load(store, "quantizer.output_proj", device)?)
        } else {
            None
        };
        let mut quantizers = Vec::with_capacity(cfg.num_quantizers);
        for i in 0..cfg.num_quantizers {
            quantizers.push(MossLfqStage::load(
                store,
                &format!("quantizer.quantizers.{i}"),
                rvq_dim,
                cfg.codebook_dim,
                device,
            )?);
        }
        Ok(Self {
            rvq_dim,
            output_dim,
            codebook_size: cfg.codebook_size,
            num_quantizers: cfg.num_quantizers,
            input_proj,
            output_proj,
            quantizers,
        })
    }

    fn decode_codes(&self, frames: &[Vec<i64>], device: &Device) -> Result<Tensor, String> {
        let t = frames.len();
        let nq = self.num_quantizers;
        let max_code = self.codebook_size.saturating_sub(1);
        let mut acc = Tensor::zeros((1, self.rvq_dim, t), DType::F32, device)
            .map_err(|e| format!("MOSS decode_codes zeros lỗi: {e}"))?;
        for q in 0..nq {
            let mut idx = Vec::with_capacity(t);
            for row in frames {
                let c = row.get(q).copied().unwrap_or(0).clamp(0, max_code as i64) as u32;
                idx.push(c);
            }
            let idx_t = Tensor::from_vec(idx, t, device)
                .map_err(|e| format!("MOSS decode_codes idx lỗi: {e}"))?;
            let z_q = self.quantizers[q]
                .decode_code(&idx_t)
                .map_err(|e| format!("MOSS quantizer[{q}] decode lỗi: {e}"))?;
            acc = (&acc + &z_q).map_err(|e| format!("MOSS quantizer sum lỗi: {e}"))?;
        }
        if let Some(proj) = &self.output_proj {
            proj.forward(&acc)
                .map_err(|e| format!("MOSS quantizer output_proj lỗi: {e}"))
        } else {
            Ok(acc)
        }
    }

    /// Decodes RVQ codes already resident on device with shape `[B, T, n_q]` (`DType::U32`),
    /// returning `[B, output_dim, T]` (`DType::F32`) without intermediate transposes.
    fn decode_codes_u32_gpu(&self, codes_btq: &Tensor) -> Result<Tensor, String> {
        let (b, t, nq_in) = codes_btq
            .dims3()
            .map_err(|e| format!("MOSS decode_codes_u32_gpu shape lỗi: {e}"))?;
        if codes_btq.dtype() != DType::U32 {
            return Err(format!(
                "MOSS decode_codes_u32_gpu yêu cầu DType::U32, nhận {:?}",
                codes_btq.dtype()
            ));
        }
        if nq_in != self.num_quantizers {
            return Err(format!(
                "MOSS decode_codes_u32_gpu sai số quantizers: nhận {nq_in}, cần {}",
                self.num_quantizers
            ));
        }
        if b == 0 || t == 0 {
            return Tensor::zeros((b, self.output_dim, t), DType::F32, codes_btq.device())
                .map_err(|e| format!("MOSS decode_codes_u32_gpu empty zeros lỗi: {e}"));
        }
        let mut acc_bt: Option<Tensor> = None;
        for q in 0..self.num_quantizers {
            let ids_q = codes_btq
                .narrow(2, q, 1)
                .and_then(|x| x.contiguous())
                .and_then(|x| x.flatten_all())
                .map_err(|e| format!("MOSS quantizer[{q}] narrow ids lỗi: {e}"))?;
            let z_q = self.quantizers[q]
                .decode_code_btc(&ids_q, b, t)
                .map_err(|e| format!("MOSS quantizer[{q}] decode_btc lỗi: {e}"))?;
            acc_bt = Some(match acc_bt {
                None => z_q,
                Some(prev) => (&prev + &z_q).map_err(|e| format!("MOSS quantizer sum lỗi: {e}"))?,
            });
        }
        let acc = match acc_bt {
            Some(t) => t,
            None => Tensor::zeros((b, t, self.rvq_dim), DType::F32, codes_btq.device())
                .map_err(|e| format!("MOSS decode_codes_u32_gpu zero acc lỗi: {e}"))?,
        };
        let out_bt = if let Some(proj) = &self.output_proj {
            proj.forward_btc(&acc)
                .map_err(|e| format!("MOSS quantizer output_proj lỗi: {e}"))?
        } else {
            acc
        };
        out_bt
            .transpose(1, 2)
            .and_then(|x| x.contiguous())
            .map_err(|e| format!("MOSS quantizer transpose lỗi: {e}"))
    }

    /// Packs `batch_frames[b][start..start + t_step]` into `[B, t_step, n_q]` (`DType::U32`),
    /// right-padding past each row's length with `0u32`, clamping valid IDs to `0..codebook_size`,
    /// uploading once, and calling `decode_codes_u32_gpu`.
    fn decode_codes_padded(
        &self,
        batch_frames: &[&[Vec<i64>]],
        start: usize,
        t_step: usize,
        device: &Device,
    ) -> Result<Tensor, String> {
        let b = batch_frames.len();
        let nq = self.num_quantizers;
        if b == 0 || t_step == 0 {
            return Tensor::zeros((b, self.output_dim, t_step), DType::F32, device)
                .map_err(|e| format!("MOSS decode_codes_padded empty zeros lỗi: {e}"));
        }
        let max_code = self.codebook_size.saturating_sub(1) as i64;
        let mut packed = vec![0u32; b * t_step * nq];
        for (bi, frames) in batch_frames.iter().enumerate() {
            let b_off = bi * t_step * nq;
            for ti in 0..t_step {
                let Some(row) = frames.get(start + ti) else {
                    break;
                };
                let t_off = b_off + ti * nq;
                for q in 0..nq {
                    let c = row.get(q).copied().unwrap_or(0).clamp(0, max_code) as u32;
                    packed[t_off + q] = c;
                }
            }
        }
        let codes_btq = Tensor::from_vec(packed, (b, t_step, nq), device)
            .map_err(|e| format!("MOSS decode_codes_padded upload lỗi: {e}"))?;
        self.decode_codes_u32_gpu(&codes_btq)
    }

    fn encode_latents(&self, z: &Tensor) -> Result<Vec<Vec<i64>>, String> {
        let mut residual = if let Some(proj) = &self.input_proj {
            proj.forward(z)
                .map_err(|e| format!("MOSS quantizer input_proj lỗi: {e}"))?
        } else {
            z.clone()
        };
        let t = residual
            .dim(2)
            .map_err(|e| format!("MOSS encode_latents shape lỗi: {e}"))?;
        let mut codes_tnq = vec![vec![0i64; self.num_quantizers]; t];
        for (q, stage) in self.quantizers.iter().enumerate() {
            let (z_q, idx_vec) = stage
                .quantize_residual(&residual)
                .map_err(|e| format!("MOSS quantizer[{q}] encode lỗi: {e}"))?;
            for (ti, c) in idx_vec.into_iter().enumerate() {
                codes_tnq[ti][q] = c;
            }
            residual = (&residual - &z_q)
                .map_err(|e| format!("MOSS quantizer[{q}] residual sub lỗi: {e}"))?;
        }
        Ok(codes_tnq)
    }
}

// ============================================================================
// 3. Projected Causal Sliding-Window Transformer (Interleaved Pair RoPE)
// ============================================================================

struct MossLayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f32,
}

impl MossLayerNorm {
    fn load(store: &WeightStore<'_>, prefix: &str, device: &Device) -> Result<Self, String> {
        let weight = store.load_tensor(&format!("{prefix}.weight"), device, DType::F32)?;
        let bias = store.load_tensor(&format!("{prefix}.bias"), device, DType::F32)?;
        Ok(Self {
            weight,
            bias,
            eps: 1e-5,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        layer_norm(x, &self.weight, &self.bias, self.eps)
    }
}

struct MossTransformerLayer {
    norm1: MossLayerNorm,
    in_proj: CandleLinear,  // [3 * d_model, d_model]
    out_proj: CandleLinear, // [d_model, d_model]
    layer_scale_1: Tensor,  // [d_model]
    norm2: MossLayerNorm,
    ffn_0: CandleLinear,   // [ff_dim, d_model]
    ffn_2: CandleLinear,   // [d_model, ff_dim]
    layer_scale_2: Tensor, // [d_model]
    num_heads: usize,
    head_dim: usize,
    context: usize,
    causal: bool,
    inv_freq: Vec<f64>,
}

#[derive(Default)]
struct MossAttnCache {
    offset: usize,
    k: Option<Tensor>, // [1, num_heads, cached_len, head_dim]
    v: Option<Tensor>, // [1, num_heads, cached_len, head_dim]
}

#[derive(Default)]
struct MossBatchAttnCache {
    offset: usize,
    k: Option<Tensor>, // [B, num_heads, cached_len, head_dim]
    v: Option<Tensor>, // [B, num_heads, cached_len, head_dim]
}

impl MossTransformerLayer {
    fn load(
        store: &WeightStore<'_>,
        prefix: &str,
        d_model: usize,
        num_heads: usize,
        context: usize,
        causal: bool,
        max_period: f64,
        device: &Device,
    ) -> Result<Self, String> {
        let head_dim = d_model / num_heads;
        let half_dim = head_dim / 2;
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|d| 1.0 / max_period.powf((2 * d) as f64 / (head_dim as f64)))
            .collect();
        Ok(Self {
            norm1: MossLayerNorm::load(store, &format!("{prefix}.norm1"), device)?,
            in_proj: store.load_linear(
                &format!("{prefix}.self_attn.in_proj.weight"),
                None,
                device,
                DType::F32,
            )?,
            out_proj: store.load_linear(
                &format!("{prefix}.self_attn.out_proj.weight"),
                None,
                device,
                DType::F32,
            )?,
            layer_scale_1: store.load_tensor(
                &format!("{prefix}.layer_scale_1.scale"),
                device,
                DType::F32,
            )?,
            norm2: MossLayerNorm::load(store, &format!("{prefix}.norm2"), device)?,
            ffn_0: store.load_linear(
                &format!("{prefix}.ffn.0.weight"),
                None,
                device,
                DType::F32,
            )?,
            ffn_2: store.load_linear(
                &format!("{prefix}.ffn.2.weight"),
                None,
                device,
                DType::F32,
            )?,
            layer_scale_2: store.load_tensor(
                &format!("{prefix}.layer_scale_2.scale"),
                device,
                DType::F32,
            )?,
            num_heads,
            head_dim,
            context,
            causal,
            inv_freq,
        })
    }

    /// Applies MOSS interleaved-pair RoPE to `[1, H, T, D]` where adjacent even/odd pairs
    /// `(2d, 2d+1)` rotate by `(cos, sin)`.
    fn apply_interleaved_rope(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let (b, h, t, d) = x.dims4()?;
        let half = d / 2;
        let pairs = x.reshape((b, h, t, half, 2))?;
        let xr = pairs.narrow(4, 0, 1)?.squeeze(4)?;
        let xi = pairs.narrow(4, 1, 1)?.squeeze(4)?;
        let or = (xr.broadcast_mul(cos)? - xi.broadcast_mul(sin)?)?;
        let oi = (xr.broadcast_mul(sin)? + xi.broadcast_mul(cos)?)?;
        Tensor::stack(&[&or, &oi], 4)?.reshape((b, h, t, d))
    }

    fn build_rope_cos_sin(
        &self,
        pos_start: usize,
        t: usize,
        device: &Device,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let mut cos_v = Vec::with_capacity(t * half);
        let mut sin_v = Vec::with_capacity(t * half);
        for ti in 0..t {
            let p = (pos_start + ti) as f64;
            for &freq in &self.inv_freq {
                let ang = p * freq;
                cos_v.push(ang.cos() as f32);
                sin_v.push(ang.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos_v, (1, 1, t, half), device)?;
        let sin = Tensor::from_vec(sin_v, (1, 1, t, half), device)?;
        Ok((cos, sin))
    }

    /// Windowed attention on host FP32 buffers. `q` is `[1, H, t, hd]`, `k_all` / `v_all` are
    /// `[1, H, s_k, hd]`; key `ki` sits at absolute position `k_start_pos + ki` and query
    /// `qi` at `pos_start + qi`. Applies exactly the causal / context mask of the Candle
    /// path and returns `[1, t, H * hd]`.
    fn host_window_attention(
        &self,
        q: &Tensor,
        k_all: &Tensor,
        v_all: &Tensor,
        pos_start: usize,
        k_start_pos: usize,
        scale: f32,
    ) -> candle_core::Result<Tensor> {
        use crate::fast_f32 as ff;
        let (_, heads, t, hd) = q.dims4()?;
        let s_k = k_all.dim(2)?;
        let d_model = heads * hd;
        let mut qv = q.flatten_all()?.to_vec1::<f32>()?;
        for v in qv.iter_mut() {
            *v *= scale;
        }
        // K transposed to `[H, hd, stride]`: scoring a window is then `hd` long AXPYs with no
        // horizontal reduction per key. `stride` is padded so that consecutive rows are an
        // odd multiple of 64 bytes apart modulo 4 KiB; with a power-of-two `s_k` all `hd`
        // row streams would otherwise fight over the same L1 cache set.
        let stride = s_k + (208 + 256 - s_k % 256) % 256;
        let k_flat = k_all.flatten_all()?.to_vec1::<f32>()?;
        let mut kv = vec![0.0f32; heads * hd * stride];
        for (h, kh) in k_flat.chunks_exact(s_k * hd).enumerate() {
            let dst = &mut kv[h * hd * stride..(h + 1) * hd * stride];
            for (ki, krow) in kh.chunks_exact(hd).enumerate() {
                for (d, v) in krow.iter().enumerate() {
                    dst[d * stride + ki] = *v;
                }
            }
        }
        let vv = v_all.flatten_all()?.to_vec1::<f32>()?;
        let (context, causal) = (self.context, self.causal);

        let mut out = vec![0.0f32; t * d_model];
        struct OutPtr(*mut f32);
        // SAFETY: each query row of `out` is written by exactly one chunk.
        unsafe impl Sync for OutPtr {}
        let out_ptr = OutPtr(out.as_mut_ptr());
        let work = t * s_k * d_model * 2;
        ff::par_rows(t, work, &|rows| {
            let out_ptr = &out_ptr;
            let mut scores = vec![0.0f32; s_k];
            // Heads outermost: one head's K/V window stays in L2 across the chunk's queries.
            for h in 0..heads {
                for qi in rows.clone() {
                    let pos_q = pos_start + qi;
                    // Valid keys: `pos_q - context < pos_k <= pos_q` (causal) or up to the end.
                    let lo = (pos_q + 1)
                        .saturating_sub(context)
                        .saturating_sub(k_start_pos)
                        .min(s_k);
                    let hi = if causal {
                        (pos_q + 1).saturating_sub(k_start_pos).min(s_k)
                    } else {
                        s_k
                    };
                    if lo >= hi {
                        continue;
                    }
                    // SAFETY: `[qi * d_model + h * hd ..][..hd]` lies inside `out` and is
                    // written by exactly one chunk (query rows are disjoint across chunks).
                    let oh = unsafe {
                        std::slice::from_raw_parts_mut(out_ptr.0.add(qi * d_model + h * hd), hd)
                    };
                    let qh = &qv[(h * t + qi) * hd..(h * t + qi + 1) * hd];
                    let kh = &kv[h * hd * stride + lo..(h + 1) * hd * stride];
                    let vh = &vv[(h * s_k + lo) * hd..(h * s_k + hi) * hd];
                    let p = &mut scores[..hi - lo];
                    ff::weighted_rows_sum_strided(qh, kh, stride, hi - lo, p);
                    ff::softmax_inplace(p);
                    ff::weighted_rows_sum(p, vh, hd, oh);
                }
            }
        });
        Tensor::from_vec(out, (1, t, d_model), q.device())
    }

    fn forward(
        &self,
        x: &Tensor,
        mut cache: Option<&mut MossAttnCache>,
    ) -> candle_core::Result<Tensor> {
        let (b, t, d_model) = x.dims3()?;
        let dev = x.device();

        let h = self.norm1.forward(x)?;
        let qkv = self
            .in_proj
            .forward(&h)?
            .reshape((b, t, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;

        let pos_start = cache.as_ref().map(|c| c.offset).unwrap_or(0);
        let (cos, sin) = self.build_rope_cos_sin(pos_start, t, dev)?;
        let q_rot = self.apply_interleaved_rope(&q, &cos, &sin)?;
        let k_rot = self.apply_interleaved_rope(&k, &cos, &sin)?;

        let (k_all, v_all, k_start_pos) = if let Some(c) = cache.as_deref_mut() {
            let (k_cat, v_cat, prev_len) = match (&c.k, &c.v) {
                (Some(ck), Some(cv)) => {
                    let prev = ck.dim(2)?;
                    (
                        Tensor::cat(&[ck, &k_rot], 2)?,
                        Tensor::cat(&[cv, &v], 2)?,
                        prev,
                    )
                }
                _ => (k_rot.clone(), v.clone(), 0),
            };
            let total_k = k_cat.dim(2)?;
            let max_keep = self.context.saturating_sub(1);
            if max_keep > 0 {
                let keep = total_k.min(max_keep);
                let start = total_k - keep;
                c.k = Some(k_cat.narrow(2, start, keep)?.contiguous()?);
                c.v = Some(v_cat.narrow(2, start, keep)?.contiguous()?);
            } else {
                c.k = None;
                c.v = None;
            }
            c.offset = pos_start + t;
            (k_cat, v_cat, pos_start.saturating_sub(prev_len))
        } else {
            (k_rot, v, 0)
        };

        let s_k = k_all.dim(2)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();

        if b == 1 && self.context > 0 && dev.is_cpu() && crate::fast_f32::enabled() {
            // Host FP32 path: every query only attends a contiguous window of keys, so score
            // and mix just that window (no `[t, s_k]` score/mask/prob tensors, no work on
            // masked positions), in parallel over queries.
            let attn = self.host_window_attention(
                &q_rot,
                &k_all,
                &v_all,
                pos_start,
                k_start_pos,
                scale as f32,
            )?;
            let attn_out = self.out_proj.forward(&attn)?;
            let x = (x + attn_out.broadcast_mul(&self.layer_scale_1)?)?;
            let ff_h = self.norm2.forward(&x)?;
            let ff_mid = self.ffn_0.forward(&ff_h)?.gelu_erf()?;
            let ff_out = self.ffn_2.forward(&ff_mid)?;
            return x + ff_out.broadcast_mul(&self.layer_scale_2)?;
        }
        let mut scores = (q_rot * scale)?.matmul(&k_all.transpose(2, 3)?.contiguous()?)?;

        if self.causal || self.context > 0 {
            let mut mask = vec![f32::NEG_INFINITY; t * s_k];
            for qi in 0..t {
                let pos_q = pos_start + qi;
                let row_off = qi * s_k;
                for ki in 0..s_k {
                    let pos_k = k_start_pos + ki;
                    let valid_causal = !self.causal || pos_q >= pos_k;
                    let valid_window = if self.context > 0 && pos_q >= pos_k {
                        (pos_q - pos_k) < self.context
                    } else {
                        !self.causal
                    };
                    if valid_causal && valid_window {
                        mask[row_off + ki] = 0.0;
                    }
                }
            }
            let mask_t = Tensor::from_vec(mask, (1, 1, t, s_k), dev)?;
            scores = scores.broadcast_add(&mask_t)?;
        }

        let probs = softmax_last_dim(&scores)?;
        let attn = probs
            .matmul(&v_all)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, d_model))?;
        let attn_out = self.out_proj.forward(&attn)?;
        let x = (x + attn_out.broadcast_mul(&self.layer_scale_1)?)?;

        let ff_h = self.norm2.forward(&x)?;
        let ff_mid = self.ffn_0.forward(&ff_h)?.gelu_erf()?;
        let ff_out = self.ffn_2.forward(&ff_mid)?;
        x + ff_out.broadcast_mul(&self.layer_scale_2)?
    }

    fn qkv_rope(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> candle_core::Result<(Tensor, Tensor, Tensor)> {
        let (b, t, _d_model) = x.dims3()?;
        let h = self.norm1.forward(x)?;
        let qkv = self
            .in_proj
            .forward(&h)?
            .reshape((b, t, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous()?;
        let q_rot = candle_nn::rotary_emb::rope_i(&q, cos, sin)?;
        let k_rot = candle_nn::rotary_emb::rope_i(&k, cos, sin)?;
        Ok((q_rot, k_rot, v))
    }

    fn attn_and_ffn(
        &self,
        x: &Tensor,
        q_rot: &Tensor,
        k_all: &Tensor,
        v_all: &Tensor,
        mask_4d: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let (b, t, d_model) = x.dims3()?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        // Keep transposed K as a stride view (`t()`) with no contiguous copy.
        let mut scores = (q_rot * scale)?.matmul(&k_all.t()?)?;
        if let Some(mask) = mask_4d {
            scores = scores.broadcast_add(mask)?;
        }
        let probs = softmax_last_dim(&scores)?;
        let attn = probs
            .matmul(v_all)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, d_model))?;
        let attn_out = self.out_proj.forward(&attn)?;
        let x = (x + attn_out.broadcast_mul(&self.layer_scale_1)?)?;
        let ff_h = self.norm2.forward(&x)?;
        let ff_mid = self.ffn_0.forward(&ff_h)?.gelu_erf()?;
        let ff_out = self.ffn_2.forward(&ff_mid)?;
        x + ff_out.broadcast_mul(&self.layer_scale_2)
    }

    fn forward_batched_sync(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask_4d: Option<&Tensor>,
        cache: &mut MossBatchAttnCache,
    ) -> candle_core::Result<Tensor> {
        let t_max = x.dim(1)?;
        let (q_rot, k_rot, v) = self.qkv_rope(x, cos, sin)?;
        let (k_all, v_all) = match (&cache.k, &cache.v) {
            (Some(ck), Some(cv)) => (
                Tensor::cat(&[ck, &k_rot], 2)?,
                Tensor::cat(&[cv, &v], 2)?,
            ),
            _ => (k_rot, v),
        };
        let total_k = k_all.dim(2)?;
        let max_keep = self.context.saturating_sub(1);
        if max_keep > 0 {
            let keep = total_k.min(max_keep);
            let start = total_k - keep;
            cache.k = Some(k_all.narrow(2, start, keep)?.contiguous()?);
            cache.v = Some(v_all.narrow(2, start, keep)?.contiguous()?);
        } else {
            cache.k = None;
            cache.v = None;
        }
        cache.offset += t_max;
        self.attn_and_ffn(x, &q_rot, &k_all, &v_all, mask_4d)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batched_pool(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask_4d: Option<&Tensor>,
        c_max: usize,
        valid_frames_stage: &[usize],
        stage_idx: usize,
        layer_idx: usize,
        active_slots: &[usize],
        pool: &mut MossBatchedStreamPool,
    ) -> candle_core::Result<Tensor> {
        let m = active_slots.len();
        let max_keep = self.context.saturating_sub(1);
        let (q_rot, k_rot, v) = self.qkv_rope(x, cos, sin)?;

        let (k_all, v_all) = if c_max > 0 && max_keep > 0 {
            let start = max_keep - c_max;
            let mut k_views = Vec::with_capacity(m);
            let mut v_views = Vec::with_capacity(m);
            for &slot in active_slots {
                let cache = &pool.sessions[slot][stage_idx][layer_idx];
                k_views.push(cache.k_buf.narrow(2, start, c_max)?);
                v_views.push(cache.v_buf.narrow(2, start, c_max)?);
            }
            let ck_batch = Tensor::cat(&k_views, 0)?;
            let cv_batch = Tensor::cat(&v_views, 0)?;
            (
                Tensor::cat(&[&ck_batch, &k_rot], 2)?,
                Tensor::cat(&[&cv_batch, &v], 2)?,
            )
        } else {
            (k_rot.clone(), v.clone())
        };

        let out = self.attn_and_ffn(x, &q_rot, &k_all, &v_all, mask_4d)?;
        drop(k_all);
        drop(v_all);

        // Partial cache commit: persist ONLY `0..t_m` real tokens per stream and advance
        // `cache.offset += t_m` (never `t_max`) so off-phase lead-in / EOS chunks cannot pollute state.
        let sessions = &mut pool.sessions;
        let sc_k_opt = pool.shift_scratch_k[stage_idx].as_ref();
        let sc_v_opt = pool.shift_scratch_v[stage_idx].as_ref();
        if max_keep > 0 {
            for (m_idx, &slot) in active_slots.iter().enumerate() {
                let t_m = valid_frames_stage[m_idx];
                if t_m == 0 {
                    continue;
                }
                let cache = &mut sessions[slot][stage_idx][layer_idx];
                if t_m >= max_keep {
                    let k_tail = k_rot
                        .narrow(0, m_idx, 1)?
                        .narrow(2, t_m - max_keep, max_keep)?
                        .contiguous()?;
                    let v_tail = v
                        .narrow(0, m_idx, 1)?
                        .narrow(2, t_m - max_keep, max_keep)?
                        .contiguous()?;
                    cache.k_buf.slice_set(&k_tail, 2, 0)?;
                    cache.v_buf.slice_set(&v_tail, 2, 0)?;
                    cache.valid_len = max_keep;
                } else {
                    let keep_old = cache.valid_len.min(max_keep - t_m);
                    if keep_old > 0 {
                        let src_off = max_keep - keep_old;
                        let dst_off = max_keep - keep_old - t_m;
                        let old_k = cache.k_buf.narrow(2, src_off, keep_old)?.contiguous()?;
                        let sc_k = sc_k_opt.ok_or_else(|| {
                            candle_core::Error::Msg(format!(
                                "MOSS pool thiếu shift_scratch_k ở stage {stage_idx}"
                            ))
                        })?;
                        sc_k.slice_set(&old_k, 2, 0)?;
                        let sc_view_k = sc_k.narrow(2, 0, keep_old)?.contiguous()?;
                        cache.k_buf.slice_set(&sc_view_k, 2, dst_off)?;

                        let old_v = cache.v_buf.narrow(2, src_off, keep_old)?.contiguous()?;
                        let sc_v = sc_v_opt.ok_or_else(|| {
                            candle_core::Error::Msg(format!(
                                "MOSS pool thiếu shift_scratch_v ở stage {stage_idx}"
                            ))
                        })?;
                        sc_v.slice_set(&old_v, 2, 0)?;
                        let sc_view_v = sc_v.narrow(2, 0, keep_old)?.contiguous()?;
                        cache.v_buf.slice_set(&sc_view_v, 2, dst_off)?;
                    }
                    let k_real = k_rot.narrow(0, m_idx, 1)?.narrow(2, 0, t_m)?.contiguous()?;
                    let v_real = v.narrow(0, m_idx, 1)?.narrow(2, 0, t_m)?.contiguous()?;
                    let new_off = max_keep - t_m;
                    cache.k_buf.slice_set(&k_real, 2, new_off)?;
                    cache.v_buf.slice_set(&v_real, 2, new_off)?;
                    cache.valid_len = keep_old + t_m;
                }
                cache.offset += t_m;
            }
        } else {
            for (m_idx, &slot) in active_slots.iter().enumerate() {
                let t_m = valid_frames_stage[m_idx];
                if t_m > 0 {
                    sessions[slot][stage_idx][layer_idx].offset += t_m;
                }
            }
        }

        Ok(out)
    }
}

struct MossProjectedTransformer {
    input_proj: Option<CandleLinear>,
    output_proj: Option<CandleLinear>,
    layers: Vec<MossTransformerLayer>,
    num_heads: usize,
    head_dim: usize,
    context: usize,
    causal: bool,
    inv_freq_gpu: Tensor,        // [1, 1, half_dim] F32
    arange_t_f32: Tensor,        // [1, MOSS_ROPE_CACHE_LEN] F32
    arange_u32: Tensor,          // [min(context + 1024, cap)] U32
    arange_plus_ctx_u32: Tensor, // [min(context + 1024, cap)] U32
    zero_f32: Tensor,            // [1, 1, 1, 1] F32
    ninf_f32: Tensor,            // [1, 1, 1, 1] F32
}

impl MossProjectedTransformer {
    #[allow(clippy::too_many_arguments)]
    fn new_with_prealloc(
        input_proj: Option<CandleLinear>,
        output_proj: Option<CandleLinear>,
        layers: Vec<MossTransformerLayer>,
        num_heads: usize,
        head_dim: usize,
        context: usize,
        causal: bool,
        inv_freq: &[f64],
        device: &Device,
    ) -> Result<Self, String> {
        let inv_freq_f32: Vec<f32> = inv_freq.iter().map(|&f| f as f32).collect();
        let half_dim = inv_freq_f32.len();
        let inv_freq_gpu = Tensor::from_vec(inv_freq_f32, (1, 1, half_dim), device)
            .map_err(|e| format!("MOSS inv_freq_gpu lỗi: {e}"))?;
        let arange_t_vec: Vec<f32> = (0..MOSS_ROPE_CACHE_LEN).map(|i| i as f32).collect();
        let arange_t_f32 = Tensor::from_vec(arange_t_vec, (1, MOSS_ROPE_CACHE_LEN), device)
            .map_err(|e| format!("MOSS arange_t_f32 lỗi: {e}"))?;
        let arange_cap = context
            .saturating_add(MOSS_ROPE_CACHE_LEN)
            .min(MOSS_ARANGE_U32_PREALLOC_CAP);
        let arange_u32_vec: Vec<u32> = (0..arange_cap).map(|i| i as u32).collect();
        let arange_u32 = Tensor::from_vec(arange_u32_vec, arange_cap, device)
            .map_err(|e| format!("MOSS arange_u32 lỗi: {e}"))?;
        let ctx_u32 = context as u32;
        let arange_plus_ctx_vec: Vec<u32> = (0..arange_cap)
            .map(|i| (i as u32).saturating_add(ctx_u32))
            .collect();
        let arange_plus_ctx_u32 = Tensor::from_vec(arange_plus_ctx_vec, arange_cap, device)
            .map_err(|e| format!("MOSS arange_plus_ctx_u32 lỗi: {e}"))?;
        let zero_f32 = Tensor::zeros((1, 1, 1, 1), DType::F32, device)
            .map_err(|e| format!("MOSS zero_f32 lỗi: {e}"))?;
        let ninf_f32 = Tensor::from_slice(&[f32::NEG_INFINITY], (1, 1, 1, 1), device)
            .map_err(|e| format!("MOSS ninf_f32 lỗi: {e}"))?;

        Ok(Self {
            input_proj,
            output_proj,
            layers,
            num_heads,
            head_dim,
            context,
            causal,
            inv_freq_gpu,
            arange_t_f32,
            arange_u32,
            arange_plus_ctx_u32,
            zero_f32,
            ninf_f32,
        })
    }

    fn load(
        store: &WeightStore<'_>,
        prefix: &str,
        cfg: &MossModuleConfig,
        context: usize,
        device: &Device,
    ) -> Result<Self, String> {
        let d_model = cfg.d_model.unwrap_or(256);
        let num_heads = cfg.num_heads.unwrap_or(4);
        let num_layers = cfg.num_layers.unwrap_or(2);
        let head_dim = d_model / num_heads;
        let half_dim = head_dim / 2;
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|d| 1.0 / cfg.max_period.powf((2 * d) as f64 / (head_dim as f64)))
            .collect();
        let in_proj_key = format!("{prefix}.input_proj.weight");
        let out_proj_key = format!("{prefix}.output_proj.weight");
        let input_proj = if store.contains(&in_proj_key) {
            Some(store.load_linear(&in_proj_key, None, device, DType::F32)?)
        } else {
            None
        };
        let output_proj = if store.contains(&out_proj_key) {
            Some(store.load_linear(&out_proj_key, None, device, DType::F32)?)
        } else {
            None
        };
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            layers.push(MossTransformerLayer::load(
                store,
                &format!("{prefix}.transformer.layers.{l}"),
                d_model,
                num_heads,
                context,
                cfg.causal,
                cfg.max_period,
                device,
            )?);
        }
        Self::new_with_prealloc(
            input_proj,
            output_proj,
            layers,
            num_heads,
            head_dim,
            context,
            cfg.causal,
            &inv_freq,
            device,
        )
    }

    /// Builds `(cos, sin, mask_4d)` once per transformer stage on device.
    /// - `cos`, `sin`: `[t_max, half]` if all `pos_starts_f32` match, else `[M, t_max, half]`.
    /// - `mask_4d`: `[1, 1, t_max, s_k]` if all `left_pads == 0`, else `[M, 1, t_max, s_k]`.
    fn build_stage_rope_and_mask(
        &self,
        pos_starts_f32: &[f32],
        t_max: usize,
        c_max: usize,
        left_pads: &[u32],
        device: &Device,
    ) -> candle_core::Result<(Tensor, Tensor, Option<Tensor>)> {
        let m = pos_starts_f32.len();
        let s_k = c_max + t_max;

        let t_idx = if t_max <= self.arange_t_f32.dim(1)? {
            self.arange_t_f32.narrow(1, 0, t_max)?
        } else {
            let v: Vec<f32> = (0..t_max).map(|i| i as f32).collect();
            Tensor::from_vec(v, (1, t_max), device)?
        };
        let all_same_pos = pos_starts_f32
            .first()
            .map(|&p0| pos_starts_f32.iter().all(|&p| p.to_bits() == p0.to_bits()))
            .unwrap_or(true);
        let angles = if all_same_pos {
            let pos0 = Tensor::from_slice(&pos_starts_f32[..1], (1, 1), device)?;
            pos0.broadcast_add(&t_idx)?
                .unsqueeze(2)?
                .broadcast_mul(&self.inv_freq_gpu)?
                .squeeze(0)?
        } else {
            let pos0 = Tensor::from_slice(pos_starts_f32, (m, 1), device)?;
            pos0.broadcast_add(&t_idx)?
                .unsqueeze(2)?
                .broadcast_mul(&self.inv_freq_gpu)?
        };
        let cos = angles.cos()?.contiguous()?;
        let sin = angles.sin()?.contiguous()?;

        let has_left_pad = left_pads.iter().any(|&p| p > 0);
        if !self.causal && self.context == 0 && !has_left_pad {
            return Ok((cos, sin, None));
        }

        let arange_len = self.arange_u32.dim(0)?;
        let ki = if s_k <= arange_len {
            self.arange_u32.narrow(0, 0, s_k)?
        } else {
            let v: Vec<u32> = (0..s_k).map(|i| i as u32).collect();
            Tensor::from_vec(v, s_k, device)?
        }
        .reshape((1, 1, s_k))?;
        let qi_abs = if s_k <= arange_len {
            self.arange_u32.narrow(0, c_max, t_max)?
        } else {
            let v: Vec<u32> = (c_max..s_k).map(|i| i as u32).collect();
            Tensor::from_vec(v, t_max, device)?
        }
        .reshape((1, t_max, 1))?;

        let cw_ok_opt = match (self.causal, self.context > 0) {
            (true, true) => {
                let causal_ok = ki.broadcast_le(&qi_abs)?;
                let ki_plus_ctx = if s_k <= self.arange_plus_ctx_u32.dim(0)? {
                    self.arange_plus_ctx_u32.narrow(0, 0, s_k)?
                } else {
                    let ctx = self.context as u32;
                    let v: Vec<u32> = (0..s_k).map(|i| (i as u32).saturating_add(ctx)).collect();
                    Tensor::from_vec(v, s_k, device)?
                }
                .reshape((1, 1, s_k))?;
                let window_ok = ki_plus_ctx.broadcast_gt(&qi_abs)?;
                Some(causal_ok.mul(&window_ok)?)
            }
            (true, false) => Some(ki.broadcast_le(&qi_abs)?),
            (false, true) => {
                let future_ok = ki.broadcast_gt(&qi_abs)?;
                let ki_plus_ctx = if s_k <= self.arange_plus_ctx_u32.dim(0)? {
                    self.arange_plus_ctx_u32.narrow(0, 0, s_k)?
                } else {
                    let ctx = self.context as u32;
                    let v: Vec<u32> = (0..s_k).map(|i| (i as u32).saturating_add(ctx)).collect();
                    Tensor::from_vec(v, s_k, device)?
                }
                .reshape((1, 1, s_k))?;
                let window_ok = ki_plus_ctx.broadcast_gt(&qi_abs)?;
                Some(future_ok.maximum(&window_ok)?)
            }
            (false, false) => None,
        };

        let (cond_u8, mask_shape) = if has_left_pad {
            let left_pad_m11 = Tensor::from_slice(left_pads, (m, 1, 1), device)?;
            let valid_key_m = ki.broadcast_ge(&left_pad_m11)?;
            let c3 = match cw_ok_opt {
                Some(cw_ok) => valid_key_m.broadcast_mul(&cw_ok)?,
                None => valid_key_m.broadcast_as((m, t_max, s_k))?,
            };
            (c3.unsqueeze(1)?, (m, 1, t_max, s_k))
        } else {
            let cw_ok = cw_ok_opt.unwrap();
            (cw_ok.unsqueeze(0)?, (1, 1, t_max, s_k))
        };

        let zeros = self.zero_f32.broadcast_as(mask_shape)?;
        let ninfs = self.ninf_f32.broadcast_as(mask_shape)?;
        let mask_4d = cond_u8.where_cond(&zeros, &ninfs)?;
        Ok((cos, sin, Some(mask_4d)))
    }

    fn forward(
        &self,
        x_bct: &Tensor,
        mut caches: Option<&mut [MossAttnCache]>,
    ) -> candle_core::Result<Tensor> {
        let mut x = x_bct.transpose(1, 2)?.contiguous()?;
        if let Some(ip) = &self.input_proj {
            x = ip.forward(&x)?;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let c = caches.as_deref_mut().map(|slice| &mut slice[i]);
            x = layer.forward(&x, c)?;
        }
        if let Some(op) = &self.output_proj {
            x = op.forward(&x)?;
        }
        x.transpose(1, 2)?.contiguous()
    }

    fn forward_batched_sync(
        &self,
        x_bct: &Tensor,
        caches: &mut [MossBatchAttnCache],
    ) -> candle_core::Result<Tensor> {
        let mut x = x_bct.transpose(1, 2)?.contiguous()?;
        if let Some(ip) = &self.input_proj {
            x = ip.forward(&x)?;
        }
        if !self.layers.is_empty() {
            let b = x.dim(0)?;
            let t_max = x.dim(1)?;
            let prev_len = caches[0].k.as_ref().map(|k| k.dim(2)).transpose()?.unwrap_or(0);
            let pos_starts = vec![caches[0].offset as f32; b];
            let left_pads = vec![0u32; b];
            let (cos, sin, mask_4d) =
                self.build_stage_rope_and_mask(&pos_starts, t_max, prev_len, &left_pads, x.device())?;
            for (i, layer) in self.layers.iter().enumerate() {
                x = layer.forward_batched_sync(&x, &cos, &sin, mask_4d.as_ref(), &mut caches[i])?;
            }
        }
        if let Some(op) = &self.output_proj {
            x = op.forward(&x)?;
        }
        x.transpose(1, 2)?.contiguous()
    }

    fn forward_batched_pool(
        &self,
        x_bct: &Tensor,
        valid_frames_stage: &[usize],
        stage_idx: usize,
        active_slots: &[usize],
        pool: &mut MossBatchedStreamPool,
    ) -> candle_core::Result<Tensor> {
        let mut x = x_bct.transpose(1, 2)?.contiguous()?;
        if let Some(ip) = &self.input_proj {
            x = ip.forward(&x)?;
        }
        if !self.layers.is_empty() {
            let m = active_slots.len();
            let t_max = x.dim(1)?;
            let mut c_max = 0usize;
            let mut valid_lens = Vec::with_capacity(m);
            let mut pos_starts = Vec::with_capacity(m);
            for &slot in active_slots {
                let c0 = &pool.sessions[slot][stage_idx][0];
                valid_lens.push(c0.valid_len);
                pos_starts.push(c0.offset as f32);
                if c0.valid_len > c_max {
                    c_max = c0.valid_len;
                }
            }
            let left_pads: Vec<u32> = valid_lens.iter().map(|&vl| (c_max - vl) as u32).collect();
            let (cos, sin, mask_4d) =
                self.build_stage_rope_and_mask(&pos_starts, t_max, c_max, &left_pads, x.device())?;
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                x = layer.forward_batched_pool(
                    &x,
                    &cos,
                    &sin,
                    mask_4d.as_ref(),
                    c_max,
                    valid_frames_stage,
                    stage_idx,
                    layer_idx,
                    active_slots,
                    pool,
                )?;
            }
        }
        if let Some(op) = &self.output_proj {
            x = op.forward(&x)?;
        }
        x.transpose(1, 2)?.contiguous()
    }
}

enum MossStage {
    PatchedPretransform {
        patch_size: usize,
        is_downsample: bool,
    },
    Transformer(MossProjectedTransformer),
}

impl MossStage {
    fn forward(
        &self,
        x: &Tensor,
        caches: Option<&mut [MossAttnCache]>,
    ) -> candle_core::Result<Tensor> {
        match self {
            Self::PatchedPretransform {
                patch_size,
                is_downsample: true,
            } => {
                let (b, d, l) = x.dims3()?;
                let h = *patch_size;
                x.reshape((b, d, l / h, h))?
                    .permute((0, 1, 3, 2))?
                    .contiguous()?
                    .reshape((b, d * h, l / h))
            }
            Self::PatchedPretransform {
                patch_size,
                is_downsample: false,
            } => {
                let (b, d_in, l) = x.dims3()?;
                let h = *patch_size;
                let d = d_in / h;
                x.reshape((b, d, h, l))?
                    .permute((0, 1, 3, 2))?
                    .contiguous()?
                    .reshape((b, d, l * h))
            }
            Self::Transformer(tr) => tr.forward(x, caches),
        }
    }
}

// ============================================================================
// 4. Streaming Session & Public MossAudioCodec API
// ============================================================================

pub struct MossStreamSession {
    stage_caches: Vec<Vec<MossAttnCache>>,
}

impl MossStreamSession {
    fn new(stages: &[MossStage]) -> Self {
        let stage_caches = stages
            .iter()
            .map(|st| match st {
                MossStage::Transformer(tr) => {
                    (0..tr.layers.len()).map(|_| MossAttnCache::default()).collect()
                }
                MossStage::PatchedPretransform { .. } => Vec::new(),
            })
            .collect();
        Self { stage_caches }
    }
}

struct MossBatchDecodeState {
    stage_caches: Vec<Vec<MossBatchAttnCache>>,
}

impl MossBatchDecodeState {
    fn new(stages: &[MossStage]) -> Self {
        let stage_caches = stages
            .iter()
            .map(|st| match st {
                MossStage::Transformer(tr) => (0..tr.layers.len())
                    .map(|_| MossBatchAttnCache::default())
                    .collect(),
                MossStage::PatchedPretransform { .. } => Vec::new(),
            })
            .collect();
        Self { stage_caches }
    }
}

pub struct MossPoolLayerCache {
    pub k_buf: Tensor, // [1, H, max_keep.max(1), D] F32 contiguous
    pub v_buf: Tensor, // [1, H, max_keep.max(1), D] F32 contiguous
    pub valid_len: usize,
    pub offset: usize,
}

pub struct MossBatchedStreamPool {
    pub max_streams: usize,
    /// `[slot][stage][layer]`; empty inner Vec for `PatchedPretransform` stages.
    sessions: Vec<Vec<Vec<MossPoolLayerCache>>>,
    /// Per-stage scratch buffers `[1, H, max_keep.max(1), D]` so `slice_set` shifts never alias `k_buf` / `v_buf`.
    shift_scratch_k: Vec<Option<Tensor>>,
    shift_scratch_v: Vec<Option<Tensor>>,
}

impl MossBatchedStreamPool {
    pub fn new(codec: &MossAudioCodec, max_streams: usize) -> Result<Self, String> {
        let mut sessions = Vec::with_capacity(max_streams);
        for _ in 0..max_streams {
            let mut stage_vec = Vec::with_capacity(codec.decoder.len());
            for stage in &codec.decoder {
                match stage {
                    MossStage::Transformer(tr) => {
                        let alloc_keep = tr.context.saturating_sub(1).max(1);
                        let mut layers = Vec::with_capacity(tr.layers.len());
                        for l in &tr.layers {
                            let k_buf = Tensor::zeros(
                                (1, l.num_heads, alloc_keep, l.head_dim),
                                DType::F32,
                                &codec.device,
                            )
                            .map_err(|e| format!("MOSS pool alloc k_buf lỗi: {e}"))?;
                            let v_buf = Tensor::zeros(
                                (1, l.num_heads, alloc_keep, l.head_dim),
                                DType::F32,
                                &codec.device,
                            )
                            .map_err(|e| format!("MOSS pool alloc v_buf lỗi: {e}"))?;
                            layers.push(MossPoolLayerCache {
                                k_buf,
                                v_buf,
                                valid_len: 0,
                                offset: 0,
                            });
                        }
                        stage_vec.push(layers);
                    }
                    MossStage::PatchedPretransform { .. } => stage_vec.push(Vec::new()),
                }
            }
            sessions.push(stage_vec);
        }

        let mut shift_scratch_k = Vec::with_capacity(codec.decoder.len());
        let mut shift_scratch_v = Vec::with_capacity(codec.decoder.len());
        for stage in &codec.decoder {
            match stage {
                MossStage::Transformer(tr) => {
                    let alloc_keep = tr.context.saturating_sub(1).max(1);
                    let sk = Tensor::zeros(
                        (1, tr.num_heads, alloc_keep, tr.head_dim),
                        DType::F32,
                        &codec.device,
                    )
                    .map_err(|e| format!("MOSS pool alloc shift_scratch_k lỗi: {e}"))?;
                    let sv = Tensor::zeros(
                        (1, tr.num_heads, alloc_keep, tr.head_dim),
                        DType::F32,
                        &codec.device,
                    )
                    .map_err(|e| format!("MOSS pool alloc shift_scratch_v lỗi: {e}"))?;
                    shift_scratch_k.push(Some(sk));
                    shift_scratch_v.push(Some(sv));
                }
                MossStage::PatchedPretransform { .. } => {
                    shift_scratch_k.push(None);
                    shift_scratch_v.push(None);
                }
            }
        }

        Ok(Self {
            max_streams,
            sessions,
            shift_scratch_k,
            shift_scratch_v,
        })
    }

    /// O(1) zero-kernel reset of a slot's decoder KV cache metadata.
    pub fn reset_slot(&mut self, slot: usize) {
        if let Some(stages) = self.sessions.get_mut(slot) {
            for layers in stages {
                for cache in layers {
                    cache.valid_len = 0;
                    cache.offset = 0;
                }
            }
        }
    }
}

pub struct MossAudioCodec {
    device: Device,
    pub sample_rate: u32,
    pub downsample_rate: usize,
    pub number_channels: usize,
    pub enable_channel_interleave: bool,
    encoder: Vec<MossStage>,
    quantizer: MossResidualLfq,
    decoder: Vec<MossStage>,
}

impl MossAudioCodec {
    pub fn load_from_dir(codec_dir: &Path, device: &Device) -> Result<Self, String> {
        let cfg_path = codec_dir.join("config.json");
        let cfg_raw = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Không đọc được {}: {e}", cfg_path.display()))?;
        let cfg: MossCodecConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| format!("MOSS config.json lỗi JSON: {e}"))?;

        let weights_path = {
            let p1 = codec_dir.join("model-00001-of-00001.safetensors");
            let p2 = codec_dir.join("model.safetensors");
            if p1.is_file() {
                p1
            } else if p2.is_file() {
                p2
            } else {
                return Err(format!(
                    "Thiếu tệp safetensors MOSS tại {} (cần `model-00001-of-00001.safetensors` hoặc `model.safetensors`).",
                    codec_dir.display()
                ));
            }
        };
        let bytes = std::fs::read(&weights_path)
            .map_err(|e| format!("Không đọc được {}: {e}", weights_path.display()))?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| format!("Lỗi phân tích MOSS safetensors: {e}"))?;
        let store = WeightStore::from_safetensors(st, "");
        Self::load_with_store(&cfg, &store, device)
    }

    pub fn load_from_gguf(gguf: &AudiocppGguf, device: &Device) -> Result<Self, String> {
        let cfg_raw = gguf.embedded_file_utf8("speech_tokenizer/config.json")?;
        let cfg: MossCodecConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| format!("MOSS embedded config.json lỗi JSON: {e}"))?;
        let store = WeightStore::from_gguf(gguf, "speech_tokenizer_weights/");
        Self::load_with_store(&cfg, &store, device)
    }

    fn load_with_store(
        cfg: &MossCodecConfig,
        store: &WeightStore<'_>,
        device: &Device,
    ) -> Result<Self, String> {
        let interleave_factor = if cfg.number_channels > 1 && cfg.enable_channel_interleave {
            cfg.number_channels
        } else {
            1
        };
        let mut rate = (cfg.sampling_rate * interleave_factor) as f64;
        let mut encoder = Vec::with_capacity(cfg.encoder_kwargs.len());
        for (i, m) in cfg.encoder_kwargs.iter().enumerate() {
            match m.module_type.as_str() {
                "PatchedPretransform" => {
                    let p = m.patch_size.unwrap_or(1);
                    encoder.push(MossStage::PatchedPretransform {
                        patch_size: p,
                        is_downsample: true,
                    });
                    rate /= p as f64;
                }
                "Transformer" => {
                    let dur = m
                        .context_duration
                        .unwrap_or(cfg.causal_transformer_context_duration);
                    let context = (rate * dur).round() as usize;
                    let tr = MossProjectedTransformer::load(
                        store,
                        &format!("encoder.{i}"),
                        m,
                        context,
                        device,
                    )?;
                    encoder.push(MossStage::Transformer(tr));
                }
                other => return Err(format!("MOSS encoder module_type không hỗ trợ: {other}")),
            }
        }

        let quantizer = MossResidualLfq::load(store, &cfg.quantizer_kwargs, device)?;

        let mut decoder = Vec::with_capacity(cfg.decoder_kwargs.len());
        for (i, m) in cfg.decoder_kwargs.iter().enumerate() {
            match m.module_type.as_str() {
                "PatchedPretransform" => {
                    let p = m.patch_size.unwrap_or(1);
                    decoder.push(MossStage::PatchedPretransform {
                        patch_size: p,
                        is_downsample: false,
                    });
                    rate *= p as f64;
                }
                "Transformer" => {
                    let dur = m
                        .context_duration
                        .unwrap_or(cfg.causal_transformer_context_duration);
                    let context = (rate * dur).round() as usize;
                    let tr = MossProjectedTransformer::load(
                        store,
                        &format!("decoder.{i}"),
                        m,
                        context,
                        device,
                    )?;
                    decoder.push(MossStage::Transformer(tr));
                }
                other => return Err(format!("MOSS decoder module_type không hỗ trợ: {other}")),
            }
        }

        Ok(Self {
            device: device.clone(),
            sample_rate: cfg.sampling_rate as u32,
            downsample_rate: cfg.downsample_rate,
            number_channels: cfg.number_channels,
            enable_channel_interleave: cfg.enable_channel_interleave,
            encoder,
            quantizer,
            decoder,
        })
    }

    pub fn new_decode_session(&self) -> MossStreamSession {
        MossStreamSession::new(&self.decoder)
    }

    pub fn decode_step(
        &self,
        session: &mut MossStreamSession,
        frames: &[Vec<i64>],
    ) -> Result<Vec<f32>, String> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let mut x = self.quantizer.decode_codes(frames, &self.device)?;
        for (i, stage) in self.decoder.iter().enumerate() {
            let caches = match stage {
                MossStage::Transformer(_) => Some(session.stage_caches[i].as_mut_slice()),
                MossStage::PatchedPretransform { .. } => None,
            };
            x = stage
                .forward(&x, caches)
                .map_err(|e| format!("MOSS decoder stage {i} lỗi: {e}"))?;
        }
        self.tensor_to_mono_wav(&x)
    }

    pub fn decode_full(&self, frames: &[Vec<i64>]) -> Result<Vec<f32>, String> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        // Every decoder transformer is strictly causal, so chunking through MossStreamSession
        // gives mathematically identical results while bounding attention memory to O(chunk * context).
        let mut session = self.new_decode_session();
        let mut out = Vec::with_capacity(frames.len() * self.downsample_rate);
        for chunk in frames.chunks(MOSS_STREAM_CHUNK_FRAMES) {
            let wav = self.decode_step(&mut session, chunk)?;
            out.extend_from_slice(&wav);
        }
        Ok(out)
    }

    /// Encodes a 48 kHz mono waveform into `[n_frames][16]` RVQ codes (matching
    /// `inference_v3_turbo.py::_encode_ref_wav`).
    pub fn encode_wav_48k(&self, mono_48k: &[f32]) -> Result<Vec<Vec<i64>>, String> {
        if mono_48k.is_empty() {
            return Ok(Vec::new());
        }
        let frame_samples = self.downsample_rate;
        let n_frames = mono_48k.len().div_ceil(frame_samples);
        let padded_len = n_frames * frame_samples;
        let interleave = if self.number_channels > 1 && self.enable_channel_interleave {
            self.number_channels
        } else {
            1
        };

        let mut enc_session = MossStreamSession::new(&self.encoder);
        let mut all_codes = Vec::with_capacity(n_frames);

        for chunk_start in (0..n_frames).step_by(MOSS_STREAM_CHUNK_FRAMES) {
            let chunk_frames = (n_frames - chunk_start).min(MOSS_STREAM_CHUNK_FRAMES);
            let s0 = chunk_start * frame_samples;
            let s1 = (chunk_start + chunk_frames) * frame_samples;
            let mut interleaved = Vec::with_capacity((s1 - s0) * interleave);
            for idx in s0..s1.min(padded_len) {
                let sample = mono_48k.get(idx).copied().unwrap_or(0.0);
                for _ in 0..interleave {
                    interleaved.push(sample);
                }
            }
            let len = interleaved.len();
            let mut x = Tensor::from_vec(interleaved, (1, 1, len), &self.device)
                .map_err(|e| format!("MOSS encode input tensor lỗi: {e}"))?;
            for (i, stage) in self.encoder.iter().enumerate() {
                let caches = match stage {
                    MossStage::Transformer(_) => Some(enc_session.stage_caches[i].as_mut_slice()),
                    MossStage::PatchedPretransform { .. } => None,
                };
                x = stage
                    .forward(&x, caches)
                    .map_err(|e| format!("MOSS encoder stage {i} lỗi: {e}"))?;
            }
            let codes = self.quantizer.encode_latents(&x)?;
            all_codes.extend(codes);
        }
        all_codes.truncate(n_frames);
        Ok(all_codes)
    }

    fn tensor_to_mono_wav(&self, x: &Tensor) -> Result<Vec<f32>, String> {
        let flat = x
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| format!("MOSS đọc waveform đầu ra lỗi: {e}"))?;
        if self.number_channels > 1 && self.enable_channel_interleave {
            let ch = self.number_channels;
            let inv = 1.0 / (ch as f32);
            let mut mono = Vec::with_capacity(flat.len() / ch);
            for frame in flat.chunks_exact(ch) {
                let sum: f32 = frame.iter().copied().sum();
                mono.push(sum * inv);
            }
            Ok(mono)
        } else {
            Ok(flat)
        }
    }

    pub fn is_decoder_strictly_causal(&self) -> bool {
        self.decoder.iter().all(|st| match st {
            MossStage::Transformer(tr) => tr.causal && tr.layers.iter().all(|l| l.causal),
            MossStage::PatchedPretransform { .. } => true,
        })
    }

    fn tensor_to_mono_wav_batch(
        &self,
        x: &Tensor,
        valid_frames: &[usize],
    ) -> Result<Vec<Vec<f32>>, String> {
        let (b, c_out, l_out) = x
            .dims3()
            .map_err(|e| format!("MOSS tensor_to_mono_wav_batch shape lỗi: {e}"))?;
        if b != valid_frames.len() {
            return Err(format!(
                "MOSS tensor_to_mono_wav_batch batch mismatch: tensor={b}, valid_frames={}",
                valid_frames.len()
            ));
        }
        if b == 0 {
            return Ok(Vec::new());
        }
        let spf = self.downsample_rate;
        let (mono, samples_per_row) = if self.number_channels > 1 && self.enable_channel_interleave {
            let ch = self.number_channels;
            if c_out != 1 || l_out % ch != 0 {
                return Err(format!(
                    "MOSS interleaved output shape không hợp lệ: ({b}, {c_out}, {l_out}), ch={ch}"
                ));
            }
            let total_samples = l_out / ch;
            // Average interleaved channels on device before D2H transfer (cuts PCIe bytes by 1/ch).
            let m = x
                .reshape((b, total_samples, ch))
                .and_then(|t| t.mean(2))
                .and_then(|t| t.contiguous())
                .map_err(|e| format!("MOSS GPU stereo-to-mono lỗi: {e}"))?;
            (m, total_samples)
        } else if c_out > 1 {
            let m = x
                .mean(1)
                .and_then(|t| t.contiguous())
                .map_err(|e| format!("MOSS GPU multi-channel mean lỗi: {e}"))?;
            (m, l_out)
        } else {
            let m = x
                .reshape((b, l_out))
                .and_then(|t| t.contiguous())
                .map_err(|e| format!("MOSS reshape mono output lỗi: {e}"))?;
            (m, l_out)
        };

        let flat = mono
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| format!("MOSS đọc batch waveform đầu ra lỗi: {e}"))?;
        let mut out = Vec::with_capacity(b);
        for (bi, &vf) in valid_frames.iter().enumerate() {
            let take = vf.saturating_mul(spf).min(samples_per_row);
            let off = bi * samples_per_row;
            out.push(flat[off..off + take].to_vec());
        }
        Ok(out)
    }

    fn run_decoder_batch_sync(
        &self,
        mut x: Tensor,
        state: &mut MossBatchDecodeState,
    ) -> Result<Tensor, String> {
        for (i, stage) in self.decoder.iter().enumerate() {
            x = match stage {
                MossStage::PatchedPretransform {
                    is_downsample: true,
                    ..
                } => {
                    return Err(format!(
                        "MOSS decoder stage {i} không hỗ trợ downsample PatchedPretransform"
                    ));
                }
                MossStage::PatchedPretransform { .. } => stage
                    .forward(&x, None)
                    .map_err(|e| format!("MOSS batched decoder stage {i} lỗi: {e}"))?,
                MossStage::Transformer(tr) => tr
                    .forward_batched_sync(&x, state.stage_caches[i].as_mut_slice())
                    .map_err(|e| format!("MOSS batched decoder stage {i} lỗi: {e}"))?,
            };
        }
        Ok(x)
    }

    fn run_decoder_step_batch(
        &self,
        mut x: Tensor,
        pool: &mut MossBatchedStreamPool,
        active_slots: &[usize],
        valid_frames: &[usize],
    ) -> Result<Tensor, String> {
        let mut stage_scale = 1usize;
        let mut valid_frames_stage = Vec::with_capacity(valid_frames.len());
        for (i, stage) in self.decoder.iter().enumerate() {
            match stage {
                MossStage::PatchedPretransform {
                    patch_size,
                    is_downsample: false,
                } => {
                    x = stage
                        .forward(&x, None)
                        .map_err(|e| format!("MOSS stream batch stage {i} lỗi: {e}"))?;
                    stage_scale = stage_scale
                        .checked_mul(*patch_size)
                        .ok_or_else(|| format!("MOSS stage_scale overflow ở stage {i}"))?;
                }
                MossStage::PatchedPretransform {
                    is_downsample: true,
                    ..
                } => {
                    return Err(format!(
                        "MOSS decoder stage {i} không hỗ trợ downsample PatchedPretransform"
                    ));
                }
                MossStage::Transformer(tr) => {
                    valid_frames_stage.clear();
                    for &vf in valid_frames {
                        valid_frames_stage.push(vf.saturating_mul(stage_scale));
                    }
                    x = tr
                        .forward_batched_pool(&x, &valid_frames_stage, i, active_slots, pool)
                        .map_err(|e| format!("MOSS stream batch stage {i} lỗi: {e}"))?;
                }
            }
        }
        Ok(x)
    }

    fn validate_step_batch_args(
        &self,
        pool: &MossBatchedStreamPool,
        active_slots: &[usize],
        batch_len: usize,
    ) -> Result<(), String> {
        if active_slots.len() != batch_len {
            return Err(format!(
                "MOSS decode_step_batch mismatch: active_slots={}, batch={batch_len}",
                active_slots.len()
            ));
        }
        if active_slots.is_empty() {
            return Ok(());
        }
        if !self.is_decoder_strictly_causal() {
            return Err("MOSS decode_step_batch yêu cầu decoder strictly causal".to_string());
        }
        if pool.sessions.len() < pool.max_streams {
            return Err("MOSS MossBatchedStreamPool không hợp lệ".to_string());
        }
        if let Some(st0) = pool.sessions.first() {
            if st0.len() != self.decoder.len() {
                return Err(format!(
                    "MOSS pool stage count không khớp decoder: pool={}, decoder={}",
                    st0.len(),
                    self.decoder.len()
                ));
            }
        }
        for (i, &slot) in active_slots.iter().enumerate() {
            if slot >= pool.max_streams {
                return Err(format!(
                    "MOSS slot {slot} vượt quá max_streams={}",
                    pool.max_streams
                ));
            }
            for &prev in &active_slots[..i] {
                if prev == slot {
                    return Err(format!(
                        "MOSS decode_step_batch không cho phép slot trùng lặp: {slot}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Windowed batched RVQ decode on host frame slices, chunked by `MOSS_BATCH_CHUNK_FRAMES`
    /// to bound `decoder.7` attention VRAM.
    pub fn decode_codes_batch(
        &self,
        batch_frames: &[Vec<Vec<i64>>],
    ) -> Result<Vec<Vec<f32>>, String> {
        if batch_frames.is_empty() {
            return Ok(Vec::new());
        }
        if batch_frames.len() == 1 || !self.is_decoder_strictly_causal() {
            let mut out = Vec::with_capacity(batch_frames.len());
            for frames in batch_frames {
                out.push(self.decode_full(frames)?);
            }
            return Ok(out);
        }
        let b = batch_frames.len();
        let valid_frames: Vec<usize> = batch_frames.iter().map(|f| f.len()).collect();
        let t_max = valid_frames.iter().copied().max().unwrap_or(0);
        if t_max == 0 {
            return Ok(vec![Vec::new(); b]);
        }
        let refs: Vec<&[Vec<i64>]> = batch_frames.iter().map(|f| f.as_slice()).collect();
        let spf = self.downsample_rate;
        let mut out_wavs: Vec<Vec<f32>> = valid_frames
            .iter()
            .map(|&vf| Vec::with_capacity(vf * spf))
            .collect();
        let mut state = MossBatchDecodeState::new(&self.decoder);
        for chunk_start in (0..t_max).step_by(MOSS_BATCH_CHUNK_FRAMES) {
            let t_step = (t_max - chunk_start).min(MOSS_BATCH_CHUNK_FRAMES);
            let x = self
                .quantizer
                .decode_codes_padded(&refs, chunk_start, t_step, &self.device)?;
            let x = self.run_decoder_batch_sync(x, &mut state)?;
            let chunk_valid: Vec<usize> = valid_frames
                .iter()
                .map(|&vf| vf.saturating_sub(chunk_start).min(t_step))
                .collect();
            let chunk_wavs = self.tensor_to_mono_wav_batch(&x, &chunk_valid)?;
            for (dst, src) in out_wavs.iter_mut().zip(chunk_wavs.into_iter()) {
                dst.extend_from_slice(&src);
            }
        }
        Ok(out_wavs)
    }

    /// Windowed batched RVQ decode from a `[B, T_max, n_q]` (`DType::U32`) tensor already
    /// resident on `self.device` (zero D2H/H2D round-trip for codes).
    pub fn decode_codes_batch_gpu(
        &self,
        codes_btq: &Tensor,
        valid_frames: &[usize],
    ) -> Result<Vec<Vec<f32>>, String> {
        let (b, t_max, nq_in) = codes_btq
            .dims3()
            .map_err(|e| format!("MOSS decode_codes_batch_gpu shape lỗi: {e}"))?;
        if b != valid_frames.len() {
            return Err(format!(
                "MOSS decode_codes_batch_gpu batch mismatch: tensor={b}, valid_frames={}",
                valid_frames.len()
            ));
        }
        if codes_btq.dtype() != DType::U32 {
            return Err(format!(
                "MOSS decode_codes_batch_gpu yêu cầu DType::U32, nhận {:?}",
                codes_btq.dtype()
            ));
        }
        let nq = self.quantizer.num_quantizers;
        if nq_in != nq {
            return Err(format!(
                "MOSS decode_codes_batch_gpu sai số quantizers: nhận {nq_in}, cần {nq}"
            ));
        }
        if b == 0 {
            return Ok(Vec::new());
        }
        if t_max == 0 {
            return Ok(vec![Vec::new(); b]);
        }
        if !self.is_decoder_strictly_causal() || (b == 1 && self.device.is_cpu()) {
            let flat = codes_btq
                .flatten_all()
                .and_then(|t| t.to_vec1::<u32>())
                .map_err(|e| format!("MOSS decode_codes_batch_gpu fallback đọc mã lỗi: {e}"))?;
            let mut out = Vec::with_capacity(b);
            for (bi, &vf) in valid_frames.iter().enumerate() {
                let take = vf.min(t_max);
                let mut frames = Vec::with_capacity(take);
                let b_off = bi * t_max * nq;
                for ti in 0..take {
                    let t_off = b_off + ti * nq;
                    frames.push((0..nq).map(|q| flat[t_off + q] as i64).collect());
                }
                out.push(self.decode_full(&frames)?);
            }
            return Ok(out);
        }
        let spf = self.downsample_rate;
        let mut out_wavs: Vec<Vec<f32>> = valid_frames
            .iter()
            .map(|&vf| Vec::with_capacity(vf.min(t_max) * spf))
            .collect();
        let mut state = MossBatchDecodeState::new(&self.decoder);
        for chunk_start in (0..t_max).step_by(MOSS_BATCH_CHUNK_FRAMES) {
            let t_step = (t_max - chunk_start).min(MOSS_BATCH_CHUNK_FRAMES);
            let chunk_codes = codes_btq
                .narrow(1, chunk_start, t_step)
                .and_then(|t| t.contiguous())
                .map_err(|e| format!("MOSS decode_codes_batch_gpu narrow lỗi: {e}"))?;
            let x = self.quantizer.decode_codes_u32_gpu(&chunk_codes)?;
            let x = self.run_decoder_batch_sync(x, &mut state)?;
            let chunk_valid: Vec<usize> = valid_frames
                .iter()
                .map(|&vf| vf.saturating_sub(chunk_start).min(t_step))
                .collect();
            let chunk_wavs = self.tensor_to_mono_wav_batch(&x, &chunk_valid)?;
            for (dst, src) in out_wavs.iter_mut().zip(chunk_wavs.into_iter()) {
                dst.extend_from_slice(&src);
            }
        }
        Ok(out_wavs)
    }

    /// Heterogeneous stateful streaming decode over `active_slots` using a preallocated
    /// right-aligned `MossBatchedStreamPool`. Commits only each stream's valid tokens.
    pub fn decode_step_batch(
        &self,
        pool: &mut MossBatchedStreamPool,
        active_slots: &[usize],
        batch_frames: &[&[Vec<i64>]],
    ) -> Result<Vec<Vec<f32>>, String> {
        self.validate_step_batch_args(pool, active_slots, batch_frames.len())?;
        if active_slots.is_empty() {
            return Ok(Vec::new());
        }
        let valid_frames: Vec<usize> = batch_frames.iter().map(|f| f.len()).collect();
        let k_max = valid_frames.iter().copied().max().unwrap_or(0);
        if k_max == 0 {
            return Ok(vec![Vec::new(); active_slots.len()]);
        }
        if k_max <= MOSS_BATCH_CHUNK_FRAMES {
            let x = self
                .quantizer
                .decode_codes_padded(batch_frames, 0, k_max, &self.device)?;
            let x = self.run_decoder_step_batch(x, pool, active_slots, &valid_frames)?;
            return self.tensor_to_mono_wav_batch(&x, &valid_frames);
        }
        let spf = self.downsample_rate;
        let mut out_wavs: Vec<Vec<f32>> = valid_frames
            .iter()
            .map(|&vf| Vec::with_capacity(vf * spf))
            .collect();
        for chunk_start in (0..k_max).step_by(MOSS_BATCH_CHUNK_FRAMES) {
            let t_step = (k_max - chunk_start).min(MOSS_BATCH_CHUNK_FRAMES);
            let chunk_valid: Vec<usize> = valid_frames
                .iter()
                .map(|&vf| vf.saturating_sub(chunk_start).min(t_step))
                .collect();
            let x = self
                .quantizer
                .decode_codes_padded(batch_frames, chunk_start, t_step, &self.device)?;
            let x = self.run_decoder_step_batch(x, pool, active_slots, &chunk_valid)?;
            let chunk_wavs = self.tensor_to_mono_wav_batch(&x, &chunk_valid)?;
            for (dst, src) in out_wavs.iter_mut().zip(chunk_wavs.into_iter()) {
                dst.extend_from_slice(&src);
            }
        }
        Ok(out_wavs)
    }

    /// Heterogeneous stateful streaming decode directly from a `[M, k_max, n_q]` (`DType::U32`)
    /// tensor already resident on `self.device`.
    pub fn decode_step_batch_gpu(
        &self,
        pool: &mut MossBatchedStreamPool,
        active_slots: &[usize],
        codes_mkmaxq: &Tensor,
        valid_frames: &[usize],
    ) -> Result<Vec<Vec<f32>>, String> {
        let (m, k_max, nq_in) = codes_mkmaxq
            .dims3()
            .map_err(|e| format!("MOSS decode_step_batch_gpu shape lỗi: {e}"))?;
        self.validate_step_batch_args(pool, active_slots, valid_frames.len())?;
        if m != active_slots.len() {
            return Err(format!(
                "MOSS decode_step_batch_gpu batch mismatch: tensor={m}, active_slots={}",
                active_slots.len()
            ));
        }
        if codes_mkmaxq.dtype() != DType::U32 {
            return Err(format!(
                "MOSS decode_step_batch_gpu yêu cầu DType::U32, nhận {:?}",
                codes_mkmaxq.dtype()
            ));
        }
        if nq_in != self.quantizer.num_quantizers {
            return Err(format!(
                "MOSS decode_step_batch_gpu sai số quantizers: nhận {nq_in}, cần {}",
                self.quantizer.num_quantizers
            ));
        }
        for (i, &vf) in valid_frames.iter().enumerate() {
            if vf > k_max {
                return Err(format!(
                    "MOSS decode_step_batch_gpu valid_frames[{i}]={vf} vượt quá k_max={k_max}"
                ));
            }
        }
        if m == 0 {
            return Ok(Vec::new());
        }
        if k_max == 0 || valid_frames.iter().all(|&vf| vf == 0) {
            return Ok(vec![Vec::new(); m]);
        }
        if k_max <= MOSS_BATCH_CHUNK_FRAMES {
            let x = self.quantizer.decode_codes_u32_gpu(codes_mkmaxq)?;
            let x = self.run_decoder_step_batch(x, pool, active_slots, valid_frames)?;
            return self.tensor_to_mono_wav_batch(&x, valid_frames);
        }
        let spf = self.downsample_rate;
        let mut out_wavs: Vec<Vec<f32>> = valid_frames
            .iter()
            .map(|&vf| Vec::with_capacity(vf * spf))
            .collect();
        for chunk_start in (0..k_max).step_by(MOSS_BATCH_CHUNK_FRAMES) {
            let t_step = (k_max - chunk_start).min(MOSS_BATCH_CHUNK_FRAMES);
            let chunk_codes = codes_mkmaxq
                .narrow(1, chunk_start, t_step)
                .and_then(|t| t.contiguous())
                .map_err(|e| format!("MOSS decode_step_batch_gpu narrow lỗi: {e}"))?;
            let chunk_valid: Vec<usize> = valid_frames
                .iter()
                .map(|&vf| vf.saturating_sub(chunk_start).min(t_step))
                .collect();
            let x = self.quantizer.decode_codes_u32_gpu(&chunk_codes)?;
            let x = self.run_decoder_step_batch(x, pool, active_slots, &chunk_valid)?;
            let chunk_wavs = self.tensor_to_mono_wav_batch(&x, &chunk_valid)?;
            for (dst, src) in out_wavs.iter_mut().zip(chunk_wavs.into_iter()) {
                dst.extend_from_slice(&src);
            }
        }
        Ok(out_wavs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patched_pretransform_is_exact_inverse() {
        let dev = Device::Cpu;
        let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let x = Tensor::from_vec(data.clone(), (1, 2, 12), &dev).unwrap();
        let down = MossStage::PatchedPretransform {
            patch_size: 4,
            is_downsample: true,
        };
        let up = MossStage::PatchedPretransform {
            patch_size: 4,
            is_downsample: false,
        };
        let y = down.forward(&x, None).unwrap();
        assert_eq!(y.dims(), &[1, 8, 3]);
        let rec = up.forward(&y, None).unwrap();
        assert_eq!(rec.dims(), &[1, 2, 12]);
        assert_eq!(rec.flatten_all().unwrap().to_vec1::<f32>().unwrap(), data);
    }

    #[test]
    fn interleaved_rope_rotates_adjacent_pairs() {
        let dev = Device::Cpu;
        let layer = MossTransformerLayer {
            norm1: MossLayerNorm {
                weight: Tensor::ones(4, DType::F32, &dev).unwrap(),
                bias: Tensor::zeros(4, DType::F32, &dev).unwrap(),
                eps: 1e-5,
            },
            in_proj: CandleLinear::from_dense(
                Tensor::zeros((12, 4), DType::F32, &dev).unwrap(),
                None,
            )
            .unwrap(),
            out_proj: CandleLinear::from_dense(
                Tensor::zeros((4, 4), DType::F32, &dev).unwrap(),
                None,
            )
            .unwrap(),
            layer_scale_1: Tensor::ones(4, DType::F32, &dev).unwrap(),
            norm2: MossLayerNorm {
                weight: Tensor::ones(4, DType::F32, &dev).unwrap(),
                bias: Tensor::zeros(4, DType::F32, &dev).unwrap(),
                eps: 1e-5,
            },
            ffn_0: CandleLinear::from_dense(
                Tensor::zeros((8, 4), DType::F32, &dev).unwrap(),
                None,
            )
            .unwrap(),
            ffn_2: CandleLinear::from_dense(
                Tensor::zeros((4, 8), DType::F32, &dev).unwrap(),
                None,
            )
            .unwrap(),
            layer_scale_2: Tensor::ones(4, DType::F32, &dev).unwrap(),
            num_heads: 1,
            head_dim: 4,
            context: 16,
            causal: true,
            inv_freq: vec![1.0, 0.01],
        };

        // At pos=1, pair 0 rotates by 1.0 rad: (1, 0) -> (cos(1), sin(1))
        let x = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (1, 1, 1, 4), &dev).unwrap();
        let (cos, sin) = layer.build_rope_cos_sin(1, 1, &dev).unwrap();
        let rot = layer
            .apply_interleaved_rope(&x, &cos, &sin)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!((rot[0] - 1.0f32.cos()).abs() < 1e-5);
        assert!((rot[1] - 1.0f32.sin()).abs() < 1e-5);
        assert!((rot[2] - (-0.01f32.sin())).abs() < 1e-5);
        assert!((rot[3] - 0.01f32.cos()).abs() < 1e-5);
    }

    #[test]
    fn streaming_attention_matches_batch_causal_attention() {
        let dev = Device::Cpu;
        let w_in = Tensor::from_vec(
            (0..48).map(|i| ((i as f32) * 0.13).sin() * 0.3).collect::<Vec<_>>(),
            (12, 4),
            &dev,
        )
        .unwrap();
        let w_out = Tensor::from_vec(
            (0..16).map(|i| ((i as f32) * 0.27).cos() * 0.3).collect::<Vec<_>>(),
            (4, 4),
            &dev,
        )
        .unwrap();
        let w_ff0 = Tensor::from_vec(
            (0..32).map(|i| ((i as f32) * 0.19).sin() * 0.2).collect::<Vec<_>>(),
            (8, 4),
            &dev,
        )
        .unwrap();
        let w_ff2 = Tensor::from_vec(
            (0..32).map(|i| ((i as f32) * 0.31).cos() * 0.2).collect::<Vec<_>>(),
            (4, 8),
            &dev,
        )
        .unwrap();
        let layer = MossTransformerLayer {
            norm1: MossLayerNorm {
                weight: Tensor::ones(4, DType::F32, &dev).unwrap(),
                bias: Tensor::zeros(4, DType::F32, &dev).unwrap(),
                eps: 1e-5,
            },
            in_proj: CandleLinear::from_dense(w_in, None).unwrap(),
            out_proj: CandleLinear::from_dense(w_out, None).unwrap(),
            layer_scale_1: Tensor::from_vec(vec![0.5f32; 4], 4, &dev).unwrap(),
            norm2: MossLayerNorm {
                weight: Tensor::ones(4, DType::F32, &dev).unwrap(),
                bias: Tensor::zeros(4, DType::F32, &dev).unwrap(),
                eps: 1e-5,
            },
            ffn_0: CandleLinear::from_dense(w_ff0, None).unwrap(),
            ffn_2: CandleLinear::from_dense(w_ff2, None).unwrap(),
            layer_scale_2: Tensor::from_vec(vec![0.5f32; 4], 4, &dev).unwrap(),
            num_heads: 1,
            head_dim: 4,
            context: 4, // sliding window of 4 tokens
            causal: true,
            inv_freq: vec![1.0, 0.01],
        };

        let x = Tensor::from_vec(
            (0..32).map(|i| ((i as f32) * 0.41).sin()).collect::<Vec<_>>(),
            (1, 8, 4),
            &dev,
        )
        .unwrap();

        let y_batch = layer
            .forward(&x, None)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let mut cache = MossAttnCache::default();
        let mut y_stream = Vec::new();
        for start in [0usize, 3, 5] {
            let len = match start {
                0 => 3,
                3 => 2,
                _ => 3,
            };
            let chunk = x.narrow(1, start, len).unwrap().contiguous().unwrap();
            let yc = layer
                .forward(&chunk, Some(&mut cache))
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            y_stream.extend_from_slice(&yc);
        }

        assert_eq!(y_batch.len(), y_stream.len());
        for (a, b) in y_batch.iter().zip(y_stream.iter()) {
            assert!((a - b).abs() < 1e-5, "streaming drift: batch={a}, stream={b}");
        }
    }

    fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i as f32) + seed * 13.7) * 0.371).sin() * scale)
            .collect()
    }

    fn det_tensor(shape: &[usize], seed: f32, scale: f32, dev: &Device) -> Tensor {
        let len: usize = shape.iter().product();
        Tensor::from_vec(det_vec(len, seed, scale), shape, dev).unwrap()
    }

    fn det_linear(out_dim: usize, in_dim: usize, seed: f32, scale: f32, dev: &Device) -> CandleLinear {
        CandleLinear::from_dense(det_tensor(&[out_dim, in_dim], seed, scale, dev), None).unwrap()
    }

    fn det_wn_conv1x1(
        out_dim: usize,
        in_dim: usize,
        seed: f32,
        scale: f32,
        dev: &Device,
    ) -> WnConv1d1x1 {
        let bias = Some(det_tensor(&[out_dim], seed + 0.5, scale * 0.25, dev));
        WnConv1d1x1 {
            linear: CandleLinear::from_dense(
                det_tensor(&[out_dim, in_dim], seed, scale, dev),
                bias,
            )
            .unwrap(),
        }
    }

    fn make_synthetic_layer(
        d_model: usize,
        num_heads: usize,
        context: usize,
        max_period: f64,
        seed: f32,
        dev: &Device,
    ) -> MossTransformerLayer {
        let head_dim = d_model / num_heads;
        let half_dim = head_dim / 2;
        let ff_dim = d_model * 2;
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|d| 1.0 / max_period.powf((2 * d) as f64 / (head_dim as f64)))
            .collect();
        MossTransformerLayer {
            norm1: MossLayerNorm {
                weight: Tensor::from_vec(
                    det_vec(d_model, seed + 1.0, 0.1)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect(),
                    d_model,
                    dev,
                )
                .unwrap(),
                bias: det_tensor(&[d_model], seed + 2.0, 0.05, dev),
                eps: 1e-5,
            },
            in_proj: det_linear(3 * d_model, d_model, seed + 3.0, 0.2, dev),
            out_proj: det_linear(d_model, d_model, seed + 4.0, 0.2, dev),
            layer_scale_1: Tensor::from_vec(vec![0.5f32; d_model], d_model, dev).unwrap(),
            norm2: MossLayerNorm {
                weight: Tensor::from_vec(
                    det_vec(d_model, seed + 5.0, 0.1)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect(),
                    d_model,
                    dev,
                )
                .unwrap(),
                bias: det_tensor(&[d_model], seed + 6.0, 0.05, dev),
                eps: 1e-5,
            },
            ffn_0: det_linear(ff_dim, d_model, seed + 7.0, 0.2, dev),
            ffn_2: det_linear(d_model, ff_dim, seed + 8.0, 0.2, dev),
            layer_scale_2: Tensor::from_vec(vec![0.5f32; d_model], d_model, dev).unwrap(),
            num_heads,
            head_dim,
            context,
            causal: true,
            inv_freq,
        }
    }

    fn make_synthetic_moss_codec(dev: &Device) -> MossAudioCodec {
        let rvq_dim = 16usize;
        let output_dim = 64usize; // 2 * 2 * 2 * 2 * 4
        let codebook_dim = 8usize;
        let codebook_size = 32usize;
        let num_quantizers = 4usize;
        let d_model = 16usize;
        let num_heads = 2usize;
        let head_dim = 8usize;
        let max_period = 10_000.0f64;
        let inv_freq: Vec<f64> = (0..head_dim / 2)
            .map(|d| 1.0 / max_period.powf((2 * d) as f64 / (head_dim as f64)))
            .collect();

        let mut quantizers = Vec::with_capacity(num_quantizers);
        for q in 0..num_quantizers {
            let codebook = det_tensor(
                &[codebook_size, codebook_dim],
                10.0 + q as f32 * 3.0,
                0.35,
                dev,
            );
            let norm = codebook
                .sqr()
                .unwrap()
                .sum_keepdim(1)
                .unwrap()
                .sqrt()
                .unwrap()
                .clamp(1e-12f32, f32::MAX)
                .unwrap();
            let codebook_norm_t = codebook
                .broadcast_div(&norm)
                .unwrap()
                .t()
                .unwrap()
                .contiguous()
                .unwrap();
            quantizers.push(MossLfqStage {
                in_proj: Some(det_wn_conv1x1(
                    codebook_dim,
                    rvq_dim,
                    20.0 + q as f32,
                    0.2,
                    dev,
                )),
                out_proj: Some(det_wn_conv1x1(
                    rvq_dim,
                    codebook_dim,
                    30.0 + q as f32,
                    0.2,
                    dev,
                )),
                codebook,
                codebook_norm_t,
            });
        }
        let quantizer = MossResidualLfq {
            rvq_dim,
            output_dim,
            codebook_size,
            num_quantizers,
            input_proj: None,
            output_proj: Some(det_wn_conv1x1(output_dim, rvq_dim, 40.0, 0.25, dev)),
            quantizers,
        };

        let make_tr = |io_dim: usize, context: usize, seed: f32| -> MossStage {
            let (ip, op) = if io_dim != d_model {
                (
                    Some(det_linear(d_model, io_dim, seed, 0.25, dev)),
                    Some(det_linear(io_dim, d_model, seed + 0.7, 0.25, dev)),
                )
            } else {
                (None, None)
            };
            let layers = vec![
                make_synthetic_layer(d_model, num_heads, context, max_period, seed + 1.0, dev),
                make_synthetic_layer(d_model, num_heads, context, max_period, seed + 11.0, dev),
            ];
            MossStage::Transformer(
                MossProjectedTransformer::new_with_prealloc(
                    ip,
                    op,
                    layers,
                    num_heads,
                    head_dim,
                    context,
                    true,
                    &inv_freq,
                    dev,
                )
                .unwrap(),
            )
        };

        // Exact 9-stage MOSS decoder topology: patch_size = [2, 2, 2, 2, 4], context = [12, 16, 24, 32]
        let decoder = vec![
            MossStage::PatchedPretransform {
                patch_size: 2,
                is_downsample: false,
            }, // 64 -> 32, scale 2
            make_tr(32, 12, 100.0),
            MossStage::PatchedPretransform {
                patch_size: 2,
                is_downsample: false,
            }, // 32 -> 16, scale 4
            make_tr(16, 16, 200.0),
            MossStage::PatchedPretransform {
                patch_size: 2,
                is_downsample: false,
            }, // 16 -> 8, scale 8
            make_tr(8, 24, 300.0),
            MossStage::PatchedPretransform {
                patch_size: 2,
                is_downsample: false,
            }, // 8 -> 4, scale 16
            make_tr(4, 32, 400.0),
            MossStage::PatchedPretransform {
                patch_size: 4,
                is_downsample: false,
            }, // 4 -> 1, scale 64 (interleaved 2ch -> 32 mono samples/frame)
        ];

        MossAudioCodec {
            device: dev.clone(),
            sample_rate: 48_000,
            downsample_rate: 32,
            number_channels: 2,
            enable_channel_interleave: true,
            encoder: Vec::new(),
            quantizer,
            decoder,
        }
    }

    fn make_synthetic_codes(len: usize, num_q: usize, cb_size: usize, seed: usize) -> Vec<Vec<i64>> {
        (0..len)
            .map(|t| {
                (0..num_q)
                    .map(|q| ((t * 7 + q * 13 + seed * 19 + 3) % cb_size) as i64)
                    .collect()
            })
            .collect()
    }

    fn pack_codes_u32(
        batch_frames: &[&[Vec<i64>]],
        t_max: usize,
        num_q: usize,
        dev: &Device,
    ) -> Tensor {
        let b = batch_frames.len();
        let mut packed = vec![0u32; b * t_max * num_q];
        for (bi, seq) in batch_frames.iter().enumerate() {
            for (ti, row) in seq.iter().take(t_max).enumerate() {
                for q in 0..num_q {
                    packed[(bi * t_max + ti) * num_q + q] = row[q] as u32;
                }
            }
        }
        Tensor::from_vec(packed, (b, t_max, num_q), dev).unwrap()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn test_rope_i_matches_apply_interleaved_rope() {
        let dev = Device::Cpu;
        let b = 3usize;
        let h = 2usize;
        let t = 5usize;
        let d = 8usize;
        let max_period = 10_000.0f64;
        let layer = make_synthetic_layer(h * d, h, 16, max_period, 5.0, &dev);
        let tr = MossProjectedTransformer::new_with_prealloc(
            None,
            None,
            Vec::new(),
            h,
            d,
            16,
            true,
            &layer.inv_freq,
            &dev,
        )
        .unwrap();
        let x = det_tensor(&[b, h, t, d], 7.0, 1.0, &dev);

        // Heterogeneous 3D cos/sin: [M, t, d/2]
        let pos_starts = [0.0f32, 7.0, 19.0];
        let left_pads = [0u32; 3];
        let (cos_3d, sin_3d, _) = tr
            .build_stage_rope_and_mask(&pos_starts, t, 0, &left_pads, &dev)
            .unwrap();
        assert_eq!(cos_3d.dims(), &[b, t, d / 2]);
        let y_rope_i = candle_nn::rotary_emb::rope_i(&x, &cos_3d, &sin_3d)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mut y_ref = Vec::with_capacity(b * h * t * d);
        for (bi, &p) in pos_starts.iter().enumerate() {
            let xb = x.narrow(0, bi, 1).unwrap().contiguous().unwrap();
            let (cos_1, sin_1) = layer.build_rope_cos_sin(p as usize, t, &dev).unwrap();
            let yb = layer
                .apply_interleaved_rope(&xb, &cos_1, &sin_1)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            y_ref.extend_from_slice(&yb);
        }
        let diff_3d = max_abs_diff(&y_rope_i, &y_ref);
        assert!(diff_3d < 1e-6, "rope_i 3D mismatch: max_abs_diff={diff_3d}");

        // Shared 2D cos/sin: [t, d/2]
        let pos_same = [11.0f32; 3];
        let (cos_2d, sin_2d, _) = tr
            .build_stage_rope_and_mask(&pos_same, t, 0, &left_pads, &dev)
            .unwrap();
        assert_eq!(cos_2d.dims(), &[t, d / 2]);
        let y_rope_i_2d = candle_nn::rotary_emb::rope_i(&x, &cos_2d, &sin_2d)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let (cos_1, sin_1) = layer.build_rope_cos_sin(11, t, &dev).unwrap();
        let y_ref_2d = layer
            .apply_interleaved_rope(&x, &cos_1, &sin_1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let diff_2d = max_abs_diff(&y_rope_i_2d, &y_ref_2d);
        assert!(diff_2d < 1e-6, "rope_i 2D mismatch: max_abs_diff={diff_2d}");
    }

    #[test]
    fn test_moss_decode_codes_batch_windowed_parity() {
        let dev = Device::Cpu;
        let codec = make_synthetic_moss_codec(&dev);
        assert!(codec.is_decoder_strictly_causal());

        let lens = [7usize, 21, 16]; // crosses MOSS_BATCH_CHUNK_FRAMES = 16
        let batch: Vec<Vec<Vec<i64>>> = lens
            .iter()
            .enumerate()
            .map(|(i, &l)| make_synthetic_codes(l, 4, 32, i + 1))
            .collect();

        let ref_wavs: Vec<Vec<f32>> = batch
            .iter()
            .map(|seq| codec.decode_full(seq).unwrap())
            .collect();

        let bat_wavs = codec.decode_codes_batch(&batch).unwrap();
        assert_eq!(bat_wavs.len(), 3);
        for (i, (got, exp)) in bat_wavs.iter().zip(ref_wavs.iter()).enumerate() {
            assert_eq!(got.len(), lens[i] * codec.downsample_rate);
            let d = max_abs_diff(got, exp);
            assert!(d < 1e-4, "decode_codes_batch row {i} diff={d}");
        }

        let refs: Vec<&[Vec<i64>]> = batch.iter().map(|s| s.as_slice()).collect();
        let codes_gpu = pack_codes_u32(&refs, 21, 4, &dev);
        let gpu_wavs = codec.decode_codes_batch_gpu(&codes_gpu, &lens).unwrap();
        assert_eq!(gpu_wavs.len(), 3);
        for (i, (got, exp)) in gpu_wavs.iter().zip(ref_wavs.iter()).enumerate() {
            let d = max_abs_diff(got, exp);
            assert!(d < 1e-4, "decode_codes_batch_gpu row {i} diff={d}");
        }
    }

    #[test]
    fn test_moss_decode_step_batch_heterogeneous_join_leave_parity() {
        let dev = Device::Cpu;
        let codec = make_synthetic_moss_codec(&dev);
        let mut pool = MossBatchedStreamPool::new(&codec, 4).unwrap();

        // Stream A on slot 0 (14 frames total: 4, 2, 4, 1, 3)
        // Stream B on slot 2 (13 frames total: joins at step 2 with leadin 2, then 4, 4, 3)
        // Stream C reuses slot 0 after reset_slot(0) (6 frames: 2, 4)
        let seq_a = make_synthetic_codes(14, 4, 32, 10);
        let seq_b = make_synthetic_codes(13, 4, 32, 20);
        let seq_c = make_synthetic_codes(6, 4, 32, 30);

        let mut ref_a = codec.new_decode_session();
        let mut ref_b = codec.new_decode_session();
        let mut ref_c = codec.new_decode_session();

        // Step 1: Slot 0 starts at t = 0 with k_A = 4
        let out1 = codec
            .decode_step_batch(&mut pool, &[0], &[&seq_a[0..4]])
            .unwrap();
        let exp_a1 = codec.decode_step(&mut ref_a, &seq_a[0..4]).unwrap();
        assert!(max_abs_diff(&out1[0], &exp_a1) < 1e-4);

        // Step 2: Slot 2 joins with leadin = 2 while Slot 0 steps k_A = 2 (off-phase!)
        pool.reset_slot(2);
        let out2 = codec
            .decode_step_batch(&mut pool, &[0, 2], &[&seq_a[4..6], &seq_b[0..2]])
            .unwrap();
        let exp_a2 = codec.decode_step(&mut ref_a, &seq_a[4..6]).unwrap();
        let exp_b1 = codec.decode_step(&mut ref_b, &seq_b[0..2]).unwrap();
        assert!(max_abs_diff(&out2[0], &exp_a2) < 1e-4);
        assert!(max_abs_diff(&out2[1], &exp_b1) < 1e-4);

        // Step 3: Both step k_A = 4, k_B = 4 (triggers rolling eviction across stages)
        let out3 = codec
            .decode_step_batch(&mut pool, &[0, 2], &[&seq_a[6..10], &seq_b[2..6]])
            .unwrap();
        let exp_a3 = codec.decode_step(&mut ref_a, &seq_a[6..10]).unwrap();
        let exp_b2 = codec.decode_step(&mut ref_b, &seq_b[2..6]).unwrap();
        assert!(max_abs_diff(&out3[0], &exp_a3) < 1e-4);
        assert!(max_abs_diff(&out3[1], &exp_b2) < 1e-4);

        // Step 4: Slot 0 finishes with r = 1 while Slot 2 steps k_B = 4
        let out4 = codec
            .decode_step_batch(&mut pool, &[0, 2], &[&seq_a[10..11], &seq_b[6..10]])
            .unwrap();
        let exp_a4 = codec.decode_step(&mut ref_a, &seq_a[10..11]).unwrap();
        let exp_b3 = codec.decode_step(&mut ref_b, &seq_b[6..10]).unwrap();
        assert_eq!(out4[0].len(), codec.downsample_rate);
        assert_eq!(out4[1].len(), 4 * codec.downsample_rate);
        assert!(max_abs_diff(&out4[0], &exp_a4) < 1e-4);
        assert!(max_abs_diff(&out4[1], &exp_b3) < 1e-4);

        // Step 5: Verify NO state pollution after partial commit (slot 0 offset advanced by t_A=1, not t_max=4)
        let out5 = codec
            .decode_step_batch(&mut pool, &[0, 2], &[&seq_a[11..14], &seq_b[10..13]])
            .unwrap();
        let exp_a5 = codec.decode_step(&mut ref_a, &seq_a[11..14]).unwrap();
        let exp_b4 = codec.decode_step(&mut ref_b, &seq_b[10..13]).unwrap();
        assert!(max_abs_diff(&out5[0], &exp_a5) < 1e-4);
        assert!(max_abs_diff(&out5[1], &exp_b4) < 1e-4);

        // Step 6: Reset slot 0 and verify GPU-resident decode_step_batch_gpu path (M=1, k=2 then k=4)
        pool.reset_slot(0);
        let c_step1 = pack_codes_u32(&[&seq_c[0..2]], 2, 4, &dev);
        let out_c1 = codec
            .decode_step_batch_gpu(&mut pool, &[0], &c_step1, &[2])
            .unwrap();
        let exp_c1 = codec.decode_step(&mut ref_c, &seq_c[0..2]).unwrap();
        assert!(max_abs_diff(&out_c1[0], &exp_c1) < 1e-4);

        let c_step2 = pack_codes_u32(&[&seq_c[2..6]], 4, 4, &dev);
        let out_c2 = codec
            .decode_step_batch_gpu(&mut pool, &[0], &c_step2, &[4])
            .unwrap();
        let exp_c2 = codec.decode_step(&mut ref_c, &seq_c[2..6]).unwrap();
        assert!(max_abs_diff(&out_c2[0], &exp_c2) < 1e-4);

        // Confirm valid_len capped at context - 1 on slot 2 after rolling eviction
        for (stage_idx, stage) in codec.decoder.iter().enumerate() {
            if let MossStage::Transformer(tr) = stage {
                let max_keep = tr.context.saturating_sub(1);
                for layer_cache in &pool.sessions[2][stage_idx] {
                    assert!(layer_cache.valid_len <= max_keep);
                    assert_eq!(layer_cache.valid_len, max_keep);
                }
            }
        }
    }
}
