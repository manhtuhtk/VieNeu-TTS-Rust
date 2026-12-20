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
}

struct MossProjectedTransformer {
    input_proj: Option<CandleLinear>,
    output_proj: Option<CandleLinear>,
    layers: Vec<MossTransformerLayer>,
}

impl MossProjectedTransformer {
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
        Ok(Self {
            input_proj,
            output_proj,
            layers,
        })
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
}
