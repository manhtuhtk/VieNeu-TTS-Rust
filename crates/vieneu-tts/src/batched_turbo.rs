//! Device-resident batched VieNeu-TTS v3-Turbo runner (semantic prefill + fused KV-scatter
//! autoregressive frame decode + 3-tier RVQ sampling + repetition ring + CUDA Graph capture).
//!
//! Designed to execute identically across CPU (`F32`), CUDA (`BF16`), and Metal (`F16`) with:
//! - Left-padded batched prefill and up-to-4x candidate prompt deduplication
//! - Zero `repeat_kv`, zero `Tensor::cumsum`, zero `Tensor::rand`, zero host-scalar uploads,
//!   and zero D2H copies inside `step_once_bucket` (100% CUDA Graph safe)
//! - Exact parity with `engine.rs` (`speaker_anchor`, `embed_rows_with_style`,
//!   `channel_sampling_params`, `RepetitionHistory`, `sample_logits`, and `eos_speech` check
//!   via `slot0 -> text_head`).

use candle_core::{DType, Device, Tensor};
use rand::{Rng, rngs::StdRng};
use std::collections::HashMap;

use crate::candle_v3_turbo::CandleV3Turbo;
use crate::cuda_graph_runner::CudaGraphCache;

pub const GPU_RAND_RING_LEN: usize = 64;
pub const GPU_MAX_REP_WINDOW: usize = 256;
pub const DEFAULT_BATCH_BUCKETS: &[usize] = &[1, 2, 4, 8, 16, 32, 64];

/// Returns the smallest bucket in `DEFAULT_BATCH_BUCKETS` that satisfies `n <= bucket <= b_max`,
/// or `b_max` when `n` exceeds the largest bucket `<= b_max`.
pub fn next_batch_bucket(n: usize, b_max: usize) -> usize {
    if b_max == 0 {
        return 0;
    }
    let clamped = n.max(1).min(b_max);
    for &bucket in DEFAULT_BATCH_BUCKETS {
        if bucket >= clamped && bucket <= b_max {
            return bucket;
        }
    }
    b_max
}

#[inline]
fn tier_for_channel(ch: usize) -> usize {
    match ch {
        0 => 0,
        1..=3 => 1,
        _ => 2,
    }
}

#[inline]
fn tier_k_cap(tier: usize) -> usize {
    match tier {
        0 => 20,
        1 => 12,
        _ => 6,
    }
}

fn to_model_dtype(t: Tensor, dtype: DType) -> candle_core::Result<Tensor> {
    if t.dtype() != dtype {
        t.to_dtype(dtype)
    } else {
        Ok(t)
    }
}

fn map_err<T>(r: candle_core::Result<T>, ctx: &str) -> Result<T, String> {
    r.map_err(|e| format!("{ctx}: {e}"))
}

// ============================================================================
// 1. Device-Resident Tied Embeddings & Speaker Projection Heads
// ============================================================================

pub struct BuiltPrompts {
    pub embeds: Tensor,       // [B, T_max, H] in model dtype
    pub pos_u32: Tensor,      // [B, T_max] U32
    pub attn_bias_5d: Tensor, // [B, 1, 1, T_max, T_max] in model dtype
    pub pads: Vec<usize>,
    pub lens: Vec<usize>,
    pub t_max: usize,
}

pub struct DeviceTurboHeads {
    pub text_emb: Tensor,          // [V_t, H] in dtype
    pub text_head_t: Tensor,       // [H, V_t] view
    pub audio_emb_flat: Tensor,    // [n_vq * V_a, H] in dtype, contiguous
    pub audio_heads_t: Vec<Tensor>, // n_vq views [H, V_a]
    pub sgs_emb: Tensor,           // [1, 1, H] in dtype
    pub style_basis_f32: Tensor,   // [style_ids.len(), H] F32
    pub style_norms_f32: Tensor,   // [style_ids.len(), 1] F32
    pub code_ch_offsets: Tensor,   // [1, n_vq] U32
    pub xvec_w: Option<Tensor>,    // [H, xvec_in_dim] F32
    pub xvec_b: Option<Tensor>,    // [H] F32
    pub xvec_ln_w: Option<Tensor>, // [H] F32
    pub xvec_ln_b: Option<Tensor>, // [H] F32
    pub xvec_ln_eps: f32,
    pub xvec_in_dim: usize,
    pub style_ids: Vec<usize>,
    pub n_vq: usize,
    pub audio_vocab: usize,
    pub text_vocab: usize,
    pub hidden: usize,
    pub dtype: DType,
    pub device: Device,
    // Host copies of xvec weights for exact f64 LayerNorm anchor projection before prefill
    xvec_w_f32: Option<Vec<f32>>,
    xvec_b_f32: Option<Vec<f32>>,
    xvec_ln_w_f32: Option<Vec<f32>>,
    xvec_ln_b_f32: Option<Vec<f32>>,
}

impl DeviceTurboHeads {
    #[allow(clippy::too_many_arguments)]
    pub fn from_host_weights(
        text_emb: &[f32],
        audio_emb: &[f32],
        text_vocab: usize,
        audio_vocab: usize,
        n_vq: usize,
        hidden: usize,
        sgs_id: usize,
        style_ids: &[usize],
        xvec_w: Option<&[f32]>,
        xvec_b: Option<&[f32]>,
        xvec_ln_w: Option<&[f32]>,
        xvec_ln_b: Option<&[f32]>,
        xvec_ln_eps: f32,
        xvec_in_dim: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, String> {
        if text_vocab == 0 || audio_vocab == 0 || n_vq == 0 || hidden == 0 {
            return Err("DeviceTurboHeads: kích thước embedding không hợp lệ.".to_string());
        }
        if text_emb.len() < text_vocab * hidden {
            return Err(format!(
                "DeviceTurboHeads: text_emb quá ngắn ({} < {}).",
                text_emb.len(),
                text_vocab * hidden
            ));
        }
        if audio_emb.len() < n_vq * audio_vocab * hidden {
            return Err(format!(
                "DeviceTurboHeads: audio_emb quá ngắn ({} < {}).",
                audio_emb.len(),
                n_vq * audio_vocab * hidden
            ));
        }

        let text_emb_t = map_err(
            Tensor::from_slice(&text_emb[..text_vocab * hidden], (text_vocab, hidden), device)
                .and_then(|t| to_model_dtype(t, dtype))
                .and_then(|t| t.contiguous()),
            "DeviceTurboHeads text_emb",
        )?;
        let text_head_t = map_err(text_emb_t.t(), "DeviceTurboHeads text_head_t")?;

        let audio_emb_flat = map_err(
            Tensor::from_slice(
                &audio_emb[..n_vq * audio_vocab * hidden],
                (n_vq * audio_vocab, hidden),
                device,
            )
            .and_then(|t| to_model_dtype(t, dtype))
            .and_then(|t| t.contiguous()),
            "DeviceTurboHeads audio_emb_flat",
        )?;
        let mut audio_heads_t = Vec::with_capacity(n_vq);
        for ch in 0..n_vq {
            let ht = map_err(
                audio_emb_flat
                    .narrow(0, ch * audio_vocab, audio_vocab)
                    .and_then(|t| t.t()),
                "DeviceTurboHeads audio_heads_t",
            )?;
            audio_heads_t.push(ht);
        }

        let sgs_clamped = sgs_id.min(text_vocab - 1);
        let sgs_emb = map_err(
            text_emb_t
                .narrow(0, sgs_clamped, 1)
                .and_then(|t| t.unsqueeze(0))
                .and_then(|t| t.contiguous()),
            "DeviceTurboHeads sgs_emb",
        )?;

        let n_styles = style_ids.len();
        let mut basis_vec = Vec::with_capacity(n_styles * hidden);
        let mut norms_vec = Vec::with_capacity(n_styles);
        for &sid in style_ids {
            let idx = sid.min(text_vocab - 1);
            let row = &text_emb[idx * hidden..(idx + 1) * hidden];
            basis_vec.extend_from_slice(row);
            let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
            norms_vec.push(norm);
        }
        let style_basis_f32 = if n_styles > 0 {
            map_err(
                Tensor::from_vec(basis_vec, (n_styles, hidden), device),
                "DeviceTurboHeads style_basis_f32",
            )?
        } else {
            map_err(
                Tensor::zeros((0, hidden), DType::F32, device),
                "DeviceTurboHeads empty style_basis_f32",
            )?
        };
        let style_norms_f32 = if n_styles > 0 {
            map_err(
                Tensor::from_vec(norms_vec, (n_styles, 1), device),
                "DeviceTurboHeads style_norms_f32",
            )?
        } else {
            map_err(
                Tensor::zeros((0, 1), DType::F32, device),
                "DeviceTurboHeads empty style_norms_f32",
            )?
        };

        let offsets: Vec<u32> = (0..n_vq).map(|ch| (ch * audio_vocab) as u32).collect();
        let code_ch_offsets = map_err(
            Tensor::from_vec(offsets, (1, n_vq), device),
            "DeviceTurboHeads code_ch_offsets",
        )?;

        let (xw_t, xvec_w_f32) = match xvec_w {
            Some(s) if xvec_in_dim > 0 && s.len() >= hidden * xvec_in_dim => {
                let v = s[..hidden * xvec_in_dim].to_vec();
                let t = map_err(
                    Tensor::from_slice(&v, (hidden, xvec_in_dim), device),
                    "DeviceTurboHeads xvec_w",
                )?;
                (Some(t), Some(v))
            }
            _ => (None, None),
        };
        let (xb_t, xvec_b_f32) = match xvec_b {
            Some(s) if s.len() >= hidden => {
                let v = s[..hidden].to_vec();
                let t = map_err(Tensor::from_slice(&v, hidden, device), "DeviceTurboHeads xvec_b")?;
                (Some(t), Some(v))
            }
            _ => (None, None),
        };
        let (lnw_t, xvec_ln_w_f32) = match xvec_ln_w {
            Some(s) if s.len() >= hidden => {
                let v = s[..hidden].to_vec();
                let t = map_err(
                    Tensor::from_slice(&v, hidden, device),
                    "DeviceTurboHeads xvec_ln_w",
                )?;
                (Some(t), Some(v))
            }
            _ => (None, None),
        };
        let (lnb_t, xvec_ln_b_f32) = match xvec_ln_b {
            Some(s) if s.len() >= hidden => {
                let v = s[..hidden].to_vec();
                let t = map_err(
                    Tensor::from_slice(&v, hidden, device),
                    "DeviceTurboHeads xvec_ln_b",
                )?;
                (Some(t), Some(v))
            }
            _ => (None, None),
        };

        Ok(Self {
            text_emb: text_emb_t,
            text_head_t,
            audio_emb_flat,
            audio_heads_t,
            sgs_emb,
            style_basis_f32,
            style_norms_f32,
            code_ch_offsets,
            xvec_w: xw_t,
            xvec_b: xb_t,
            xvec_ln_w: lnw_t,
            xvec_ln_b: lnb_t,
            xvec_ln_eps,
            xvec_in_dim,
            style_ids: style_ids.to_vec(),
            n_vq,
            audio_vocab,
            text_vocab,
            hidden,
            dtype,
            device: device.clone(),
            xvec_w_f32,
            xvec_b_f32,
            xvec_ln_w_f32,
            xvec_ln_b_f32,
        })
    }

    /// Projects an optional speaker embedding to a `[1, 1, H]` anchor tensor in `self.dtype`,
    /// matching `engine.rs::speaker_anchor` (`Linear + LayerNorm` with `f64` mean/variance).
    /// Returns zeros when `speaker_emb_opt` is `None`, zero, mismatched, or `xvec` is absent.
    pub fn project_speaker_anchor(&self, speaker_emb_opt: Option<&[f32]>) -> Result<Tensor, String> {
        let zeros = || {
            map_err(
                Tensor::zeros((1, 1, self.hidden), self.dtype, &self.device),
                "project_speaker_anchor zeros",
            )
        };
        let Some(speaker_emb) = speaker_emb_opt else {
            return zeros();
        };
        let (Some(xw), Some(xb), Some(ln_w), Some(ln_b)) = (
            self.xvec_w_f32.as_deref(),
            self.xvec_b_f32.as_deref(),
            self.xvec_ln_w_f32.as_deref(),
            self.xvec_ln_b_f32.as_deref(),
        ) else {
            return zeros();
        };
        if speaker_emb.len() != self.xvec_in_dim || !speaker_emb.iter().any(|&v| v != 0.0) {
            return zeros();
        }
        let h = self.hidden;
        let d = self.xvec_in_dim;
        let mut proj = vec![0.0f32; h];
        for i in 0..h {
            let row = &xw[i * d..(i + 1) * d];
            let mut sum = xb[i];
            for j in 0..d {
                sum += speaker_emb[j] * row[j];
            }
            proj[i] = sum;
        }
        let mean: f64 = proj.iter().map(|&v| v as f64).sum::<f64>() / (h as f64);
        let var: f64 = proj
            .iter()
            .map(|&v| {
                let diff = (v as f64) - mean;
                diff * diff
            })
            .sum::<f64>()
            / (h as f64);
        let inv_std = 1.0 / (var + self.xvec_ln_eps as f64).sqrt();
        let mut anchor = Vec::with_capacity(h);
        for i in 0..h {
            let normed = (((proj[i] as f64) - mean) * inv_std) as f32;
            anchor.push(normed * ln_w[i] + ln_b[i]);
        }
        map_err(
            Tensor::from_vec(anchor, (1, 1, h), &self.device)
                .and_then(|t| to_model_dtype(t, self.dtype))
                .and_then(|t| t.contiguous()),
            "project_speaker_anchor upload",
        )
    }

    /// Builds left-padded prompt embeddings `[B, T_max, H]`, per-row RoPE positions `[B, T_max]`,
    /// and 5D causal+padding attention bias `[B, 1, 1, T_max, T_max]`.
    ///
    /// Note: spherical-L2 `style_weights` blending (`[1.0, 0.0, 0.0]` reproduces `style_ids[0]`)
    /// is scattered onto `text_out` at each row's `col = pad_b` (`ti == 0`) **before** adding
    /// `audio_sum + anchors_b1h * real_mask`, matching `engine.rs::embed_rows_with_style`.
    pub fn build_left_padded_prompts(
        &self,
        rows_list: &[&[Vec<i64>]],
        anchors_b1h: &Tensor,
        style_weights: &[[f32; 3]],
        audio_pad_id: i64,
        max_pos: usize,
    ) -> Result<BuiltPrompts, String> {
        let b = rows_list.len();
        if b == 0 {
            return Err("build_left_padded_prompts: danh sách prompt rỗng.".to_string());
        }
        if style_weights.len() != b {
            return Err("build_left_padded_prompts: style_weights len != batch.".to_string());
        }
        let anc_b = map_err(anchors_b1h.dim(0), "build_left_padded_prompts anchor dim(0)")?;
        if anc_b != b {
            return Err(format!(
                "build_left_padded_prompts: anchors dim(0)={anc_b} != batch={b}."
            ));
        }

        let lens: Vec<usize> = rows_list.iter().map(|r| r.len()).collect();
        let t_max = *lens.iter().max().unwrap_or(&0);
        if t_max == 0 {
            return Err("build_left_padded_prompts: prompt có độ dài 0.".to_string());
        }
        if t_max > max_pos {
            return Err(format!(
                "build_left_padded_prompts: t_max={t_max} vượt max_pos={max_pos}."
            ));
        }
        let pads: Vec<usize> = lens.iter().map(|&l| t_max - l).collect();
        let max_pos_idx = max_pos.saturating_sub(1);

        let mut text_ids = vec![u32::MAX; b * t_max];
        let mut audio_ids = vec![u32::MAX; b * t_max * self.n_vq];
        let mut real_mask = vec![0.0f32; b * t_max];
        let mut pos_vals = vec![0u32; b * t_max];
        let mut bias_vals = vec![f32::NEG_INFINITY; b * t_max * t_max];

        let max_tid = (self.text_vocab - 1) as i64;
        let va_i64 = self.audio_vocab as i64;

        for (bi, rows) in rows_list.iter().enumerate() {
            let pad_b = pads[bi];
            for col in 0..t_max {
                let flat_bt = bi * t_max + col;
                if col >= pad_b {
                    let row = &rows[col - pad_b];
                    let tid = row.first().copied().unwrap_or(0).max(0).min(max_tid) as u32;
                    text_ids[flat_bt] = tid;
                    for ch in 0..self.n_vq {
                        let code = row.get(ch + 1).copied().unwrap_or(audio_pad_id);
                        if code != audio_pad_id && code >= 0 && code < va_i64 {
                            audio_ids[flat_bt * self.n_vq + ch] =
                                (ch * self.audio_vocab + code as usize) as u32;
                        }
                    }
                    real_mask[flat_bt] = 1.0;
                    pos_vals[flat_bt] = (col - pad_b).min(max_pos_idx) as u32;
                }
            }
            let row_base = bi * t_max * t_max;
            for q in 0..t_max {
                let qb = row_base + q * t_max;
                if q < pad_b {
                    // Unmask self-diagonal so left-pad softmax stays finite (no NaNs).
                    bias_vals[qb + q] = 0.0;
                } else {
                    for k in pad_b..=q {
                        bias_vals[qb + k] = 0.0;
                    }
                }
            }
        }

        let text_ids_t = map_err(
            Tensor::from_vec(text_ids, b * t_max, &self.device),
            "build_left_padded_prompts text_ids",
        )?;
        let text_out = map_err(
            self.text_emb
                .index_select(&text_ids_t, 0)
                .and_then(|t| t.reshape((b, t_max, self.hidden)))
                .and_then(|t| t.contiguous()),
            "build_left_padded_prompts text_out",
        )?;

        if self.style_ids.len() == 3 {
            let w_flat: Vec<f32> = style_weights.iter().flat_map(|w| w.iter().copied()).collect();
            let w_f32 = map_err(
                Tensor::from_vec(w_flat, (b, 3), &self.device),
                "build_left_padded_prompts style_weights",
            )?;
            let eps_b1 = map_err(
                Tensor::from_vec(vec![1e-6f32; b], (b, 1), &self.device),
                "build_left_padded_prompts eps_b1",
            )?;
            let ones_b1 = map_err(
                Tensor::ones((b, 1), DType::F32, &self.device),
                "build_left_padded_prompts ones_b1",
            )?;
            let styled_b1h = map_err(
                (|| -> candle_core::Result<Tensor> {
                    let target_norm = w_f32.matmul(&self.style_norms_f32)?; // [B, 1]
                    let blended = w_f32.matmul(&self.style_basis_f32)?; // [B, H]
                    let cur_norm = blended.sqr()?.sum_keepdim(1)?.sqrt()?; // [B, 1]
                    let valid = cur_norm
                        .gt(&eps_b1)?
                        .to_dtype(DType::F32)?
                        .mul(&target_norm.gt(&eps_b1)?.to_dtype(DType::F32)?)?;
                    let safe_cur = cur_norm.maximum(&eps_b1)?;
                    let scale = valid
                        .mul(&target_norm.div(&safe_cur)?)?
                        .add(&ones_b1.sub(&valid)?)?;
                    to_model_dtype(blended.broadcast_mul(&scale)?, self.dtype)?
                        .unsqueeze(1)?
                        .contiguous()
                })(),
                "build_left_padded_prompts spherical style blend",
            )?;
            let pad_idx = map_err(
                Tensor::from_vec(pads.iter().map(|&p| p as u32).collect(), (b, 1, 1), &self.device)
                    .and_then(|t| t.broadcast_as((b, 1, self.hidden)))
                    .and_then(|t| t.contiguous()),
                "build_left_padded_prompts pad_idx",
            )?;
            map_err(
                text_out.scatter_set(&pad_idx, &styled_b1h, 1),
                "build_left_padded_prompts style scatter_set",
            )?;
        }

        let audio_ids_t = map_err(
            Tensor::from_vec(audio_ids, b * t_max * self.n_vq, &self.device),
            "build_left_padded_prompts audio_ids",
        )?;
        let audio_sum = map_err(
            self.audio_emb_flat
                .index_select(&audio_ids_t, 0)
                .and_then(|t| t.reshape((b, t_max, self.n_vq, self.hidden)))
                .and_then(|t| t.sum(2)),
            "build_left_padded_prompts audio_sum",
        )?;
        let real_mask_t = map_err(
            Tensor::from_vec(real_mask, (b, t_max, 1), &self.device)
                .and_then(|t| to_model_dtype(t, self.dtype)),
            "build_left_padded_prompts real_mask",
        )?;
        let masked_anchor = map_err(
            anchors_b1h.broadcast_mul(&real_mask_t),
            "build_left_padded_prompts masked_anchor",
        )?;
        let embeds = map_err(
            text_out
                .add(&audio_sum)
                .and_then(|t| t.add(&masked_anchor))
                .and_then(|t| t.contiguous()),
            "build_left_padded_prompts embeds",
        )?;
        let pos_u32 = map_err(
            Tensor::from_vec(pos_vals, (b, t_max), &self.device).and_then(|t| t.contiguous()),
            "build_left_padded_prompts pos_u32",
        )?;
        let attn_bias_5d = map_err(
            Tensor::from_vec(bias_vals, (b, 1, 1, t_max, t_max), &self.device)
                .and_then(|t| to_model_dtype(t, self.dtype))
                .and_then(|t| t.contiguous()),
            "build_left_padded_prompts attn_bias_5d",
        )?;

        Ok(BuiltPrompts {
            embeds,
            pos_u32,
            attn_bias_5d,
            pads,
            lens,
            t_max,
        })
    }
}

// ============================================================================
// 2. Per-Row 3-Tier Sampling Schedule & Device Repetition Ring
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct BatchedRowSampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub min_frames: usize,
    pub max_frames: usize,
}

impl BatchedRowSampling {
    /// Exact mirror of `engine.rs::channel_sampling_params`.
    pub fn compute_channel_params(&self, ch: usize) -> (f32, usize, f32, f32) {
        if self.temperature <= 0.0 {
            let rep = if ch == 0 {
                self.repetition_penalty
            } else {
                1.0
            };
            return (0.0, self.top_k, self.top_p, rep);
        }
        match ch {
            0 => {
                let t = (self.temperature * 0.90).clamp(0.05, 1.35);
                let k = if self.top_k > 0 {
                    self.top_k.min(20)
                } else {
                    20
                };
                let p = self.top_p.min(0.92);
                (t, k, p, self.repetition_penalty)
            }
            1..=3 => {
                let t = (self.temperature * 0.68).clamp(0.05, 1.0);
                let k = if self.top_k > 0 {
                    self.top_k.min(12)
                } else {
                    12
                };
                let p = self.top_p.min(0.90);
                (t, k, p, 1.0)
            }
            _ => {
                let t = (self.temperature * 0.38).clamp(0.05, 0.75);
                let k = if self.top_k > 0 {
                    self.top_k.min(6)
                } else {
                    6
                };
                let p = self.top_p.min(0.85);
                (t, k, p, 1.0)
            }
        }
    }
}

pub struct GpuRepHistory {
    pub counts: Tensor,  // [b_max, V_a] F32
    pub ring: Tensor,    // [b_max, max_win] U32
    pub step: Tensor,    // [b_max, 1] U32
    pub rep_win: Tensor, // [b_max, 1] U32 (0 = unbounded, else 1..=max_win)
    pub rep_pen: Tensor, // [b_max, 1] F32
    pub max_win: usize,
    audio_vocab: usize,
    device: Device,
}

impl GpuRepHistory {
    pub fn new(b_max: usize, audio_vocab: usize, max_win: usize, device: &Device) -> Result<Self, String> {
        let max_win = max_win.max(1);
        Ok(Self {
            counts: map_err(
                Tensor::zeros((b_max, audio_vocab), DType::F32, device),
                "GpuRepHistory counts",
            )?,
            ring: map_err(
                Tensor::zeros((b_max, max_win), DType::U32, device),
                "GpuRepHistory ring",
            )?,
            step: map_err(
                Tensor::zeros((b_max, 1), DType::U32, device),
                "GpuRepHistory step",
            )?,
            rep_win: map_err(
                Tensor::zeros((b_max, 1), DType::U32, device),
                "GpuRepHistory rep_win",
            )?,
            rep_pen: map_err(
                Tensor::ones((b_max, 1), DType::F32, device),
                "GpuRepHistory rep_pen",
            )?,
            max_win,
            audio_vocab,
            device: device.clone(),
        })
    }

    pub fn reset_rows(
        &self,
        start_row: usize,
        count: usize,
        wins: &[u32],
        pens: &[f32],
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        if wins.len() != count || pens.len() != count {
            return Err("GpuRepHistory::reset_rows: độ dài wins/pens không khớp count.".to_string());
        }
        let z_counts = map_err(
            Tensor::zeros((count, self.audio_vocab), DType::F32, &self.device),
            "GpuRepHistory reset z_counts",
        )?;
        let z_ring = map_err(
            Tensor::zeros((count, self.max_win), DType::U32, &self.device),
            "GpuRepHistory reset z_ring",
        )?;
        let z_step = map_err(
            Tensor::zeros((count, 1), DType::U32, &self.device),
            "GpuRepHistory reset z_step",
        )?;
        let clamped_wins: Vec<u32> = wins.iter().map(|&w| w.min(self.max_win as u32)).collect();
        let w_t = map_err(
            Tensor::from_vec(clamped_wins, (count, 1), &self.device),
            "GpuRepHistory reset rep_win",
        )?;
        let p_t = map_err(
            Tensor::from_slice(pens, (count, 1), &self.device),
            "GpuRepHistory reset rep_pen",
        )?;

        map_err(self.counts.slice_set(&z_counts, 0, start_row), "reset counts")?;
        map_err(self.ring.slice_set(&z_ring, 0, start_row), "reset ring")?;
        map_err(self.step.slice_set(&z_step, 0, start_row), "reset step")?;
        map_err(self.rep_win.slice_set(&w_t, 0, start_row), "reset rep_win")?;
        map_err(self.rep_pen.slice_set(&p_t, 0, start_row), "reset rep_pen")?;
        Ok(())
    }

    /// Applies repetition penalty to `[b_bucket, V_a]` `F32` logits (positive `/ pen`,
    /// negative `* pen`, matching `engine.rs::sample_logits`). Zero host uploads.
    pub fn apply(
        &self,
        logits_f32: &Tensor,
        b_bucket: usize,
        bc: &BucketConstants,
    ) -> candle_core::Result<Tensor> {
        let counts_b = self.counts.narrow(0, 0, b_bucket)?;
        let pen_b = self.rep_pen.narrow(0, 0, b_bucket)?;
        let seen = counts_b.broadcast_gt(&bc.zeros_b1_f32)?;
        let pen_active = pen_b
            .sub(&bc.ones_b1_f32)?
            .abs()?
            .gt(&bc.eps_1e6_b1_f32)?;
        let do_pen = seen.mul(&pen_active.broadcast_as(logits_f32.shape())?)?;
        let is_neg = logits_f32.broadcast_lt(&bc.zeros_b1_f32)?;
        let safe_pen = pen_b.maximum(&bc.eps_1e6_b1_f32)?;
        let pen_neg = logits_f32.broadcast_mul(&pen_b)?;
        let pen_pos = logits_f32.broadcast_div(&safe_pen)?;
        let penalized = is_neg.where_cond(&pen_neg, &pen_pos)?;
        do_pen.where_cond(&penalized, logits_f32)
    }

    /// Updates repetition ring & counts in place using `U32` sentinel `u32::MAX` to skip
    /// inactive rows or non-evicting steps (zero host uploads, CUDA Graph safe).
    pub fn update(
        &self,
        code0_b1_u32: &Tensor,
        active_b1_u8: &Tensor,
        b_bucket: usize,
        bc: &BucketConstants,
    ) -> candle_core::Result<()> {
        let counts_b = self.counts.narrow(0, 0, b_bucket)?;
        let ring_b = self.ring.narrow(0, 0, b_bucket)?;
        let step_b = self.step.narrow(0, 0, b_bucket)?;
        let rep_win_b = self.rep_win.narrow(0, 0, b_bucket)?;

        let eff_win = rep_win_b.maximum(&bc.ones_b1_u32)?;
        let slot = step_b.sub(&step_b.div(&eff_win)?.mul(&eff_win)?)?;
        let has_win = rep_win_b.gt(&bc.zeros_b1_u32)?;
        let evict = has_win.mul(&step_b.ge(&rep_win_b)?)?.mul(active_b1_u8)?;

        let old_code = ring_b.gather(&slot, 1)?;
        let evict_idx = evict.where_cond(&old_code, &bc.sentinel_b1_u32)?;
        counts_b.scatter_add_set(&evict_idx, &bc.neg_ones_b1_f32, 1)?;

        let add_idx = active_b1_u8.where_cond(code0_b1_u32, &bc.sentinel_b1_u32)?;
        counts_b.scatter_add_set(&add_idx, &bc.ones_b1_f32, 1)?;

        let ring_slot = active_b1_u8.where_cond(&slot, &bc.sentinel_b1_u32)?;
        ring_b.scatter_set(&ring_slot, code0_b1_u32, 1)?;

        let next_step = step_b.add(&active_b1_u8.to_dtype(DType::U32)?)?;
        step_b.slice_set(&next_step, 0, 0)?;
        Ok(())
    }
}

struct TierSamplerConst {
    k_eff: usize,
    col_idx: Tensor,     // [1, k_eff] U32
    triu_strict: Tensor, // [k_eff, k_eff] F32 (row < col)
    triu_incl: Tensor,   // [k_eff, k_eff] F32 (row <= col)
}

/// Preallocated matrix-prefix-sum constants for the 3 RVQ sampling tiers (`[20, 12, 6]`),
/// replacing `Tensor::cumsum` completely across CPU, CUDA, and Metal.
pub struct RvqSamplerConstants {
    tiers: [TierSamplerConst; 3],
}

impl RvqSamplerConstants {
    pub fn new(audio_vocab: usize, device: &Device) -> Result<Self, String> {
        let build = |tier: usize| -> Result<TierSamplerConst, String> {
            let k_eff = tier_k_cap(tier).min(audio_vocab).max(1);
            let cols: Vec<u32> = (0..k_eff).map(|i| i as u32).collect();
            let col_idx = map_err(
                Tensor::from_vec(cols, (1, k_eff), device),
                "RvqSamplerConstants col_idx",
            )?;
            let mut strict = vec![0.0f32; k_eff * k_eff];
            let mut incl = vec![0.0f32; k_eff * k_eff];
            for r in 0..k_eff {
                for c in 0..k_eff {
                    if r < c {
                        strict[r * k_eff + c] = 1.0;
                    }
                    if r <= c {
                        incl[r * k_eff + c] = 1.0;
                    }
                }
            }
            let triu_strict = map_err(
                Tensor::from_vec(strict, (k_eff, k_eff), device),
                "RvqSamplerConstants triu_strict",
            )?;
            let triu_incl = map_err(
                Tensor::from_vec(incl, (k_eff, k_eff), device),
                "RvqSamplerConstants triu_incl",
            )?;
            Ok(TierSamplerConst {
                k_eff,
                col_idx,
                triu_strict,
                triu_incl,
            })
        };
        Ok(Self {
            tiers: [build(0)?, build(1)?, build(2)?],
        })
    }

    #[inline]
    pub fn k_eff(&self, tier: usize) -> usize {
        self.tiers[tier.min(2)].k_eff
    }
}

/// Fixed-address device constants for a single batch bucket `b_bucket`, allocated strictly
/// outside CUDA Graph capture so `step_once_bucket` executes zero HtoD transfers.
pub struct BucketConstants {
    zeros_b_u8: Tensor,              // [B] U8
    ones_b_u32: Tensor,              // [B] U32
    eos_speech_b_u32: Tensor,        // [B] U32
    zeros_b1_u32: Tensor,            // [B, 1] U32
    ones_b1_u32: Tensor,             // [B, 1] U32
    sentinel_b1_u32: Tensor,         // [B, 1] U32 (u32::MAX)
    k_max_minus1_b1_u32: Tensor,     // [B, 1] U32
    max_pos_minus1_b1_u32: Tensor,   // [B, 1] U32
    code_cap_b1_u32: Tensor,         // [B, 1] U32
    r_len_b1_u32: Tensor,            // [B, 1] U32 (GPU_RAND_RING_LEN)
    zeros_b1_f32: Tensor,            // [B, 1] F32
    ones_b1_f32: Tensor,             // [B, 1] F32
    neg_ones_b1_f32: Tensor,         // [B, 1] F32
    eps_1e6_b1_f32: Tensor,          // [B, 1] F32
    eps_1e12_b1_f32: Tensor,         // [B, 1] F32
    zeros_b111_dtype: Tensor,        // [B, 1, 1, 1] model dtype
    audio_ch_offset_b1_u32: Vec<Tensor>, // n_vq x [B, 1] U32
    k_eff_b1_u32: [Tensor; 3],       // [B, 1] U32
    k_eff_minus1_b1_u32: [Tensor; 3], // [B, 1] U32
    neg_inf_bk_f32: [Tensor; 3],     // [B, k_eff] F32
    ones_bk_u8: [Tensor; 3],         // [B, k_eff] U8
}

impl BucketConstants {
    #[allow(clippy::too_many_arguments)]
    fn new(
        b: usize,
        n_vq: usize,
        audio_vocab: usize,
        eos_speech: u32,
        k_max: usize,
        max_pos: usize,
        code_cap: usize,
        sampler_consts: &RvqSamplerConstants,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, String> {
        let zeros_b_u8 = map_err(Tensor::zeros(b, DType::U8, device), "bc zeros_b_u8")?;
        let ones_b_u32 = map_err(Tensor::ones(b, DType::U32, device), "bc ones_b_u32")?;
        let eos_speech_b_u32 = map_err(
            Tensor::from_vec(vec![eos_speech; b], b, device),
            "bc eos_speech_b_u32",
        )?;
        let zeros_b1_u32 = map_err(Tensor::zeros((b, 1), DType::U32, device), "bc zeros_b1_u32")?;
        let ones_b1_u32 = map_err(Tensor::ones((b, 1), DType::U32, device), "bc ones_b1_u32")?;
        let sentinel_b1_u32 = map_err(
            Tensor::from_vec(vec![u32::MAX; b], (b, 1), device),
            "bc sentinel_b1_u32",
        )?;
        let k_max_minus1_b1_u32 = map_err(
            Tensor::from_vec(vec![k_max.saturating_sub(1) as u32; b], (b, 1), device),
            "bc k_max_minus1",
        )?;
        let max_pos_minus1_b1_u32 = map_err(
            Tensor::from_vec(vec![max_pos.saturating_sub(1) as u32; b], (b, 1), device),
            "bc max_pos_minus1",
        )?;
        let code_cap_b1_u32 = map_err(
            Tensor::from_vec(vec![code_cap.max(1) as u32; b], (b, 1), device),
            "bc code_cap",
        )?;
        let r_len_b1_u32 = map_err(
            Tensor::from_vec(vec![GPU_RAND_RING_LEN as u32; b], (b, 1), device),
            "bc r_len",
        )?;
        let zeros_b1_f32 = map_err(Tensor::zeros((b, 1), DType::F32, device), "bc zeros_b1_f32")?;
        let ones_b1_f32 = map_err(Tensor::ones((b, 1), DType::F32, device), "bc ones_b1_f32")?;
        let neg_ones_b1_f32 = map_err(
            Tensor::from_vec(vec![-1.0f32; b], (b, 1), device),
            "bc neg_ones_b1_f32",
        )?;
        let eps_1e6_b1_f32 = map_err(
            Tensor::from_vec(vec![1e-6f32; b], (b, 1), device),
            "bc eps_1e6",
        )?;
        let eps_1e12_b1_f32 = map_err(
            Tensor::from_vec(vec![1e-12f32; b], (b, 1), device),
            "bc eps_1e12",
        )?;
        let zeros_b111_dtype = map_err(
            Tensor::zeros((b, 1, 1, 1), dtype, device),
            "bc zeros_b111_dtype",
        )?;

        let mut audio_ch_offset_b1_u32 = Vec::with_capacity(n_vq);
        for ch in 0..n_vq {
            let off = (ch * audio_vocab) as u32;
            audio_ch_offset_b1_u32.push(map_err(
                Tensor::from_vec(vec![off; b], (b, 1), device),
                "bc audio_ch_offset",
            )?);
        }

        let k_eff_b1_u32 = [
            map_err(
                Tensor::from_vec(vec![sampler_consts.k_eff(0) as u32; b], (b, 1), device),
                "bc k_eff_0",
            )?,
            map_err(
                Tensor::from_vec(vec![sampler_consts.k_eff(1) as u32; b], (b, 1), device),
                "bc k_eff_1",
            )?,
            map_err(
                Tensor::from_vec(vec![sampler_consts.k_eff(2) as u32; b], (b, 1), device),
                "bc k_eff_2",
            )?,
        ];
        let k_eff_minus1_b1_u32 = [
            map_err(
                Tensor::from_vec(
                    vec![sampler_consts.k_eff(0).saturating_sub(1) as u32; b],
                    (b, 1),
                    device,
                ),
                "bc k_eff_m1_0",
            )?,
            map_err(
                Tensor::from_vec(
                    vec![sampler_consts.k_eff(1).saturating_sub(1) as u32; b],
                    (b, 1),
                    device,
                ),
                "bc k_eff_m1_1",
            )?,
            map_err(
                Tensor::from_vec(
                    vec![sampler_consts.k_eff(2).saturating_sub(1) as u32; b],
                    (b, 1),
                    device,
                ),
                "bc k_eff_m1_2",
            )?,
        ];
        let neg_inf_bk_f32 = [
            map_err(
                Tensor::from_vec(
                    vec![f32::NEG_INFINITY; b * sampler_consts.k_eff(0)],
                    (b, sampler_consts.k_eff(0)),
                    device,
                ),
                "bc neg_inf_0",
            )?,
            map_err(
                Tensor::from_vec(
                    vec![f32::NEG_INFINITY; b * sampler_consts.k_eff(1)],
                    (b, sampler_consts.k_eff(1)),
                    device,
                ),
                "bc neg_inf_1",
            )?,
            map_err(
                Tensor::from_vec(
                    vec![f32::NEG_INFINITY; b * sampler_consts.k_eff(2)],
                    (b, sampler_consts.k_eff(2)),
                    device,
                ),
                "bc neg_inf_2",
            )?,
        ];
        let ones_bk_u8 = [
            map_err(
                Tensor::ones((b, sampler_consts.k_eff(0)), DType::U8, device),
                "bc ones_bk_0",
            )?,
            map_err(
                Tensor::ones((b, sampler_consts.k_eff(1)), DType::U8, device),
                "bc ones_bk_1",
            )?,
            map_err(
                Tensor::ones((b, sampler_consts.k_eff(2)), DType::U8, device),
                "bc ones_bk_2",
            )?,
        ];

        Ok(Self {
            zeros_b_u8,
            ones_b_u32,
            eos_speech_b_u32,
            zeros_b1_u32,
            ones_b1_u32,
            sentinel_b1_u32,
            k_max_minus1_b1_u32,
            max_pos_minus1_b1_u32,
            code_cap_b1_u32,
            r_len_b1_u32,
            zeros_b1_f32,
            ones_b1_f32,
            neg_ones_b1_f32,
            eps_1e6_b1_f32,
            eps_1e12_b1_f32,
            zeros_b111_dtype,
            audio_ch_offset_b1_u32,
            k_eff_b1_u32,
            k_eff_minus1_b1_u32,
            neg_inf_bk_f32,
            ones_bk_u8,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_channel_gpu(
    logits_f32: &Tensor,
    tier: usize,
    temp_b1: &Tensor,
    top_k_b1: &Tensor,
    top_p_b1: &Tensor,
    u_b1: &Tensor,
    sc: &RvqSamplerConstants,
    bc: &BucketConstants,
) -> candle_core::Result<Tensor> {
    let sc_t = &sc.tiers[tier];
    let k_eff = sc_t.k_eff;

    let is_greedy = temp_b1.le(&bc.zeros_b1_f32)?;
    let greedy_code = logits_f32.argmax(1)?.unsqueeze(1)?;

    let safe_temp = temp_b1.maximum(&bc.eps_1e6_b1_f32)?;
    let scaled = logits_f32.broadcast_div(&safe_temp)?;
    let (sorted_vals, sorted_idx) = scaled.sort_last_dim(false)?;
    let vals_k = sorted_vals.narrow(1, 0, k_eff)?.contiguous()?;
    let idx_k = sorted_idx.narrow(1, 0, k_eff)?.contiguous()?;

    // Enforce per-row top-k (0 means full tier cap `k_eff`).
    let eff_k = top_k_b1
        .eq(&bc.zeros_b1_u32)?
        .where_cond(&bc.k_eff_b1_u32[tier], top_k_b1)?;
    let in_topk = sc_t.col_idx.broadcast_lt(&eff_k)?;
    let vals_masked = in_topk.where_cond(&vals_k, &bc.neg_inf_bk_f32[tier])?;

    let max_k = vals_masked.max_keepdim(1)?;
    let exp_k = vals_masked.broadcast_sub(&max_k)?.exp()?;
    let sum_k = exp_k.sum_keepdim(1)?.maximum(&bc.eps_1e12_b1_f32)?;
    let probs_k = exp_k.broadcast_div(&sum_k)?;

    // Nucleus (top-p) filter via upper-triangular matrix multiply (zero `Tensor::cumsum`).
    let cum_prev = probs_k.matmul(&sc_t.triu_strict)?;
    let p_active = top_p_b1
        .gt(&bc.zeros_b1_f32)?
        .mul(&top_p_b1.lt(&bc.ones_b1_f32)?)?;
    let keep_p = cum_prev.broadcast_lt(top_p_b1)?;
    let keep = p_active
        .broadcast_as(keep_p.shape())?
        .where_cond(&keep_p, &bc.ones_bk_u8[tier])?;
    let kept_probs = probs_k.mul(&keep.to_dtype(DType::F32)?)?;
    let renorm = kept_probs.sum_keepdim(1)?.maximum(&bc.eps_1e12_b1_f32)?;
    let final_probs = kept_probs.broadcast_div(&renorm)?;

    // Inverse-CDF pick matching `engine.rs::sample_logits` (`u <= acc`, fallback index 0).
    let cum_incl = final_probs.matmul(&sc_t.triu_incl)?;
    let lt_u = cum_incl.broadcast_lt(u_b1)?.to_dtype(DType::U32)?;
    let picked_raw = lt_u
        .sum_keepdim(1)?
        .minimum(&bc.k_eff_minus1_b1_u32[tier])?;
    let none_ge = cum_incl
        .broadcast_ge(u_b1)?
        .to_dtype(DType::U32)?
        .sum_keepdim(1)?
        .eq(&bc.zeros_b1_u32)?;
    let picked_pos = none_ge.where_cond(&bc.zeros_b1_u32, &picked_raw)?;
    let stoch_code = idx_k.gather(&picked_pos, 1)?;

    is_greedy.where_cond(&greedy_code, &stoch_code)
}

// ============================================================================
// 3. Persistent Fixed-Address Frame State (Batch & Streaming)
// ============================================================================

pub struct FusedFrameState {
    pub b_max: usize,
    pub k_max: usize,
    pub max_pos: usize,
    pub code_cap: usize,
    pub n_vq: usize,
    pub audio_vocab: usize,
    pub eos_speech: u32,
    pub k_cache: Vec<Tensor>,     // num_layers x [b_max, h_kv, k_max, d]
    pub v_cache: Vec<Tensor>,     // num_layers x [b_max, h_kv, k_max, d]
    pub attn_bias: Tensor,        // [b_max, 1, 1, k_max] model dtype
    pub write_pos: Tensor,        // [b_max, 1] U32
    pub rope_pos: Tensor,         // [b_max, 1] U32
    pub last_hidden: Tensor,      // [b_max, 1, H] model dtype
    pub anchor: Tensor,           // [b_max, 1, H] model dtype
    pub ac_k: Vec<Tensor>,        // local_layers x [b_max, local_heads, slot_count, local_hd]
    pub ac_v: Vec<Tensor>,        // local_layers x [b_max, local_heads, slot_count, local_hd]
    pub temps: Vec<Tensor>,       // n_vq x [b_max, 1] F32
    pub top_ks: Vec<Tensor>,      // n_vq x [b_max, 1] U32
    pub top_ps: Vec<Tensor>,      // n_vq x [b_max, 1] F32
    pub rep_hist: GpuRepHistory,
    pub rand_ring: Tensor,        // [b_max, GPU_RAND_RING_LEN, n_vq] F32
    pub frame_idx_b: Tensor,      // [b_max, 1] U32
    pub min_frames_b: Tensor,     // [b_max] U32
    pub max_frames_b: Tensor,     // [b_max] U32
    pub done_b: Tensor,           // [b_max] U8
    pub valid_len_b: Tensor,      // [b_max] U32
    pub latest_codes: Tensor,     // [b_max, n_vq] U32
    pub all_codes: Tensor,        // [b_max, code_cap, n_vq] U32
    bucket_consts: HashMap<usize, BucketConstants>,
}

impl FusedFrameState {
    pub fn new(
        model: &CandleV3Turbo,
        b_max: usize,
        k_max: usize,
        code_cap: usize,
        eos_speech: u32,
    ) -> Result<Self, String> {
        let b_max = b_max.max(1);
        let k_max = k_max.max(1);
        let code_cap = code_cap.max(1);
        let cfg = model.cfg();
        let dev = model.device();
        let dtype = model.dtype();
        let slot_count = model.slot_pos_count().max(cfg.n_vq + 1);

        let mut k_cache = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_cache = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            k_cache.push(map_err(
                Tensor::zeros(
                    (b_max, cfg.num_key_value_heads, k_max, cfg.head_dim),
                    dtype,
                    dev,
                ),
                &format!("FusedFrameState k_cache[{l}]"),
            )?);
            v_cache.push(map_err(
                Tensor::zeros(
                    (b_max, cfg.num_key_value_heads, k_max, cfg.head_dim),
                    dtype,
                    dev,
                ),
                &format!("FusedFrameState v_cache[{l}]"),
            )?);
        }

        // Initialize col 0 unmasked so dummy CUDA Graph capture warmup never computes softmax(-inf).
        let mut init_bias = vec![f32::NEG_INFINITY; b_max * k_max];
        for r in 0..b_max {
            init_bias[r * k_max] = 0.0;
        }
        let attn_bias = map_err(
            Tensor::from_vec(init_bias, (b_max, 1, 1, k_max), dev)
                .and_then(|t| to_model_dtype(t, dtype))
                .and_then(|t| t.contiguous()),
            "FusedFrameState attn_bias",
        )?;

        let mut ac_k = Vec::with_capacity(cfg.local_num_hidden_layers);
        let mut ac_v = Vec::with_capacity(cfg.local_num_hidden_layers);
        for l in 0..cfg.local_num_hidden_layers {
            ac_k.push(map_err(
                Tensor::zeros(
                    (b_max, cfg.local_num_attention_heads, slot_count, cfg.local_head_dim),
                    dtype,
                    dev,
                ),
                &format!("FusedFrameState ac_k[{l}]"),
            )?);
            ac_v.push(map_err(
                Tensor::zeros(
                    (b_max, cfg.local_num_attention_heads, slot_count, cfg.local_head_dim),
                    dtype,
                    dev,
                ),
                &format!("FusedFrameState ac_v[{l}]"),
            )?);
        }

        let mut temps = Vec::with_capacity(cfg.n_vq);
        let mut top_ks = Vec::with_capacity(cfg.n_vq);
        let mut top_ps = Vec::with_capacity(cfg.n_vq);
        for _ in 0..cfg.n_vq {
            temps.push(map_err(
                Tensor::ones((b_max, 1), DType::F32, dev),
                "FusedFrameState temps",
            )?);
            top_ks.push(map_err(
                Tensor::ones((b_max, 1), DType::U32, dev),
                "FusedFrameState top_ks",
            )?);
            top_ps.push(map_err(
                Tensor::ones((b_max, 1), DType::F32, dev),
                "FusedFrameState top_ps",
            )?);
        }

        let rep_hist = GpuRepHistory::new(b_max, model.audio_vocab, GPU_MAX_REP_WINDOW, dev)?;
        let rand_ring = map_err(
            Tensor::zeros((b_max, GPU_RAND_RING_LEN, cfg.n_vq), DType::F32, dev),
            "FusedFrameState rand_ring",
        )?;
        let write_pos = map_err(
            Tensor::zeros((b_max, 1), DType::U32, dev),
            "FusedFrameState write_pos",
        )?;
        let rope_pos = map_err(
            Tensor::zeros((b_max, 1), DType::U32, dev),
            "FusedFrameState rope_pos",
        )?;
        let last_hidden = map_err(
            Tensor::zeros((b_max, 1, cfg.hidden_size), dtype, dev),
            "FusedFrameState last_hidden",
        )?;
        let anchor = map_err(
            Tensor::zeros((b_max, 1, cfg.hidden_size), dtype, dev),
            "FusedFrameState anchor",
        )?;
        let frame_idx_b = map_err(
            Tensor::zeros((b_max, 1), DType::U32, dev),
            "FusedFrameState frame_idx_b",
        )?;
        let min_frames_b = map_err(
            Tensor::ones(b_max, DType::U32, dev),
            "FusedFrameState min_frames_b",
        )?;
        let max_frames_b = map_err(
            Tensor::from_vec(vec![10u32; b_max], b_max, dev),
            "FusedFrameState max_frames_b",
        )?;
        let done_b = map_err(
            Tensor::zeros(b_max, DType::U8, dev),
            "FusedFrameState done_b",
        )?;
        let valid_len_b = map_err(
            Tensor::zeros(b_max, DType::U32, dev),
            "FusedFrameState valid_len_b",
        )?;
        let latest_codes = map_err(
            Tensor::zeros((b_max, cfg.n_vq), DType::U32, dev),
            "FusedFrameState latest_codes",
        )?;
        let all_codes = map_err(
            Tensor::zeros((b_max, code_cap, cfg.n_vq), DType::U32, dev),
            "FusedFrameState all_codes",
        )?;

        Ok(Self {
            b_max,
            k_max,
            max_pos: cfg.max_pos,
            code_cap,
            n_vq: cfg.n_vq,
            audio_vocab: model.audio_vocab,
            eos_speech,
            k_cache,
            v_cache,
            attn_bias,
            write_pos,
            rope_pos,
            last_hidden,
            anchor,
            ac_k,
            ac_v,
            temps,
            top_ks,
            top_ps,
            rep_hist,
            rand_ring,
            frame_idx_b,
            min_frames_b,
            max_frames_b,
            done_b,
            valid_len_b,
            latest_codes,
            all_codes,
            bucket_consts: HashMap::new(),
        })
    }

    /// Ensures fixed-address constants for `b_bucket` exist before CUDA Graph capture or step.
    pub fn ensure_bucket_constants(
        &mut self,
        b_bucket: usize,
        sampler_consts: &RvqSamplerConstants,
        device: &Device,
        dtype: DType,
    ) -> Result<(), String> {
        if b_bucket == 0 || b_bucket > self.b_max {
            return Err(format!(
                "ensure_bucket_constants: b_bucket={b_bucket} ngoài [1, {}].",
                self.b_max
            ));
        }
        if !self.bucket_consts.contains_key(&b_bucket) {
            let bc = BucketConstants::new(
                b_bucket,
                self.n_vq,
                self.audio_vocab,
                self.eos_speech,
                self.k_max,
                self.max_pos,
                self.code_cap,
                sampler_consts,
                dtype,
                device,
            )?;
            self.bucket_consts.insert(b_bucket, bc);
        }
        Ok(())
    }

    /// Updates `eos_speech` and invalidates bucket constants if it differs.
    pub fn set_eos_speech(&mut self, eos_speech: u32) {
        if self.eos_speech != eos_speech {
            self.eos_speech = eos_speech;
            self.bucket_consts.clear();
        }
    }

    /// Executes one full frame step across rows `0..b_bucket`:
    /// 1. Acoustic step 0 (`slot0` -> `text_head == eos_speech`, `hidden1` -> `ch 0`)
    /// 2. RVQ channels `0..n_vq` with `GpuRepHistory` (`ch == 0`), 3-tier top-k/top-p sampler,
    ///    and feedback embedding accumulation (`sgs_emb + sum_ch audio_emb + anchor`)
    /// 3. Write `latest_codes` (and optionally `all_codes` at `frame_idx % code_cap`)
    /// 4. Update `valid_len_b` (including the EOS frame!), `done_b`, and `frame_idx_b`
    /// 5. Semantic KV-scatter decode step into `last_hidden`, advancing `write_pos` / `rope_pos`.
    ///
    /// Performs zero heap-level tensor uploads, zero `Tensor::cumsum`, zero `Tensor::rand`,
    /// zero D2H copies, and mutates every persistent state buffer in place.
    pub fn step_once_bucket(
        &self,
        model: &CandleV3Turbo,
        heads: &DeviceTurboHeads,
        sampler_consts: &RvqSamplerConstants,
        b_bucket: usize,
        write_all_codes: bool,
    ) -> candle_core::Result<()> {
        let bc = self.bucket_consts.get(&b_bucket).ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "step_once_bucket: thiếu BucketConstants cho b_bucket={b_bucket}"
            ))
        })?;
        let n_vq = self.n_vq;
        let h_kv = model.cfg().num_key_value_heads;
        let d = model.cfg().head_dim;

        let k_cache_b: Vec<Tensor> = self
            .k_cache
            .iter()
            .map(|t| t.narrow(0, 0, b_bucket))
            .collect::<candle_core::Result<_>>()?;
        let v_cache_b: Vec<Tensor> = self
            .v_cache
            .iter()
            .map(|t| t.narrow(0, 0, b_bucket))
            .collect::<candle_core::Result<_>>()?;
        let ac_k_b: Vec<Tensor> = self
            .ac_k
            .iter()
            .map(|t| t.narrow(0, 0, b_bucket))
            .collect::<candle_core::Result<_>>()?;
        let ac_v_b: Vec<Tensor> = self
            .ac_v
            .iter()
            .map(|t| t.narrow(0, 0, b_bucket))
            .collect::<candle_core::Result<_>>()?;

        let attn_bias = self.attn_bias.narrow(0, 0, b_bucket)?;
        let write_pos = self.write_pos.narrow(0, 0, b_bucket)?;
        let rope_pos = self.rope_pos.narrow(0, 0, b_bucket)?;
        let last_hidden = self.last_hidden.narrow(0, 0, b_bucket)?;
        let anchor = self.anchor.narrow(0, 0, b_bucket)?;
        let rand_ring = self.rand_ring.narrow(0, 0, b_bucket)?;
        let frame_idx_b = self.frame_idx_b.narrow(0, 0, b_bucket)?;
        let min_frames_b = self.min_frames_b.narrow(0, 0, b_bucket)?;
        let max_frames_b = self.max_frames_b.narrow(0, 0, b_bucket)?;
        let done_b = self.done_b.narrow(0, 0, b_bucket)?;
        let valid_len_b = self.valid_len_b.narrow(0, 0, b_bucket)?;
        let latest_codes = self.latest_codes.narrow(0, 0, b_bucket)?;
        let all_codes = self.all_codes.narrow(0, 0, b_bucket)?;

        // 1. Acoustic step 0 & EOS check via tied text head (`slot0 -> text_head == eos_speech`).
        let (slot0, mut ac_hid) =
            model.acoustic_step0_batched(&last_hidden, &heads.sgs_emb, &ac_k_b, &ac_v_b)?;
        let eos_tok = slot0.matmul(&heads.text_head_t)?.argmax(1)?;
        let raw_eos = eos_tok.eq(&bc.eos_speech_b_u32)?;

        // 2. Random ring lookup for this frame index (`frame_idx % GPU_RAND_RING_LEN`).
        let r_idx = frame_idx_b.sub(
            &frame_idx_b
                .div(&bc.r_len_b1_u32)?
                .mul(&bc.r_len_b1_u32)?,
        )?;
        let r_idx_b1q = r_idx
            .unsqueeze(2)?
            .broadcast_as((b_bucket, 1, n_vq))?
            .contiguous()?;
        let u_frame = rand_ring.gather(&r_idx_b1q, 1)?.squeeze(1)?; // [B, n_vq] F32

        let active_b_u8 = done_b.eq(&bc.zeros_b_u8)?;
        let active_b1_u8 = active_b_u8.unsqueeze(1)?;

        // 3. RVQ channels 0..n_vq + feedback embedding accumulation (`sgs_emb + sum audio + anchor`).
        let mut sem_x = heads.sgs_emb.broadcast_add(&anchor)?;
        let mut code_cols: Vec<Tensor> = Vec::with_capacity(n_vq);

        for ch in 0..n_vq {
            let mut logits_ch = ac_hid
                .matmul(&heads.audio_heads_t[ch])?
                .to_dtype(DType::F32)?;
            if ch == 0 {
                logits_ch = self.rep_hist.apply(&logits_ch, b_bucket, bc)?;
            }
            let tier = tier_for_channel(ch);
            let temp_b1 = self.temps[ch].narrow(0, 0, b_bucket)?;
            let top_k_b1 = self.top_ks[ch].narrow(0, 0, b_bucket)?;
            let top_p_b1 = self.top_ps[ch].narrow(0, 0, b_bucket)?;
            let u_ch = u_frame.narrow(1, ch, 1)?.contiguous()?;

            let code_ch = sample_channel_gpu(
                &logits_ch,
                tier,
                &temp_b1,
                &top_k_b1,
                &top_p_b1,
                &u_ch,
                sampler_consts,
                bc,
            )?;
            if ch == 0 {
                self.rep_hist.update(&code_ch, &active_b1_u8, b_bucket, bc)?;
            }

            let flat_idx = code_ch
                .add(&bc.audio_ch_offset_b1_u32[ch])?
                .flatten_all()?;
            let code_emb = heads
                .audio_emb_flat
                .index_select(&flat_idx, 0)?
                .unsqueeze(1)?
                .contiguous()?;
            sem_x = sem_x.add(&code_emb)?;
            code_cols.push(code_ch);

            if ch + 1 < n_vq {
                ac_hid = model.acoustic_step_ch_batched(&code_emb, ch + 1, &ac_k_b, &ac_v_b)?;
            }
        }

        let frame_codes = Tensor::cat(&code_cols, 1)?.contiguous()?; // [B, n_vq] U32
        latest_codes.slice_set(&frame_codes, 0, 0)?;

        if write_all_codes {
            let frame_codes_b1q = frame_codes.unsqueeze(1)?.contiguous()?;
            let slot_f = frame_idx_b.sub(
                &frame_idx_b
                    .div(&bc.code_cap_b1_u32)?
                    .mul(&bc.code_cap_b1_u32)?,
            )?;
            let scatter_f = slot_f
                .unsqueeze(2)?
                .broadcast_as((b_bucket, 1, n_vq))?
                .contiguous()?;
            all_codes.scatter_set(&scatter_f, &frame_codes_b1q, 1)?;
        }

        // 4. Update EOS, valid_len (EOS frame INCLUDED!), done, and frame_idx in place.
        let next_n = frame_idx_b.squeeze(1)?.add(&bc.ones_b_u32)?;
        let eos = raw_eos.mul(&next_n.ge(&min_frames_b)?)?;
        let hit_end = eos.maximum(&next_n.ge(&max_frames_b)?)?;
        let newly_done = hit_end.mul(&active_b_u8)?;
        let next_valid_len = newly_done.where_cond(&next_n, &valid_len_b)?;
        let next_done = done_b.maximum(&hit_end)?;

        valid_len_b.slice_set(&next_valid_len, 0, 0)?;
        done_b.slice_set(&next_done, 0, 0)?;
        frame_idx_b.slice_set(&next_n.unsqueeze(1)?.contiguous()?, 0, 0)?;

        // 5. Semantic KV-scatter decode step (dead slots clamp at `k_max - 1` / `max_pos - 1`).
        let kv_scatter_idx = write_pos
            .reshape((b_bucket, 1, 1, 1))?
            .broadcast_as((b_bucket, h_kv, 1, d))?
            .contiguous()?;
        let bias_idx = write_pos.reshape((b_bucket, 1, 1, 1))?.contiguous()?;
        attn_bias.scatter_set(&bias_idx, &bc.zeros_b111_dtype, 3)?;

        let next_hidden = model.semantic_step_scatter(
            &sem_x,
            &rope_pos,
            &kv_scatter_idx,
            &attn_bias,
            &k_cache_b,
            &v_cache_b,
        )?;
        last_hidden.slice_set(&next_hidden, 0, 0)?;

        let next_write_pos = write_pos
            .add(&bc.ones_b1_u32)?
            .minimum(&bc.k_max_minus1_b1_u32)?;
        let next_rope_pos = rope_pos
            .add(&bc.ones_b1_u32)?
            .minimum(&bc.max_pos_minus1_b1_u32)?;
        write_pos.slice_set(&next_write_pos, 0, 0)?;
        rope_pos.slice_set(&next_rope_pos, 0, 0)?;
        Ok(())
    }
}

// ============================================================================
// 4. Batched Turbo Runner (Deduplicated Prefill + Graph-Accelerated Decode)
// ============================================================================

pub struct BatchedPromptItem {
    pub rows: Vec<Vec<i64>>,
    pub anchor_f32: Option<Vec<f32>>,
    pub style_weights: [f32; 3],
    pub sampling: BatchedRowSampling,
    /// One `StdRng` per replicate candidate generated from this unique prompt (`len >= 1`).
    pub seed_rngs: Vec<StdRng>,
}

pub struct ActiveBatchJob {
    pub b_actual: usize,
    pub b_bucket: usize,
    pub global_frame: usize,
    pub max_cap: usize,
    pub row_rngs: Vec<StdRng>,
    pub finished: bool,
}

pub struct BatchedTurboRunner {
    pub heads: DeviceTurboHeads,
    pub batch_state: FusedFrameState,
    pub stream_state: Option<FusedFrameState>,
    pub sampler_consts: RvqSamplerConstants,
    pub batch_graphs: CudaGraphCache,
    pub stream_graph: CudaGraphCache,
    eos_speech: u32,
}

impl BatchedTurboRunner {
    pub fn new(
        model: &CandleV3Turbo,
        heads: DeviceTurboHeads,
        max_batch_size: usize,
        max_streams: usize,
        use_cuda_graphs: bool,
    ) -> Result<Self, String> {
        Self::new_with_eos(model, heads, max_batch_size, max_streams, 6, use_cuda_graphs)
    }

    pub fn new_with_eos(
        model: &CandleV3Turbo,
        heads: DeviceTurboHeads,
        max_batch_size: usize,
        max_streams: usize,
        eos_speech: u32,
        use_cuda_graphs: bool,
    ) -> Result<Self, String> {
        let max_batch_size = max_batch_size.max(1);
        let k_max = model.cfg().max_pos;
        let max_code_cap = k_max.min(1200).max(1);
        let sampler_consts = RvqSamplerConstants::new(model.audio_vocab, model.device())?;
        let batch_state = FusedFrameState::new(model, max_batch_size, k_max, max_code_cap, eos_speech)?;
        let stream_state = if max_streams > 1 {
            Some(FusedFrameState::new(model, max_streams, k_max, 32, eos_speech)?)
        } else {
            None
        };
        Ok(Self {
            heads,
            batch_state,
            stream_state,
            sampler_consts,
            batch_graphs: CudaGraphCache::new(use_cuda_graphs),
            stream_graph: CudaGraphCache::new(use_cuda_graphs),
            eos_speech,
        })
    }

    pub fn eos_speech(&self) -> u32 {
        self.eos_speech
    }

    pub fn set_eos_speech(&mut self, eos_speech: u32) {
        self.eos_speech = eos_speech;
        self.batch_state.set_eos_speech(eos_speech);
        if let Some(ss) = self.stream_state.as_mut() {
            ss.set_eos_speech(eos_speech);
        }
        self.batch_graphs.clear();
        self.stream_graph.clear();
    }

    pub fn ensure_stream_state(
        &mut self,
        model: &CandleV3Turbo,
        max_streams: usize,
    ) -> Result<(), String> {
        let need = max_streams.max(1);
        let realloc = self
            .stream_state
            .as_ref()
            .is_none_or(|s| s.b_max < need);
        if realloc {
            let ss = FusedFrameState::new(model, need, model.cfg().max_pos, 32, self.eos_speech)?;
            self.stream_state = Some(ss);
            self.stream_graph.clear();
        }
        Ok(())
    }

    /// Fills one row of `state.rand_ring` (`[1, GPU_RAND_RING_LEN, n_vq] F32`) using `f64 -> f32`
    /// draws matching `engine.rs::sample_logits`'s exact RNG consumption order `(t, ch)`.
    pub fn fill_rand_ring_row(
        state: &FusedFrameState,
        row: usize,
        rng: &mut StdRng,
    ) -> Result<(), String> {
        let n = GPU_RAND_RING_LEN * state.n_vq;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            let u = (rng.r#gen::<f64>() as f32).min(1.0 - f32::EPSILON);
            vals.push(u);
        }
        let t = map_err(
            Tensor::from_vec(vals, (1, GPU_RAND_RING_LEN, state.n_vq), state.rand_ring.device()),
            "fill_rand_ring_row tensor",
        )?;
        map_err(
            state.rand_ring.slice_set(&t, 0, row),
            "fill_rand_ring_row slice_set",
        )
    }

    /// Starts a batched generation job with up-to-4x prompt prefill deduplication.
    /// Captures the CUDA Graph for `b_bucket` on dummy zero state *before* writing real prefill
    /// activations into `batch_state`.
    pub fn start_batch_job(
        &mut self,
        model: &CandleV3Turbo,
        items: &[BatchedPromptItem],
        audio_pad_id: i64,
    ) -> Result<ActiveBatchJob, String> {
        let u_count = items.len();
        if u_count == 0 {
            return Err("start_batch_job: items rỗng.".to_string());
        }
        let b_actual: usize = items.iter().map(|it| it.seed_rngs.len()).sum();
        if b_actual == 0 {
            return Err("start_batch_job: tổng số seed_rngs bằng 0.".to_string());
        }
        if items.iter().any(|it| it.seed_rngs.is_empty()) {
            return Err("start_batch_job: mỗi BatchedPromptItem cần ít nhất 1 seed_rng.".to_string());
        }
        if b_actual > self.batch_state.b_max {
            return Err(format!(
                "start_batch_job: b_actual={b_actual} vượt b_max={}.",
                self.batch_state.b_max
            ));
        }

        let b_bucket = next_batch_bucket(b_actual, self.batch_state.b_max);
        let dev = model.device();
        let dtype = model.dtype();
        let k_max = self.batch_state.k_max;
        let max_pos = model.cfg().max_pos;

        // 1. Preallocate bucket constants and capture CUDA Graph on dummy state BEFORE real write.
        self.batch_state
            .ensure_bucket_constants(b_bucket, &self.sampler_consts, dev, dtype)?;
        if self.batch_graphs.is_active() {
            let batch_state = &self.batch_state;
            let heads = &self.heads;
            let sampler_consts = &self.sampler_consts;
            self.batch_graphs.ensure_captured(dev, b_bucket, || {
                batch_state.step_once_bucket(model, heads, sampler_consts, b_bucket, true)
            });
        }

        // 2. Project unique speaker anchors & build left-padded prompts for the U unique prompts.
        let mut anc_list = Vec::with_capacity(u_count);
        let mut row_refs = Vec::with_capacity(u_count);
        let mut style_ws = Vec::with_capacity(u_count);
        for it in items {
            anc_list.push(self.heads.project_speaker_anchor(it.anchor_f32.as_deref())?);
            row_refs.push(it.rows.as_slice());
            style_ws.push(it.style_weights);
        }
        let anchors_u1h = map_err(
            Tensor::cat(&anc_list, 0).and_then(|t| t.contiguous()),
            "start_batch_job anchors_u1h",
        )?;
        let built = self.heads.build_left_padded_prompts(
            &row_refs,
            &anchors_u1h,
            &style_ws,
            audio_pad_id,
            max_pos,
        )?;
        if built.t_max >= k_max {
            return Err(format!(
                "start_batch_job: độ dài prompt t_max={} chạm/vượt k_max={k_max}.",
                built.t_max
            ));
        }

        // 3. Deduplicated prefill on U unique prompts.
        let (h_last_u, kv_u) =
            model.semantic_prefill_batched(&built.embeds, &built.pos_u32, &built.attn_bias_5d)?;

        // 4. Build expansion map of length `b_bucket` (padding `b_actual..b_bucket` with 0).
        let mut expand_ids = Vec::with_capacity(b_bucket);
        let mut row_rngs = Vec::with_capacity(b_actual);
        let mut row_sampling = Vec::with_capacity(b_actual);
        for (ui, it) in items.iter().enumerate() {
            for rng in &it.seed_rngs {
                expand_ids.push(ui as u32);
                row_rngs.push(rng.clone());
                row_sampling.push(it.sampling);
            }
        }
        expand_ids.resize(b_bucket, 0u32);
        let expand_t = map_err(
            Tensor::from_vec(expand_ids.clone(), b_bucket, dev),
            "start_batch_job expand_t",
        )?;

        let h_last_b = map_err(
            h_last_u.index_select(&expand_t, 0).and_then(|t| t.contiguous()),
            "start_batch_job expand h_last",
        )?;
        map_err(
            self.batch_state
                .last_hidden
                .narrow(0, 0, b_bucket)
                .and_then(|t| t.slice_set(&h_last_b, 0, 0)),
            "start_batch_job write last_hidden",
        )?;

        let anchor_b = map_err(
            anchors_u1h.index_select(&expand_t, 0).and_then(|t| t.contiguous()),
            "start_batch_job expand anchor",
        )?;
        map_err(
            self.batch_state
                .anchor
                .narrow(0, 0, b_bucket)
                .and_then(|t| t.slice_set(&anchor_b, 0, 0)),
            "start_batch_job write anchor",
        )?;

        for (l, (k_u, v_u)) in kv_u.iter().enumerate() {
            let k_b = map_err(
                k_u.index_select(&expand_t, 0).and_then(|t| t.contiguous()),
                "start_batch_job expand k",
            )?;
            let v_b = map_err(
                v_u.index_select(&expand_t, 0).and_then(|t| t.contiguous()),
                "start_batch_job expand v",
            )?;
            map_err(
                self.batch_state.k_cache[l]
                    .narrow(0, 0, b_bucket)
                    .and_then(|t| t.slice_set(&k_b, 2, 0)),
                "start_batch_job write k_cache",
            )?;
            map_err(
                self.batch_state.v_cache[l]
                    .narrow(0, 0, b_bucket)
                    .and_then(|t| t.slice_set(&v_b, 2, 0)),
                "start_batch_job write v_cache",
            )?;
        }

        // 5. Preserve each unique prompt's left-pad mask (`-inf` on `0..pad_u`) and `rope_pos = len_u`.
        let mut attn_bias_init = vec![f32::NEG_INFINITY; b_bucket * k_max];
        let mut rope_pos_init = vec![0u32; b_bucket];
        let mut write_pos_init = vec![0u32; b_bucket];
        let mut done_init = vec![1u8; b_bucket];
        let mut min_frames_init = vec![1u32; b_bucket];
        let mut max_frames_init = vec![1u32; b_bucket];
        let mut rep_wins_init = vec![0u32; b_bucket];
        let mut rep_pens_init = vec![1.0f32; b_bucket];

        let avail_gen = (k_max - built.t_max).min(self.batch_state.code_cap);
        let mut max_cap = 0usize;

        for b_i in 0..b_bucket {
            let base = b_i * k_max;
            if b_i < b_actual {
                let ui = expand_ids[b_i] as usize;
                let pad_u = built.pads[ui];
                let len_u = built.lens[ui];
                for k in pad_u..built.t_max {
                    attn_bias_init[base + k] = 0.0;
                }
                rope_pos_init[b_i] = len_u.min(max_pos.saturating_sub(1)) as u32;
                write_pos_init[b_i] = built.t_max.min(k_max.saturating_sub(1)) as u32;
                done_init[b_i] = 0u8;

                let sp = row_sampling[b_i];
                let row_max = sp.max_frames.min(avail_gen);
                let row_min = sp.min_frames.min(row_max);
                min_frames_init[b_i] = row_min as u32;
                max_frames_init[b_i] = row_max.max(1) as u32;
                max_cap = max_cap.max(row_max);

                let (_, _, _, r0) = sp.compute_channel_params(0);
                rep_wins_init[b_i] = sp.repetition_window as u32;
                rep_pens_init[b_i] = r0;
            } else {
                // Dummy padded row: unmask col 0 so softmax stays finite, mark done = 1.
                attn_bias_init[base] = 0.0;
            }
        }

        let attn_bias_t = map_err(
            Tensor::from_vec(attn_bias_init, (b_bucket, 1, 1, k_max), dev)
                .and_then(|t| to_model_dtype(t, dtype))
                .and_then(|t| t.contiguous()),
            "start_batch_job attn_bias_init",
        )?;
        map_err(
            self.batch_state
                .attn_bias
                .narrow(0, 0, b_bucket)
                .and_then(|t| t.slice_set(&attn_bias_t, 0, 0)),
            "start_batch_job write attn_bias",
        )?;
        map_err(
            self.batch_state.rope_pos.narrow(0, 0, b_bucket).and_then(|t| {
                t.slice_set(&Tensor::from_vec(rope_pos_init, (b_bucket, 1), dev)?, 0, 0)
            }),
            "start_batch_job write rope_pos",
        )?;
        map_err(
            self.batch_state.write_pos.narrow(0, 0, b_bucket).and_then(|t| {
                t.slice_set(&Tensor::from_vec(write_pos_init, (b_bucket, 1), dev)?, 0, 0)
            }),
            "start_batch_job write write_pos",
        )?;
        map_err(
            self.batch_state.done_b.narrow(0, 0, b_bucket).and_then(|t| {
                t.slice_set(&Tensor::from_vec(done_init, b_bucket, dev)?, 0, 0)
            }),
            "start_batch_job write done_b",
        )?;
        map_err(
            self.batch_state.min_frames_b.narrow(0, 0, b_bucket).and_then(|t| {
                t.slice_set(&Tensor::from_vec(min_frames_init, b_bucket, dev)?, 0, 0)
            }),
            "start_batch_job write min_frames_b",
        )?;
        map_err(
            self.batch_state.max_frames_b.narrow(0, 0, b_bucket).and_then(|t| {
                t.slice_set(&Tensor::from_vec(max_frames_init, b_bucket, dev)?, 0, 0)
            }),
            "start_batch_job write max_frames_b",
        )?;
        map_err(
            self.batch_state.valid_len_b.narrow(0, 0, b_bucket).and_then(|t| {
                t.slice_set(&Tensor::zeros(b_bucket, DType::U32, dev)?, 0, 0)
            }),
            "start_batch_job reset valid_len_b",
        )?;
        map_err(
            self.batch_state.frame_idx_b.narrow(0, 0, b_bucket).and_then(|t| {
                t.slice_set(&Tensor::zeros((b_bucket, 1), DType::U32, dev)?, 0, 0)
            }),
            "start_batch_job reset frame_idx_b",
        )?;

        self.batch_state
            .rep_hist
            .reset_rows(0, b_bucket, &rep_wins_init, &rep_pens_init)?;

        // 6. Populate per-channel sampling schedules & RNG ring for each candidate row.
        for ch in 0..self.batch_state.n_vq {
            let mut t_vec = vec![0.0f32; b_bucket];
            let mut k_vec = vec![1u32; b_bucket];
            let mut p_vec = vec![1.0f32; b_bucket];
            for b_i in 0..b_actual {
                let (tc, kc, pc, _) = row_sampling[b_i].compute_channel_params(ch);
                t_vec[b_i] = tc;
                k_vec[b_i] = kc as u32;
                p_vec[b_i] = pc;
            }
            map_err(
                self.batch_state.temps[ch].narrow(0, 0, b_bucket).and_then(|t| {
                    t.slice_set(&Tensor::from_vec(t_vec, (b_bucket, 1), dev)?, 0, 0)
                }),
                "start_batch_job write temps",
            )?;
            map_err(
                self.batch_state.top_ks[ch].narrow(0, 0, b_bucket).and_then(|t| {
                    t.slice_set(&Tensor::from_vec(k_vec, (b_bucket, 1), dev)?, 0, 0)
                }),
                "start_batch_job write top_ks",
            )?;
            map_err(
                self.batch_state.top_ps[ch].narrow(0, 0, b_bucket).and_then(|t| {
                    t.slice_set(&Tensor::from_vec(p_vec, (b_bucket, 1), dev)?, 0, 0)
                }),
                "start_batch_job write top_ps",
            )?;
        }

        for b_i in 0..b_actual {
            Self::fill_rand_ring_row(&self.batch_state, b_i, &mut row_rngs[b_i])?;
        }

        Ok(ActiveBatchJob {
            b_actual,
            b_bucket,
            global_frame: 0,
            max_cap,
            row_rngs,
            finished: max_cap == 0,
        })
    }

    /// Advances `job` by up to `max_steps` frames, polling `done.min(0)` every 4 frames.
    /// Returns `Ok(true)` once every active row finished or `max_cap` was reached.
    pub fn step_batch_job(
        &mut self,
        model: &CandleV3Turbo,
        job: &mut ActiveBatchJob,
        max_steps: usize,
    ) -> Result<bool, String> {
        if job.finished || job.max_cap == 0 {
            job.finished = true;
            return Ok(true);
        }
        for _ in 0..max_steps {
            if job.global_frame >= job.max_cap {
                job.finished = true;
                return Ok(true);
            }
            if job.global_frame > 0 && job.global_frame % GPU_RAND_RING_LEN == 0 {
                let done_vec = map_err(
                    self.batch_state
                        .done_b
                        .narrow(0, 0, job.b_actual)
                        .and_then(|t| t.to_vec1::<u8>()),
                    "step_batch_job poll done for rand refill",
                )?;
                for (r, &is_done) in done_vec.iter().enumerate() {
                    if is_done == 0 {
                        Self::fill_rand_ring_row(&self.batch_state, r, &mut job.row_rngs[r])?;
                    }
                }
            }

            let b_bucket = job.b_bucket;
            let batch_state = &self.batch_state;
            let heads = &self.heads;
            let sampler_consts = &self.sampler_consts;
            map_err(
                self.batch_graphs.step(b_bucket, || {
                    batch_state.step_once_bucket(model, heads, sampler_consts, b_bucket, true)
                }),
                "step_batch_job step_once_bucket",
            )?;
            job.global_frame += 1;

            if job.global_frame >= job.max_cap {
                job.finished = true;
                return Ok(true);
            }
            if job.global_frame % 4 == 0 {
                let all_done = map_err(
                    self.batch_state
                        .done_b
                        .narrow(0, 0, job.b_actual)
                        .and_then(|t| t.min(0))
                        .and_then(|t| t.to_scalar::<u8>()),
                    "step_batch_job poll all_done",
                )?;
                if all_done != 0 {
                    job.finished = true;
                    return Ok(true);
                }
            }
        }
        Ok(job.finished)
    }

    /// Performs a single D2H copy of `all_codes` and `valid_len_b`, returning per-row frame lists
    /// sliced strictly to `0..valid_len[b]` (including the EOS frame).
    pub fn finish_batch_job(&self, job: &ActiveBatchJob) -> Result<Vec<Vec<Vec<i64>>>, String> {
        let max_t = job.global_frame.min(job.max_cap).min(self.batch_state.code_cap);
        if max_t == 0 {
            return Ok(vec![Vec::new(); job.b_actual]);
        }
        let n_vq = self.batch_state.n_vq;
        let valid_lens = map_err(
            self.batch_state
                .valid_len_b
                .narrow(0, 0, job.b_actual)
                .and_then(|t| t.to_vec1::<u32>()),
            "finish_batch_job valid_len_b",
        )?;
        let flat_codes = map_err(
            self.batch_state
                .all_codes
                .narrow(0, 0, job.b_actual)
                .and_then(|t| t.narrow(1, 0, max_t))
                .and_then(|t| t.contiguous())
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<u32>()),
            "finish_batch_job all_codes",
        )?;

        let mut out = Vec::with_capacity(job.b_actual);
        for b in 0..job.b_actual {
            let vlen = (valid_lens[b] as usize).min(max_t);
            let mut frames = Vec::with_capacity(vlen);
            let row_base = b * max_t * n_vq;
            for t in 0..vlen {
                let fbase = row_base + t * n_vq;
                frames.push(flat_codes[fbase..fbase + n_vq].iter().map(|&c| c as i64).collect());
            }
            out.push(frames);
        }
        Ok(out)
    }

    /// Zero-copy GPU handoff returning `(codes [B_actual, T_out_max, n_vq] U32, valid_lens)`
    /// directly on `model.device` for `MossAudioCodec::decode_codes_u32_gpu`.
    pub fn finish_batch_job_gpu_codes(
        &self,
        job: &ActiveBatchJob,
    ) -> Result<(Tensor, Vec<usize>), String> {
        let max_t = job.global_frame.min(job.max_cap).min(self.batch_state.code_cap);
        if max_t == 0 {
            let empty = map_err(
                Tensor::zeros(
                    (job.b_actual, 0, self.batch_state.n_vq),
                    DType::U32,
                    self.batch_state.all_codes.device(),
                ),
                "finish_batch_job_gpu_codes empty",
            )?;
            return Ok((empty, vec![0; job.b_actual]));
        }
        let valid_raw = map_err(
            self.batch_state
                .valid_len_b
                .narrow(0, 0, job.b_actual)
                .and_then(|t| t.to_vec1::<u32>()),
            "finish_batch_job_gpu_codes valid_len_b",
        )?;
        let valid_lens: Vec<usize> = valid_raw
            .into_iter()
            .map(|v| (v as usize).min(max_t))
            .collect();
        let codes = map_err(
            self.batch_state
                .all_codes
                .narrow(0, 0, job.b_actual)
                .and_then(|t| t.narrow(1, 0, max_t))
                .and_then(|t| t.contiguous()),
            "finish_batch_job_gpu_codes codes",
        )?;
        Ok((codes, valid_lens))
    }

    /// Convenience wrapper running prefill, decode loop, and D2H code extraction to completion.
    pub fn generate_batch_to_completion(
        &mut self,
        model: &CandleV3Turbo,
        items: &[BatchedPromptItem],
        audio_pad_id: i64,
    ) -> Result<Vec<Vec<Vec<i64>>>, String> {
        let mut job = self.start_batch_job(model, items, audio_pad_id)?;
        while !job.finished {
            self.step_batch_job(model, &mut job, 16)?;
        }
        self.finish_batch_job(&job)
    }
}

// ============================================================================
// 5. Unit Parity Tests (CPU F32 — safe across Linux, macOS Accelerate, Windows)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candle_v3_turbo::CandleTurboConfig;
    use rand::SeedableRng;

    fn mini_cfg(rotary_dim: usize) -> CandleTurboConfig {
        CandleTurboConfig {
            hidden_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rotary_dim,
            max_pos: 64,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            n_vq: 4,
            text_vocab_size: 32,
            audio_vocab_size: 16,
            local_num_hidden_layers: 1,
            local_num_attention_heads: 4,
            local_head_dim: 8,
        }
    }

    fn build_heads(model: &CandleV3Turbo, sgs_id: usize, style_ids: &[usize]) -> DeviceTurboHeads {
        DeviceTurboHeads::from_host_weights(
            &model.text_emb_f32,
            &model.audio_emb_f32,
            model.text_vocab,
            model.audio_vocab,
            model.cfg.n_vq,
            model.cfg.hidden_size,
            sgs_id,
            style_ids,
            model.xvec_w.as_deref(),
            model.xvec_b.as_deref(),
            model.xvec_ln_w.as_deref(),
            model.xvec_ln_b.as_deref(),
            1e-5,
            model.spk_dim,
            DType::F32,
            &Device::Cpu,
        )
        .expect("build DeviceTurboHeads")
    }

    fn ref_embed_rows(
        model: &CandleV3Turbo,
        rows: &[Vec<i64>],
        anchor: Option<&[f32]>,
        style_ids: [usize; 3],
        style_weights: [f32; 3],
        audio_pad: i64,
    ) -> Vec<f32> {
        let h = model.cfg.hidden_size;
        let va = model.audio_vocab;
        let mut emb = vec![0.0f32; rows.len() * h];
        for (ti, row) in rows.iter().enumerate() {
            let dst = &mut emb[ti * h..(ti + 1) * h];
            if ti == 0 {
                let [w0, w1, w2] = style_weights;
                let e0 = &model.text_emb_f32[style_ids[0] * h..(style_ids[0] + 1) * h];
                let e1 = &model.text_emb_f32[style_ids[1] * h..(style_ids[1] + 1) * h];
                let e2 = &model.text_emb_f32[style_ids[2] * h..(style_ids[2] + 1) * h];
                let l2 = |e: &[f32]| e.iter().map(|&v| v * v).sum::<f32>().sqrt();
                let target_norm = w0 * l2(e0) + w1 * l2(e1) + w2 * l2(e2);
                let mut sq = 0.0f32;
                for k in 0..h {
                    let v = w0 * e0[k] + w1 * e1[k] + w2 * e2[k];
                    dst[k] = v;
                    sq += v * v;
                }
                let cur_norm = sq.sqrt();
                if cur_norm > 1e-6 && target_norm > 1e-6 {
                    let s = target_norm / cur_norm;
                    for v in dst.iter_mut() {
                        *v *= s;
                    }
                }
            } else {
                let tid = (row[0].max(0) as usize).min(model.text_vocab - 1);
                dst.copy_from_slice(&model.text_emb_f32[tid * h..(tid + 1) * h]);
            }
            for ch in 0..model.cfg.n_vq {
                let code = row[ch + 1];
                if code != audio_pad && code >= 0 && (code as usize) < va {
                    let base = (ch * va + code as usize) * h;
                    for k in 0..h {
                        dst[k] += model.audio_emb_f32[base + k];
                    }
                }
            }
            if let Some(anc) = anchor {
                for k in 0..h {
                    dst[k] += anc[k];
                }
            }
        }
        emb
    }

    fn make_rows(len: usize, seed: u64, audio_pad: i64, n_vq: usize) -> Vec<Vec<i64>> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut rows = Vec::with_capacity(len);
        for ti in 0..len {
            let mut row = vec![audio_pad; n_vq + 1];
            row[0] = if ti == 0 {
                16
            } else if ti < len.saturating_sub(2) {
                (rng.r#gen::<u32>() % 20 + 8) as i64
            } else {
                7
            };
            if ti >= len.saturating_sub(2) {
                for ch in 0..n_vq {
                    row[ch + 1] = (rng.r#gen::<u32>() % 16) as i64;
                }
            }
            rows.push(row);
        }
        rows
    }

    fn greedy_ref_run(
        model: &CandleV3Turbo,
        rows: &[Vec<i64>],
        anchor_in: Option<&[f32]>,
        heads: &DeviceTurboHeads,
        style_ids: [usize; 3],
        style_weights: [f32; 3],
        sgs_id: i64,
        audio_pad: i64,
        steps: usize,
    ) -> (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<i64>>) {
        let h = model.cfg.hidden_size;
        let va = model.audio_vocab;
        let anc_vec: Option<Vec<f32>> = if anchor_in.is_some() {
            let t = heads.project_speaker_anchor(anchor_in).unwrap();
            Some(t.flatten_all().unwrap().to_vec1::<f32>().unwrap())
        } else {
            None
        };
        let prompt_emb =
            ref_embed_rows(model, rows, anc_vec.as_deref(), style_ids, style_weights, audio_pad);
        let mut sem_cache = model.new_semantic_cache();
        let mut h_cur = model
            .semantic_forward_last(&prompt_emb, rows.len(), &mut sem_cache)
            .unwrap();
        let h_prefill = h_cur.clone();
        let mut h_steps = Vec::with_capacity(steps);
        let mut codes_out = Vec::with_capacity(steps);

        let argmax = |vec_h: &[f32], ch: usize| -> i64 {
            let base = ch * va * h;
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for tok in 0..va {
                let row = &model.audio_emb_f32[base + tok * h..base + (tok + 1) * h];
                let dot: f32 = vec_h.iter().zip(row).map(|(a, b)| a * b).sum();
                if dot > best_v {
                    best_v = dot;
                    best_i = tok;
                }
            }
            best_i as i64
        };

        for _ in 0..steps {
            let mut ac_cache = model.new_acoustic_cache();
            let mut tok = Vec::with_capacity(2 * h);
            tok.extend_from_slice(&h_cur);
            tok.extend_from_slice(
                &model.text_emb_f32[sgs_id as usize * h..(sgs_id as usize + 1) * h],
            );
            let hid0 = model.acoustic_forward(&tok, &[0, 1], &mut ac_cache).unwrap();
            let mut frame = Vec::with_capacity(model.cfg.n_vq);
            frame.push(argmax(&hid0[h..2 * h], 0));
            for ch in 1..model.cfg.n_vq {
                let prev = frame[ch - 1] as usize;
                let base = ((ch - 1) * va + prev) * h;
                let emb = &model.audio_emb_f32[base..base + h];
                let hv = model
                    .acoustic_forward(emb, &[(ch + 1) as u32], &mut ac_cache)
                    .unwrap();
                frame.push(argmax(&hv[..h], ch));
            }
            codes_out.push(frame.clone());

            let mut se = vec![0.0f32; h];
            let sgs_base = sgs_id as usize * h;
            for k in 0..h {
                se[k] = model.text_emb_f32[sgs_base + k];
            }
            for ch in 0..model.cfg.n_vq {
                let c = frame[ch] as usize;
                let base = (ch * va + c) * h;
                for k in 0..h {
                    se[k] += model.audio_emb_f32[base + k];
                }
            }
            if let Some(anc) = anc_vec.as_deref() {
                for k in 0..h {
                    se[k] += anc[k];
                }
            }
            h_cur = model.semantic_forward_last(&se, 1, &mut sem_cache).unwrap();
            h_steps.push(h_cur.clone());
        }
        (h_prefill, h_steps, codes_out)
    }

    #[test]
    fn test_batched_backbone_left_pad_and_dedup_parity() {
        let cfg = mini_cfg(8);
        let model = CandleV3Turbo::new_synthetic_for_test(cfg.clone(), 12345).unwrap();
        let style_ids = [16usize, 17, 18];
        let sgs_id = 5usize;
        let audio_pad = 16i64;
        let heads = build_heads(&model, sgs_id, &style_ids);

        let lens = [5usize, 13, 21, 9];
        let styles: [[f32; 3]; 4] = [
            [1.0, 0.0, 0.0],
            [0.2, 0.5, 0.3],
            [0.0, 1.0, 0.0],
            [0.4, 0.4, 0.2],
        ];
        let anchors: [Option<Vec<f32>>; 4] = [
            Some(vec![0.3, -0.2, 0.5, 0.1, -0.4, 0.7, 0.2, -0.1]),
            Some(vec![-0.6, 0.4, 0.2, -0.3, 0.5, -0.1, 0.8, 0.2]),
            None,
            Some(vec![0.1, 0.9, -0.5, 0.3, 0.2, -0.7, 0.4, 0.6]),
        ];
        let rows: Vec<Vec<Vec<i64>>> = lens
            .iter()
            .enumerate()
            .map(|(i, &l)| make_rows(l, 700 + i as u64, audio_pad, cfg.n_vq))
            .collect();

        // 1. Compare prefill h_last + 6 greedy decode steps against 4 separate B=1 runs.
        let greedy_sp = BatchedRowSampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            repetition_window: 0,
            min_frames: 6,
            max_frames: 6,
        };
        let mut runner = BatchedTurboRunner::new(&model, heads, 4, 0, false).unwrap();
        let items: Vec<BatchedPromptItem> = (0..4)
            .map(|i| BatchedPromptItem {
                rows: rows[i].clone(),
                anchor_f32: anchors[i].clone(),
                style_weights: styles[i],
                sampling: greedy_sp,
                seed_rngs: vec![StdRng::seed_from_u64(42 + i as u64)],
            })
            .collect();
        let mut job = runner.start_batch_job(&model, &items, audio_pad).unwrap();

        let h_prefill_batched = runner
            .batch_state
            .last_hidden
            .narrow(0, 0, 4)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let mut max_abs_diff = 0.0f32;
        let mut ref_codes_all = Vec::with_capacity(4);
        let mut ref_h_steps_all = Vec::with_capacity(4);
        for i in 0..4 {
            let (hp, hs, rc) = greedy_ref_run(
                &model,
                &rows[i],
                anchors[i].as_deref(),
                &runner.heads,
                style_ids,
                styles[i],
                sgs_id as i64,
                audio_pad,
                6,
            );
            for k in 0..cfg.hidden_size {
                let d = (h_prefill_batched[i * cfg.hidden_size + k] - hp[k]).abs();
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
            }
            ref_h_steps_all.push(hs);
            ref_codes_all.push(rc);
        }
        assert!(
            max_abs_diff < 1e-4,
            "prefill h_last max_abs_diff={max_abs_diff} >= 1e-4"
        );

        for step in 0..6 {
            runner.step_batch_job(&model, &mut job, 1).unwrap();
            let h_step_b = runner
                .batch_state
                .last_hidden
                .narrow(0, 0, 4)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for i in 0..4 {
                for k in 0..cfg.hidden_size {
                    let d = (h_step_b[i * cfg.hidden_size + k] - ref_h_steps_all[i][step][k]).abs();
                    if d > max_abs_diff {
                        max_abs_diff = d;
                    }
                }
            }
        }
        assert!(
            max_abs_diff < 1e-4,
            "decode h_last max_abs_diff={max_abs_diff} >= 1e-4"
        );
        let batched_codes = runner.finish_batch_job(&job).unwrap();
        assert_eq!(batched_codes, ref_codes_all);

        // 2. Verify 4x prefill deduplication matches non-deduplicated B=4.
        let stoch_sp = BatchedRowSampling {
            temperature: 0.85,
            top_k: 16,
            top_p: 0.92,
            repetition_penalty: 1.2,
            repetition_window: 8,
            min_frames: 6,
            max_frames: 6,
        };
        let dedup_items = vec![
            BatchedPromptItem {
                rows: rows[0].clone(),
                anchor_f32: anchors[0].clone(),
                style_weights: styles[0],
                sampling: stoch_sp,
                seed_rngs: vec![StdRng::seed_from_u64(101), StdRng::seed_from_u64(102)],
            },
            BatchedPromptItem {
                rows: rows[1].clone(),
                anchor_f32: anchors[1].clone(),
                style_weights: styles[1],
                sampling: stoch_sp,
                seed_rngs: vec![StdRng::seed_from_u64(103), StdRng::seed_from_u64(104)],
            },
        ];
        let full_items = vec![
            BatchedPromptItem {
                rows: rows[0].clone(),
                anchor_f32: anchors[0].clone(),
                style_weights: styles[0],
                sampling: stoch_sp,
                seed_rngs: vec![StdRng::seed_from_u64(101)],
            },
            BatchedPromptItem {
                rows: rows[0].clone(),
                anchor_f32: anchors[0].clone(),
                style_weights: styles[0],
                sampling: stoch_sp,
                seed_rngs: vec![StdRng::seed_from_u64(102)],
            },
            BatchedPromptItem {
                rows: rows[1].clone(),
                anchor_f32: anchors[1].clone(),
                style_weights: styles[1],
                sampling: stoch_sp,
                seed_rngs: vec![StdRng::seed_from_u64(103)],
            },
            BatchedPromptItem {
                rows: rows[1].clone(),
                anchor_f32: anchors[1].clone(),
                style_weights: styles[1],
                sampling: stoch_sp,
                seed_rngs: vec![StdRng::seed_from_u64(104)],
            },
        ];
        let dedup_codes = runner
            .generate_batch_to_completion(&model, &dedup_items, audio_pad)
            .unwrap();
        let full_codes = runner
            .generate_batch_to_completion(&model, &full_items, audio_pad)
            .unwrap();
        assert_eq!(dedup_codes, full_codes);

        // 3. Verify partial RoPE (rotary_dim = 4 < head_dim = 8) leaves pass-through slice intact.
        let p_model = CandleV3Turbo::new_synthetic_for_test(mini_cfg(4), 99).unwrap();
        let x = Tensor::from_vec((0..16).map(|i| i as f32 * 0.1).collect(), (1, 1, 2, 8), &Device::Cpu)
            .unwrap();
        let pos = Tensor::from_vec(vec![0u32, 3u32], (1, 2), &Device::Cpu).unwrap();
        let y = p_model.apply_batched_rope(&x, &pos).unwrap();
        let x_v = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let y_v = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for tok in 0..2 {
            for d_pass in 4..8 {
                assert!((x_v[tok * 8 + d_pass] - y_v[tok * 8 + d_pass]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_gpu_rep_history_3tier_sampler_eos_and_seed_invariance() {
        let dev = Device::Cpu;
        // 1. 3-tier `compute_channel_params` parity.
        let sp = BatchedRowSampling {
            temperature: 0.8,
            top_k: 50,
            top_p: 0.95,
            repetition_penalty: 1.5,
            repetition_window: 4,
            min_frames: 2,
            max_frames: 10,
        };
        let (t0, k0, p0, r0) = sp.compute_channel_params(0);
        assert!((t0 - 0.72).abs() < 1e-5 && k0 == 20 && (p0 - 0.92).abs() < 1e-5 && (r0 - 1.5).abs() < 1e-5);
        let (t2, k2, p2, r2) = sp.compute_channel_params(2);
        assert!((t2 - 0.544).abs() < 1e-5 && k2 == 12 && (p2 - 0.90).abs() < 1e-5 && (r2 - 1.0).abs() < 1e-5);
        let (t5, k5, p5, r5) = sp.compute_channel_params(5);
        assert!((t5 - 0.304).abs() < 1e-5 && k5 == 6 && (p5 - 0.85).abs() < 1e-5 && (r5 - 1.0).abs() < 1e-5);

        let sp_greedy = BatchedRowSampling {
            temperature: 0.0,
            ..sp
        };
        assert_eq!(sp_greedy.compute_channel_params(0).3, 1.5);
        assert_eq!(sp_greedy.compute_channel_params(1).3, 1.0);

        // 2. `GpuRepHistory` (rep_win = 4) positive & negative logit scaling + eviction.
        let sc = RvqSamplerConstants::new(8, &dev).unwrap();
        let bc = BucketConstants::new(1, 4, 8, 6, 32, 32, 16, &sc, DType::F32, &dev).unwrap();
        let hist = GpuRepHistory::new(1, 8, 16, &dev).unwrap();
        hist.reset_rows(0, 1, &[4], &[1.5]).unwrap();
        let active = Tensor::ones((1, 1), DType::U8, &dev).unwrap();
        for code in [1u32, 2, 3, 4, 5] {
            let c_t = Tensor::from_vec(vec![code], (1, 1), &dev).unwrap();
            hist.update(&c_t, &active, 1, &bc).unwrap();
        }
        // Window is 4, so code 1 must have been evicted while {2, 3, 4, 5} remain penalized!
        let logits_in = Tensor::from_vec(vec![2.0f32, 2.0, 2.0, -2.0, 2.0, 2.0, 0.0, 0.0], (1, 8), &dev).unwrap();
        let logits_out = hist
            .apply(&logits_in, 1, &bc)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!((logits_out[1] - 2.0).abs() < 1e-5, "evicted token 1 should be unpenalized");
        assert!((logits_out[2] - 2.0 / 1.5).abs() < 1e-5, "positive seen token 2 should divide");
        assert!((logits_out[3] - (-2.0 * 1.5)).abs() < 1e-5, "negative seen token 3 should multiply");
        assert!((logits_out[5] - 2.0 / 1.5).abs() < 1e-5, "recent token 5 should divide");

        // 3. Greedy sampling (`temp = 0.0`) with repetition penalty diverts away from seen top logit.
        let temp_g = Tensor::zeros((1, 1), DType::F32, &dev).unwrap();
        let topk_g = Tensor::zeros((1, 1), DType::U32, &dev).unwrap();
        let topp_g = Tensor::ones((1, 1), DType::F32, &dev).unwrap();
        let u_g = Tensor::from_vec(vec![0.5f32], (1, 1), &dev).unwrap();
        let pen_l = Tensor::from_vec(vec![0.0f32, 0.0, 2.1, 0.0, 0.0, 1.8, 0.0, 0.0], (1, 8), &dev).unwrap();
        let pen_l = hist.apply(&pen_l, 1, &bc).unwrap();
        // Token 2: 2.1 / 1.5 = 1.4, Token 5: 1.8 / 1.5 = 1.2 -> picks 2 unless token 2 penalized below 1.7!
        let picked = sample_channel_gpu(&pen_l, 0, &temp_g, &topk_g, &topp_g, &u_g, &sc, &bc)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(picked[0], 2);
        let pen_l2 = Tensor::from_vec(vec![0.0f32, 0.0, 2.1, 0.0, 0.0, 0.0, 1.6, 0.0], (1, 8), &dev).unwrap();
        let pen_l2 = hist.apply(&pen_l2, 1, &bc).unwrap();
        // Token 2 (seen): 2.1 / 1.5 = 1.4 < Token 6 (unseen): 1.6 -> picks 6!
        let picked2 = sample_channel_gpu(&pen_l2, 0, &temp_g, &topk_g, &topp_g, &u_g, &sc, &bc)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(picked2[0], 6);

        // 4. EOS detection via `slot0 -> text_head == eos_speech` (NOT `code_0 == 0`),
        //    ignoring EOS before `min_frames` and INCLUDING the EOS frame in `valid_len`.
        let cfg = mini_cfg(8);
        let model = CandleV3Turbo::new_synthetic_for_test(cfg.clone(), 555).unwrap();
        let eos_id = 6usize;
        let sgs_id = 5usize;
        let h = cfg.hidden_size;
        let heads = build_heads(&model, sgs_id, &[16, 17, 18]);
        let mut runner =
            BatchedTurboRunner::new_with_eos(&model, heads, 4, 0, eos_id as u32, false).unwrap();
        let r0_rows = make_rows(6, 11, 16, cfg.n_vq);
        let eos_sp = BatchedRowSampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            repetition_window: 0,
            min_frames: 3,
            max_frames: 10,
        };
        let eos_item = vec![BatchedPromptItem {
            rows: r0_rows,
            anchor_f32: None,
            style_weights: [1.0, 0.0, 0.0],
            sampling: eos_sp,
            seed_rngs: vec![StdRng::seed_from_u64(42)],
        }];
        // Dry-run 3 steps to record exact `slot0` vectors for frames 0, 1, 2.
        let mut dry_job = runner.start_batch_job(&model, &eos_item, 16).unwrap();
        let mut slot0_vecs: Vec<Vec<f32>> = Vec::with_capacity(3);
        for _ in 0..3 {
            let ac_k0: Vec<Tensor> = runner
                .batch_state
                .ac_k
                .iter()
                .map(|t| t.narrow(0, 0, 1).unwrap())
                .collect();
            let ac_v0: Vec<Tensor> = runner
                .batch_state
                .ac_v
                .iter()
                .map(|t| t.narrow(0, 0, 1).unwrap())
                .collect();
            let (s0, _) = model
                .acoustic_step0_batched(
                    &runner.batch_state.last_hidden.narrow(0, 0, 1).unwrap(),
                    &runner.heads.sgs_emb,
                    &ac_k0,
                    &ac_v0,
                )
                .unwrap();
            slot0_vecs.push(s0.flatten_all().unwrap().to_vec1::<f32>().unwrap());
            runner.step_batch_job(&model, &mut dry_job, 1).unwrap();
        }
        let dry_flat = runner
            .batch_state
            .all_codes
            .narrow(0, 0, 1)
            .unwrap()
            .narrow(1, 0, 3)
            .unwrap()
            .contiguous()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let dry_codes: Vec<Vec<i64>> = dry_flat
            .chunks_exact(cfg.n_vq)
            .map(|c| c.iter().map(|&v| v as i64).collect())
            .collect();
        // Fit a vector `w` with `dot(slot0_t, w) > 0.1` for all `t in 0..3` so `eos_id`
        // strictly wins `argmax_text_head(slot0)` on frames 0, 1, and 2 while leaving
        // `text_emb` and `sgs_emb` completely unchanged.
        let mut w = vec![0.0f32; h];
        for _ in 0..64 {
            let mut ok = true;
            for sv in &slot0_vecs {
                let d: f32 = sv.iter().zip(&w).map(|(a, b)| a * b).sum();
                if d <= 0.1 {
                    ok = false;
                    for (wk, &sk) in w.iter_mut().zip(sv) {
                        *wk += sk;
                    }
                }
            }
            if ok {
                break;
            }
        }
        for (ti, sv) in slot0_vecs.iter().enumerate() {
            let d: f32 = sv.iter().zip(&w).map(|(a, b)| a * b).sum();
            assert!(d > 0.0, "perceptron failed to separate slot0[{ti}] (dot={d})");
        }
        let mut head_mat = vec![0.0f32; h * model.text_vocab];
        for k in 0..h {
            head_mat[k * model.text_vocab + eos_id] = w[k];
        }
        runner.heads.text_head_t =
            Tensor::from_vec(head_mat, (h, model.text_vocab), &dev).unwrap();

        let mut eos_job = runner.start_batch_job(&model, &eos_item, 16).unwrap();
        runner.step_batch_job(&model, &mut eos_job, 10).unwrap();
        let eos_codes = runner.finish_batch_job(&eos_job).unwrap();
        assert_eq!(
            eos_codes[0].len(),
            3,
            "EOS must ignore frames 0..2 (< min_frames=3) and stop at frame 2 with valid_len=3 (EOS included)"
        );
        assert_eq!(eos_codes[0], dry_codes);

        // 5. `--seed 42` invariance across B=1 vs B=4 (target at index 2).
        let model2 = CandleV3Turbo::new_synthetic_for_test(cfg.clone(), 888).unwrap();
        let heads2 = build_heads(&model2, sgs_id, &[16, 17, 18]);
        let mut runner2 = BatchedTurboRunner::new(&model2, heads2, 4, 0, false).unwrap();
        let inv_sp = BatchedRowSampling {
            temperature: 0.9,
            top_k: 16,
            top_p: 0.92,
            repetition_penalty: 1.2,
            repetition_window: 8,
            min_frames: 8,
            max_frames: 8,
        };
        let target_rows = make_rows(11, 2026, 16, cfg.n_vq);
        let single_codes = runner2
            .generate_batch_to_completion(
                &model2,
                &[BatchedPromptItem {
                    rows: target_rows.clone(),
                    anchor_f32: Some(vec![0.2, -0.3, 0.5, 0.1, -0.2, 0.4, -0.1, 0.6]),
                    style_weights: [0.3, 0.4, 0.3],
                    sampling: inv_sp,
                    seed_rngs: vec![StdRng::seed_from_u64(42)],
                }],
                16,
            )
            .unwrap();
        let batch4_codes = runner2
            .generate_batch_to_completion(
                &model2,
                &[
                    BatchedPromptItem {
                        rows: make_rows(5, 1, 16, cfg.n_vq),
                        anchor_f32: None,
                        style_weights: [1.0, 0.0, 0.0],
                        sampling: inv_sp,
                        seed_rngs: vec![StdRng::seed_from_u64(7)],
                    },
                    BatchedPromptItem {
                        rows: make_rows(17, 2, 16, cfg.n_vq),
                        anchor_f32: Some(vec![-0.4, 0.2, 0.1, 0.7, -0.3, 0.5, 0.2, -0.6]),
                        style_weights: [0.0, 1.0, 0.0],
                        sampling: inv_sp,
                        seed_rngs: vec![StdRng::seed_from_u64(8)],
                    },
                    BatchedPromptItem {
                        rows: target_rows,
                        anchor_f32: Some(vec![0.2, -0.3, 0.5, 0.1, -0.2, 0.4, -0.1, 0.6]),
                        style_weights: [0.3, 0.4, 0.3],
                        sampling: inv_sp,
                        seed_rngs: vec![StdRng::seed_from_u64(42)],
                    },
                    BatchedPromptItem {
                        rows: make_rows(9, 4, 16, cfg.n_vq),
                        anchor_f32: None,
                        style_weights: [0.5, 0.0, 0.5],
                        sampling: inv_sp,
                        seed_rngs: vec![StdRng::seed_from_u64(9)],
                    },
                ],
                16,
            )
            .unwrap();
        assert_eq!(
            single_codes[0], batch4_codes[2],
            "seed 42 candidate must produce identical RVQ codes in B=1 and B=4"
        );
    }
}
