//! Native Rust `VieNeu-TTS-v3-Nano` engine (`pnnbao-ump/VieNeu-TTS-v3-Nano`,
//! 48M-parameter 24 kHz flow-matching ONNX model for low-resource CPU/VPS).
//!
//! Matches `vieneu/v3nano.py`:
//! - 4 core ONNX CPU sessions: `text_encoder.onnx`, `duration_predictor.onnx`,
//!   `vector_estimator.onnx`, `codec_decoder.onnx`
//! - Optional lazy cloning sessions: `codec_encoder.onnx`, `reference_encoder.onnx`
//!   (combined with shared `OnnxSpeakerEncoder` & optional `OnnxDenoiser`)
//! - Flow-matching Euler ODE solver with CFG (`cfg=3.0`, `steps=16`, `sway=0.0`, `speed=1.0`).

use flate2::read::DeflateDecoder;
use ort::{
    session::{Session, SessionInputValue, builder::GraphOptimizationLevel},
    value::Tensor,
};
use rand::{Rng, rngs::StdRng};
use regex::Regex;
use serde_json::Value;
use std::{
    collections::HashMap,
    f64::consts::PI,
    io::Read as _,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use crate::ort_runtime::get_ort_env;

pub const NANO_MODEL_REPO: &str = "pnnbao-ump/VieNeu-TTS-v3-Nano";
pub const NANO_SAMPLE_RATE: u32 = 24_000;
pub const VOICES_NANO_FALLBACK_URL: &str =
    "https://raw.githubusercontent.com/pnnbao97/VieNeu-TTS/main/src/vieneu/assets/voices_v3_nano.json";

pub const NANO_CORE_FILES: &[&str] = &[
    "config.json",
    "constants.npz",
    "text_encoder.onnx",
    "duration_predictor.onnx",
    "vector_estimator.onnx",
    "codec_decoder.onnx",
];

pub const NANO_CLONE_FILES: &[&str] = &[
    "speaker_encoder.onnx",
    "codec_encoder.onnx",
    "reference_encoder.onnx",
    "denoiser.onnx",
];

const MAX_CHUNK_SECONDS: f64 = 15.0;
const MIN_FRAMES: usize = 2;
const REF_SECONDS: f64 = 5.0;

// ============================================================================
// 1. General `.npz` / `.npy` Loader (STORED & DEFLATE, <f4 & <f8)
// ============================================================================

fn parse_npy_as_f32(bytes: &[u8]) -> Result<(Vec<usize>, Vec<f32>), String> {
    if bytes.len() < 12 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("Header .npy không hợp lệ.".to_string());
    }
    let major = bytes[6];
    let (hdr_text_start, hdr_len) = match major {
        1 => (10usize, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        2 | 3 => (
            12usize,
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
        ),
        _ => return Err(format!("Phiên bản .npy chưa hỗ trợ: {major}")),
    };
    let data_off = hdr_text_start + hdr_len;
    if data_off > bytes.len() {
        return Err("Độ dài header .npy vượt kích thước tệp.".to_string());
    }
    let hdr = std::str::from_utf8(&bytes[hdr_text_start..data_off])
        .map_err(|_| "Header .npy không phải UTF-8.".to_string())?;
    if hdr.contains("fortran_order': True") || hdr.contains("fortran_order\": True") {
        return Err("Không hỗ trợ fortran_order=True trong .npy.".to_string());
    }
    static SHAPE_RE: OnceLock<Regex> = OnceLock::new();
    let re = SHAPE_RE.get_or_init(|| Regex::new(r"shape['\x22]\s*:\s*\(([^)]*)\)").unwrap());
    let caps = re
        .captures(hdr)
        .ok_or_else(|| format!("Không phân tích được shape .npy: {hdr}"))?;
    let shape: Vec<usize> = caps[1]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| format!("Shape .npy lỗi: {s}")))
        .collect::<Result<Vec<_>, _>>()?;
    let count: usize = if shape.is_empty() {
        1
    } else {
        shape.iter().product()
    };
    let payload = &bytes[data_off..];
    if hdr.contains("<f4") || hdr.contains("|f4") {
        if payload.len() < count * 4 {
            return Err("Dữ liệu .npy <f4 bị thiếu byte.".to_string());
        }
        let vals = payload[..count * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((shape, vals))
    } else if hdr.contains("<f8") || hdr.contains("|f8") {
        if payload.len() < count * 8 {
            return Err("Dữ liệu .npy <f8 bị thiếu byte.".to_string());
        }
        let vals = payload[..count * 8]
            .chunks_exact(8)
            .map(|c| {
                f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
            })
            .collect();
        Ok((shape, vals))
    } else {
        Err(format!("Kiểu dữ liệu .npy chưa hỗ trợ: {hdr}"))
    }
}

pub fn read_npz_f32(path: &Path) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>, String> {
    let raw = std::fs::read(path)
        .map_err(|e| format!("Không đọc được {}: {e}", path.display()))?;
    read_npz_f32_bytes(&raw)
}

fn read_npz_f32_bytes(raw: &[u8]) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>, String> {
    if raw.len() < 22 {
        return Err("Tệp .npz quá nhỏ.".to_string());
    }
    let min_eocd = raw.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for p in (min_eocd..=raw.len() - 22).rev() {
        if &raw[p..p + 4] == b"PK\x05\x06" {
            eocd_pos = Some(p);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "Không tìm thấy ZIP EOCD trong .npz.".to_string())?;
    let total_entries = u16::from_le_bytes([raw[eocd + 10], raw[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        raw[eocd + 16],
        raw[eocd + 17],
        raw[eocd + 18],
        raw[eocd + 19],
    ]) as usize;

    let mut out = HashMap::with_capacity(total_entries);
    let mut pos = cd_offset;
    for _ in 0..total_entries {
        if pos + 46 > raw.len() || &raw[pos..pos + 4] != b"PK\x01\x02" {
            return Err("ZIP Central Directory lỗi trong .npz.".to_string());
        }
        let method = u16::from_le_bytes([raw[pos + 10], raw[pos + 11]]);
        let comp_size =
            u32::from_le_bytes([raw[pos + 20], raw[pos + 21], raw[pos + 22], raw[pos + 23]])
                as usize;
        let uncomp_size =
            u32::from_le_bytes([raw[pos + 24], raw[pos + 25], raw[pos + 26], raw[pos + 27]])
                as usize;
        let name_len = u16::from_le_bytes([raw[pos + 28], raw[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([raw[pos + 30], raw[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([raw[pos + 32], raw[pos + 33]]) as usize;
        let local_off =
            u32::from_le_bytes([raw[pos + 42], raw[pos + 43], raw[pos + 44], raw[pos + 45]])
                as usize;

        if pos + 46 + name_len > raw.len() {
            return Err("Tên mục ZIP trong .npz bị cắt.".to_string());
        }
        let name = String::from_utf8_lossy(&raw[pos + 46..pos + 46 + name_len]).into_owned();
        pos += 46 + name_len + extra_len + comment_len;

        if local_off + 30 > raw.len() || &raw[local_off..local_off + 4] != b"PK\x03\x04" {
            return Err(format!("Local header ZIP lỗi cho {name}."));
        }
        let l_name_len = u16::from_le_bytes([raw[local_off + 26], raw[local_off + 27]]) as usize;
        let l_extra_len = u16::from_le_bytes([raw[local_off + 28], raw[local_off + 29]]) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;

        let npy_bytes: Vec<u8> = match method {
            0 => {
                let sz = comp_size.max(uncomp_size);
                if data_start + sz > raw.len() {
                    return Err(format!("Dữ liệu {name} vượt ranh giới .npz."));
                }
                raw[data_start..data_start + sz].to_vec()
            }
            8 => {
                if data_start + comp_size > raw.len() {
                    return Err(format!("Dữ liệu deflate {name} vượt ranh giới .npz."));
                }
                let mut dec = DeflateDecoder::new(&raw[data_start..data_start + comp_size]);
                let mut buf = Vec::with_capacity(uncomp_size);
                dec.read_to_end(&mut buf)
                    .map_err(|e| format!("Giải nén deflate {name} lỗi: {e}"))?;
                buf
            }
            other => {
                return Err(format!(
                    "Phương thức nén ZIP {other} trong .npz chưa hỗ trợ ({name})."
                ));
            }
        };

        let key = name.trim_end_matches(".npy").to_string();
        if let Ok(parsed) = parse_npy_as_f32(&npy_bytes) {
            out.insert(key, parsed);
        }
    }
    Ok(out)
}

// ============================================================================
// 2. Nano Config & Helpers
// ============================================================================

#[derive(Debug, Clone)]
pub struct NanoConfig {
    pub vocab: HashMap<char, i64>,
    pub emotion_tags: Vec<(String, String)>,
    pub bos_id: i64,
    pub eos_id: i64,
    pub pad_id: i64,
    pub flow_fps: f64,
    pub group: usize,
    pub ref_max_frames: usize,
    pub latent_scale: f32,
    pub latent_mean: Option<Vec<f32>>,
    pub latent_std: Option<Vec<f32>>,
    pub sample_rate: u32,
}

impl NanoConfig {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Không đọc được {}: {e}", path.display()))?;
        let c: Value =
            serde_json::from_str(&raw).map_err(|e| format!("Nano config.json lỗi JSON: {e}"))?;
        let mut vocab = HashMap::new();
        if let Some(obj) = c.get("vocab").and_then(Value::as_object) {
            for (k, v) in obj {
                if let Some(id) = v.as_i64() {
                    let mut chars = k.chars();
                    if let (Some(ch), None) = (chars.next(), chars.next()) {
                        vocab.insert(ch, id);
                    }
                }
            }
        }
        let mut emotion_tags = Vec::new();
        if let Some(obj) = c.get("emotion_tags").and_then(Value::as_object) {
            for (k, v) in obj {
                if let Some(rep) = v.as_str() {
                    emotion_tags.push((k.clone(), rep.to_string()));
                }
            }
        }
        let parse_f32_arr = |k: &str| -> Option<Vec<f32>> {
            c.get(k)
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_f64).map(|x| x as f32).collect())
        };
        Ok(Self {
            vocab,
            emotion_tags,
            bos_id: c.get("bos_id").and_then(Value::as_i64).unwrap_or(1),
            eos_id: c.get("eos_id").and_then(Value::as_i64).unwrap_or(2),
            pad_id: c.get("pad_id").and_then(Value::as_i64).unwrap_or(0),
            flow_fps: c
                .get("flow_fps")
                .and_then(Value::as_f64)
                .unwrap_or(24_000.0 / 256.0 / 6.0),
            group: c.get("group").and_then(Value::as_u64).unwrap_or(6) as usize,
            ref_max_frames: c
                .get("ref_max_frames")
                .and_then(Value::as_u64)
                .unwrap_or(140) as usize,
            latent_scale: c
                .get("latent_scale")
                .and_then(Value::as_f64)
                .unwrap_or(0.25) as f32,
            latent_mean: parse_f32_arr("latent_mean"),
            latent_std: parse_f32_arr("latent_std"),
            sample_rate: c
                .get("sample_rate")
                .and_then(Value::as_u64)
                .unwrap_or(NANO_SAMPLE_RATE as u64) as u32,
        })
    }

    pub fn encode_phones(&self, phonemes: &str) -> Vec<i64> {
        let mut s = phonemes.to_string();
        for (tag, rep) in &self.emotion_tags {
            s = s.replace(tag, rep);
        }
        let mut ids = Vec::with_capacity(s.chars().count() + 2);
        ids.push(self.bos_id);
        for ch in s.chars() {
            if let Some(&id) = self.vocab.get(&ch) {
                ids.push(id);
            }
        }
        ids.push(self.eos_id);
        ids
    }
}

fn build_nano_cpu_session(root: &Path, model_path: &Path, threads: usize) -> Result<Session, String> {
    let env = get_ort_env(root)?;
    let intra = if threads > 0 {
        threads.min(8)
    } else {
        let n = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4);
        (n / 2).clamp(1, 8)
    };
    let mut builder = Session::builder(env)
        .map_err(|e| format!("Không tạo được ONNX SessionBuilder cho Nano: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("Lỗi cấu hình opt level Nano: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("Lỗi cấu hình inter_threads Nano: {e}"))?
        .with_intra_threads(intra)
        .map_err(|e| format!("Lỗi cấu hình intra_threads Nano: {e}"))?
        .with_intra_op_spinning(false)
        .map_err(|e| format!("Lỗi cấu hình allow_spinning Nano: {e}"))?;
    builder
        .commit_from_file(model_path)
        .map_err(|e| format!("Không nạp được ONNX Nano ({}): {e}", model_path.display()))
}

fn group_latent(z: &[f32], c: usize, t: usize, group: usize) -> (Vec<f32>, usize, usize) {
    // [1, C, T] -> pad T to multiple of group -> reshape (C, T/g, g) -> transpose (C, g, T/g) -> (C*g, T/g)
    let t_pad = t.div_ceil(group) * group;
    let t_out = t_pad / group;
    let c_out = c * group;
    let mut out = vec![0.0f32; c_out * t_out];
    for ch in 0..c {
        for ti in 0..t_out {
            for gi in 0..group {
                let src_t = ti * group + gi;
                let val = if src_t < t { z[ch * t + src_t] } else { 0.0 };
                let dst_c = ch * group + gi;
                out[dst_c * t_out + ti] = val;
            }
        }
    }
    (out, c_out, t_out)
}

/// Trims trailing silence and applies a short 5 ms fade-in / 10 ms fade-out (matching
/// `vieneu_utils.core_utils.trim_and_fade`).
pub fn trim_and_fade(mut wav: Vec<f32>, sr: u32) -> Vec<f32> {
    if wav.is_empty() {
        return wav;
    }
    let thresh = 0.003f32; // ~ -50 dB
    let win = ((0.01 * sr as f64) as usize).max(1);
    let n_win = wav.len() / win;
    if n_win > 2 {
        let mut last_active = 0usize;
        for w in 0..n_win {
            let s = w * win;
            let mean_abs = wav[s..s + win].iter().map(|x| x.abs()).sum::<f32>() / (win as f32);
            if mean_abs > thresh {
                last_active = w;
            }
        }
        let pad_tail = ((0.04 * sr as f64) as usize).max(win);
        let keep_end = ((last_active + 1) * win + pad_tail).min(wav.len());
        if keep_end > win {
            wav.truncate(keep_end);
        }
    }
    let fade_in = ((0.005 * sr as f64) as usize).min(wav.len());
    for i in 0..fade_in {
        wav[i] *= (i as f32) / (fade_in as f32);
    }
    let fade_out = ((0.010 * sr as f64) as usize).min(wav.len());
    let len = wav.len();
    for i in 0..fade_out {
        wav[len - 1 - i] *= (i as f32) / (fade_out as f32);
    }
    wav
}

fn sample_standard_normal(rng: &mut StdRng) -> f32 {
    let u1: f64 = (1.0 - rng.r#gen::<f64>()).clamp(1e-12, 1.0);
    let u2: f64 = rng.r#gen::<f64>();
    ((-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()) as f32
}

// ============================================================================
// 3. OnnxV3NanoEngine
// ============================================================================

pub struct OnnxV3NanoEngine {
    root: PathBuf,
    model_dir: PathBuf,
    threads: usize,
    pub cfg: NanoConfig,
    pub sample_rate: u32,
    null_spk: Vec<f32>,      // [192]
    null_style: Vec<f32>,    // [style_rows * style_cols]
    null_style_rows: usize,  // 50
    null_style_cols: usize,  // 256
    null_ctx: Vec<f32>,      // [2 * dim]
    null_ctx_shape: Vec<usize>,
    null_mask: Vec<bool>,    // [2]
    lat_mean: Option<Vec<f32>>,
    lat_std: Option<Vec<f32>>,
    lat_scale: f32,
    s_text: Session,
    s_dur: Session,
    s_ve: Session,
    s_dec: Session,
    s_codec_enc: Option<Session>,
    s_ref: Option<Session>,
}

impl OnnxV3NanoEngine {
    pub fn load(root: &Path, model_dir: &Path, threads: usize) -> Result<Self, String> {
        let cfg = NanoConfig::from_file(&model_dir.join("config.json"))?;
        let mut consts = read_npz_f32(&model_dir.join("constants.npz"))?;

        let (_, null_spk) = consts
            .remove("null_spk")
            .ok_or_else(|| "Thiếu null_spk trong constants.npz của v3-Nano.".to_string())?;
        let (ns_shape, null_style) = consts
            .remove("null_style")
            .ok_or_else(|| "Thiếu null_style trong constants.npz của v3-Nano.".to_string())?;
        if ns_shape.len() != 2 {
            return Err(format!("Shape null_style không hợp lệ: {ns_shape:?}"));
        }
        let (null_style_rows, null_style_cols) = (ns_shape[0], ns_shape[1]);

        let lat_mean = consts
            .remove("latent_mean")
            .map(|(_, v)| v)
            .or_else(|| cfg.latent_mean.clone());
        let lat_std = consts
            .remove("latent_std")
            .map(|(_, v)| v)
            .or_else(|| cfg.latent_std.clone());
        let lat_scale = consts
            .remove("latent_scale")
            .and_then(|(_, v)| v.first().copied())
            .unwrap_or(cfg.latent_scale);

        let mut s_text =
            build_nano_cpu_session(root, &model_dir.join("text_encoder.onnx"), threads)?;
        let s_dur =
            build_nano_cpu_session(root, &model_dir.join("duration_predictor.onnx"), threads)?;
        let s_ve =
            build_nano_cpu_session(root, &model_dir.join("vector_estimator.onnx"), threads)?;
        let s_dec =
            build_nano_cpu_session(root, &model_dir.join("codec_decoder.onnx"), threads)?;

        // Precompute unconditional text context once
        let null_ids = vec![cfg.bos_id, cfg.eos_id];
        let null_mask: Vec<bool> = null_ids.iter().map(|&id| id != cfg.pad_id).collect();
        let (null_ctx_shape, null_ctx) = {
            let t_ids = Tensor::from_array(([1usize, 2], null_ids))
                .map_err(|e| format!("Nano null_ids tensor lỗi: {e}"))?;
            let t_style = Tensor::from_array((
                [1usize, null_style_rows, null_style_cols],
                null_style.clone(),
            ))
            .map_err(|e| format!("Nano null_style tensor lỗi: {e}"))?;
            let outs = s_text
                .run(vec![
                    ("ids", SessionInputValue::from(t_ids)),
                    ("style", SessionInputValue::from(t_style)),
                ])
                .map_err(|e| format!("Lỗi chạy Nano text_encoder cho null_ctx: {e}"))?;
            let (nc_shape, nc_data) = outs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Lỗi đọc Nano null_ctx: {e}"))?;
            (
                nc_shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
                nc_data.to_vec(),
            )
        };

        let sample_rate = cfg.sample_rate;
        Ok(Self {
            root: root.to_path_buf(),
            model_dir: model_dir.to_path_buf(),
            threads,
            cfg,
            sample_rate,
            null_spk,
            null_style,
            null_style_rows,
            null_style_cols,
            null_ctx,
            null_ctx_shape,
            null_mask,
            lat_mean,
            lat_std,
            lat_scale,
            s_text,
            s_dur,
            s_ve,
            s_dec,
            s_codec_enc: None,
            s_ref: None,
        })
    }

    pub fn infer_chunk(
        &mut self,
        phonemes: &str,
        speaker_emb: &[f32],
        style_2d: &[Vec<f32>],
        steps: usize,
        cfg_scale: f32,
        sway: f32,
        speed: f32,
        rng: &mut StdRng,
    ) -> Result<Vec<f32>, String> {
        let style_rows = style_2d.len();
        let style_cols = style_2d.first().map(|r| r.len()).unwrap_or(0);
        if style_rows == 0 || style_cols == 0 {
            return Err("Giọng v3-Nano thiếu mảng style [50, 256].".to_string());
        }
        let mut style_flat = Vec::with_capacity(style_rows * style_cols);
        for r in style_2d {
            style_flat.extend_from_slice(r);
        }

        let ids = self.cfg.encode_phones(phonemes);
        let seq_len = ids.len();
        let mask: Vec<bool> = ids.iter().map(|&id| id != self.cfg.pad_id).collect();

        // 1. text_encoder(ids, style) -> ctx
        let (ctx_shape, ctx_data) = {
            let t_ids = Tensor::from_array(([1usize, seq_len], ids))
                .map_err(|e| format!("Nano ids tensor lỗi: {e}"))?;
            let t_style =
                Tensor::from_array(([1usize, style_rows, style_cols], style_flat.clone()))
                    .map_err(|e| format!("Nano style tensor lỗi: {e}"))?;
            let outs = self
                .s_text
                .run(vec![
                    ("ids", SessionInputValue::from(t_ids)),
                    ("style", SessionInputValue::from(t_style)),
                ])
                .map_err(|e| format!("Lỗi chạy Nano text_encoder: {e}"))?;
            let (sh, data) = outs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Lỗi đọc Nano ctx: {e}"))?;
            (
                sh.iter().map(|&d| d as usize).collect::<Vec<_>>(),
                data.to_vec(),
            )
        };

        // 2. duration_predictor(ctx, ctx_mask, spk) -> log_s
        let log_s = {
            let t_ctx = Tensor::from_array((ctx_shape.clone(), ctx_data.clone()))
                .map_err(|e| format!("Nano dur ctx tensor lỗi: {e}"))?;
            let t_mask = Tensor::from_array(([1usize, seq_len], mask.clone()))
                .map_err(|e| format!("Nano dur mask tensor lỗi: {e}"))?;
            let t_spk = Tensor::from_array(([1usize, speaker_emb.len()], speaker_emb.to_vec()))
                .map_err(|e| format!("Nano dur spk tensor lỗi: {e}"))?;
            let outs = self
                .s_dur
                .run(vec![
                    ("ctx", SessionInputValue::from(t_ctx)),
                    ("ctx_mask", SessionInputValue::from(t_mask)),
                    ("spk", SessionInputValue::from(t_spk)),
                ])
                .map_err(|e| format!("Lỗi chạy Nano duration_predictor: {e}"))?;
            let (_, data) = outs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Lỗi đọc Nano log_s: {e}"))?;
            data.first().copied().unwrap_or(0.0) as f64
        };

        let secs = (log_s.exp() / (speed.max(1e-3) as f64)).min(MAX_CHUNK_SECONDS);
        let t_frames = ((secs * self.cfg.flow_fps).round() as usize).max(MIN_FRAMES);

        // 3. Flow-matching Euler ODE sampling
        let latent_ch = 144usize;
        let mut x: Vec<f32> = (0..latent_ch * t_frames)
            .map(|_| sample_standard_normal(rng))
            .collect();

        let n_steps = steps.max(1);
        let sway_f = sway as f64;
        let tg: Vec<f64> = (0..=n_steps)
            .map(|i| {
                let u = (i as f64) / (n_steps as f64);
                u + sway_f * ((PI / 2.0 * u).cos() - 1.0 + u)
            })
            .collect();

        for i in 0..n_steps {
            let t_val = tg[i] as f32;
            let dt = (tg[i + 1] - tg[i]) as f32;

            let v_cond = {
                let t_x = Tensor::from_array(([1usize, latent_ch, t_frames], x.clone()))
                    .map_err(|e| format!("Nano ve x tensor lỗi: {e}"))?;
                let t_t = Tensor::from_array(([1usize], vec![t_val]))
                    .map_err(|e| format!("Nano ve t tensor lỗi: {e}"))?;
                let t_ctx = Tensor::from_array((ctx_shape.clone(), ctx_data.clone()))
                    .map_err(|e| format!("Nano ve ctx tensor lỗi: {e}"))?;
                let t_mask = Tensor::from_array(([1usize, seq_len], mask.clone()))
                    .map_err(|e| format!("Nano ve mask tensor lỗi: {e}"))?;
                let t_spk =
                    Tensor::from_array(([1usize, speaker_emb.len()], speaker_emb.to_vec()))
                        .map_err(|e| format!("Nano ve spk tensor lỗi: {e}"))?;
                let t_style =
                    Tensor::from_array(([1usize, style_rows, style_cols], style_flat.clone()))
                        .map_err(|e| format!("Nano ve style tensor lỗi: {e}"))?;
                let outs = self
                    .s_ve
                    .run(vec![
                        ("x", SessionInputValue::from(t_x)),
                        ("t", SessionInputValue::from(t_t)),
                        ("ctx", SessionInputValue::from(t_ctx)),
                        ("ctx_mask", SessionInputValue::from(t_mask)),
                        ("spk", SessionInputValue::from(t_spk)),
                        ("style", SessionInputValue::from(t_style)),
                    ])
                    .map_err(|e| format!("Lỗi chạy Nano vector_estimator step {i}: {e}"))?;
                let (_, data) = outs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Lỗi đọc Nano v_cond: {e}"))?;
                data.to_vec()
            };

            if cfg_scale > 0.0 {
                let v_uncond = {
                    let t_x = Tensor::from_array(([1usize, latent_ch, t_frames], x.clone()))
                        .map_err(|e| format!("Nano ve uncond x lỗi: {e}"))?;
                    let t_t = Tensor::from_array(([1usize], vec![t_val]))
                        .map_err(|e| format!("Nano ve uncond t lỗi: {e}"))?;
                    let t_ctx =
                        Tensor::from_array((self.null_ctx_shape.clone(), self.null_ctx.clone()))
                            .map_err(|e| format!("Nano ve null_ctx lỗi: {e}"))?;
                    let t_mask =
                        Tensor::from_array(([1usize, self.null_mask.len()], self.null_mask.clone()))
                            .map_err(|e| format!("Nano ve null_mask lỗi: {e}"))?;
                    let t_spk = Tensor::from_array((
                        [1usize, self.null_spk.len()],
                        self.null_spk.clone(),
                    ))
                    .map_err(|e| format!("Nano ve null_spk lỗi: {e}"))?;
                    let t_style = Tensor::from_array((
                        [1usize, self.null_style_rows, self.null_style_cols],
                        self.null_style.clone(),
                    ))
                    .map_err(|e| format!("Nano ve null_style lỗi: {e}"))?;
                    let outs = self
                        .s_ve
                        .run(vec![
                            ("x", SessionInputValue::from(t_x)),
                            ("t", SessionInputValue::from(t_t)),
                            ("ctx", SessionInputValue::from(t_ctx)),
                            ("ctx_mask", SessionInputValue::from(t_mask)),
                            ("spk", SessionInputValue::from(t_spk)),
                            ("style", SessionInputValue::from(t_style)),
                        ])
                        .map_err(|e| format!("Lỗi chạy Nano vector_estimator uncond {i}: {e}"))?;
                    let (_, data) = outs[0]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| format!("Lỗi đọc Nano v_uncond: {e}"))?;
                    data.to_vec()
                };
                for k in 0..x.len() {
                    let v = v_uncond[k] + cfg_scale * (v_cond[k] - v_uncond[k]);
                    x[k] += dt * v;
                }
            } else {
                for k in 0..x.len() {
                    x[k] += dt * v_cond[k];
                }
            }
        }

        // 4. codec_decoder(x) -> wav @ 24 kHz
        let wav = {
            let t_x = Tensor::from_array(([1usize, latent_ch, t_frames], x))
                .map_err(|e| format!("Nano decoder x tensor lỗi: {e}"))?;
            let outs = self
                .s_dec
                .run(vec![("x", SessionInputValue::from(t_x))])
                .map_err(|e| format!("Lỗi chạy Nano codec_decoder: {e}"))?;
            let (_, data) = outs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Lỗi đọc Nano wav: {e}"))?;
            data.iter().map(|&s| s.clamp(-1.0, 1.0)).collect::<Vec<f32>>()
        };

        Ok(trim_and_fade(wav, self.sample_rate))
    }

    /// Computes `[50, 256]` style tokens from a 24 kHz mono reference waveform (first 5 seconds)
    /// for zero-shot voice cloning on `v3-Nano`.
    pub fn extract_reference_style(&mut self, wav_24k: &[f32]) -> Result<Vec<Vec<f32>>, String> {
        let lat_mean = self.lat_mean.as_ref().ok_or_else(|| {
            "Thiếu latent_mean trong v3-Nano constants.npz — không thể clone giọng.".to_string()
        })?;
        let lat_std = self.lat_std.as_ref().ok_or_else(|| {
            "Thiếu latent_std trong v3-Nano constants.npz — không thể clone giọng.".to_string()
        })?;

        if self.s_codec_enc.is_none() {
            let ce_path = self.model_dir.join("codec_encoder.onnx");
            let re_path = self.model_dir.join("reference_encoder.onnx");
            if !ce_path.is_file() || !re_path.is_file() {
                return Err(format!(
                    "Tính năng nhân bản giọng (clone) trên v3-Nano cần `codec_encoder.onnx` và `reference_encoder.onnx` tại {}. Hãy chạy: vieneu download --model nano --with-clone",
                    self.model_dir.display()
                ));
            }
            self.s_codec_enc = Some(build_nano_cpu_session(&self.root, &ce_path, self.threads)?);
            self.s_ref = Some(build_nano_cpu_session(&self.root, &re_path, self.threads)?);
        }

        let max_samples = (self.sample_rate as f64 * REF_SECONDS) as usize;
        let clip = &wav_24k[..wav_24k.len().min(max_samples)];

        let (mu_c, mu_t, mu_data) = {
            let s_enc = self.s_codec_enc.as_mut().unwrap();
            let in_name = s_enc
                .inputs()
                .first()
                .map(|i| i.name().to_string())
                .unwrap_or_else(|| "audio".to_string());
            let t_wav = Tensor::from_array(([1usize, 1, clip.len()], clip.to_vec()))
                .map_err(|e| format!("Nano codec_encoder input lỗi: {e}"))?;
            let outs = s_enc
                .run(vec![(in_name, SessionInputValue::from(t_wav))])
                .map_err(|e| format!("Lỗi chạy Nano codec_encoder.onnx: {e}"))?;
            let (sh, data) = outs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Lỗi đọc mu từ Nano codec_encoder: {e}"))?;
            if sh.len() != 3 {
                return Err(format!("Shape mu từ Nano codec_encoder không hợp lệ: {sh:?}"));
            }
            (sh[1] as usize, sh[2] as usize, data.to_vec())
        };

        let mut z = vec![0.0f32; mu_c * mu_t];
        for c in 0..mu_c {
            let mean = lat_mean.get(c).copied().unwrap_or(0.0);
            let std = lat_std.get(c).copied().unwrap_or(1.0).max(1e-8);
            for t in 0..mu_t {
                z[c * mu_t + t] = (mu_data[c * mu_t + t] - mean) / std * self.lat_scale;
            }
        }

        let (grouped, g_c, g_t) = group_latent(&z, mu_c, mu_t, self.cfg.group);
        let max_t = ((REF_SECONDS * self.cfg.flow_fps) as usize)
            .min(self.cfg.ref_max_frames)
            .min(g_t);
        let mut cropped = vec![0.0f32; g_c * max_t];
        for c in 0..g_c {
            cropped[c * max_t..(c + 1) * max_t]
                .copy_from_slice(&grouped[c * g_t..c * g_t + max_t]);
        }

        let s_ref = self.s_ref.as_mut().unwrap();
        let t_ref = Tensor::from_array(([1usize, g_c, max_t], cropped))
            .map_err(|e| format!("Nano reference_encoder input lỗi: {e}"))?;
        let t_mask = Tensor::from_array(([1usize, max_t], vec![true; max_t]))
            .map_err(|e| format!("Nano reference_encoder mask lỗi: {e}"))?;
        let outs = s_ref
            .run(vec![
                ("ref", SessionInputValue::from(t_ref)),
                ("ref_mask", SessionInputValue::from(t_mask)),
            ])
            .map_err(|e| format!("Lỗi chạy Nano reference_encoder.onnx: {e}"))?;
        let (sh, data) = outs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Lỗi đọc style từ Nano reference_encoder: {e}"))?;
        if sh.len() != 3 {
            return Err(format!("Shape style từ Nano reference_encoder lỗi: {sh:?}"));
        }
        let rows = sh[1] as usize;
        let cols = sh[2] as usize;
        let mut style_2d = Vec::with_capacity(rows);
        for r in 0..rows {
            style_2d.push(data[r * cols..(r + 1) * cols].to_vec());
        }
        Ok(style_2d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nano_encode_phones_replaces_emotions_and_skips_oov() {
        let mut vocab = HashMap::new();
        vocab.insert('a', 15);
        vocab.insert(' ', 3);
        vocab.insert('①', 72);
        let cfg = NanoConfig {
            vocab,
            emotion_tags: vec![("<|emotion_1|>".to_string(), "①".to_string())],
            bos_id: 1,
            eos_id: 2,
            pad_id: 0,
            flow_fps: 15.625,
            group: 6,
            ref_max_frames: 140,
            latent_scale: 0.25,
            latent_mean: None,
            latent_std: None,
            sample_rate: 24_000,
        };
        let ids = cfg.encode_phones("a <|emotion_1|> Ω");
        assert_eq!(ids, vec![1, 15, 3, 72, 3, 2]);
    }

    #[test]
    fn group_latent_pads_and_transposes_correctly() {
        // C=2, T=3, group=2 -> padded T=4 -> t_out=2, c_out=4
        let z = vec![
            1.0, 2.0, 3.0, // ch 0
            4.0, 5.0, 6.0, // ch 1
        ];
        let (out, c_out, t_out) = group_latent(&z, 2, 3, 2);
        assert_eq!((c_out, t_out), (4, 2));
        // ch0_g0: [1, 3], ch0_g1: [2, 0], ch1_g0: [4, 6], ch1_g1: [5, 0]
        assert_eq!(out, vec![1.0, 3.0, 2.0, 0.0, 4.0, 6.0, 5.0, 0.0]);
    }
}
