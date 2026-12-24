//! Pure-Rust loader for `audiocpp` packed GGUF v3 files and shared `Candle` weight
//! abstractions (`WeightStore` + `CandleLinear`).
//!
//! `pnnbao-ump/VieNeu-TTS-v3-Turbo/gguf/vieneu-v3-turbo-q8_0.gguf` (179 MB) and
//! `vieneu-v3-turbo-bf16.gguf` (278 MB) use `general.architecture = "audiocpp"` which
//! packs:
//! - Both `model_weights/*` (165 VieNeu v3-Turbo tensors) and
//!   `speech_tokenizer_weights/*` (374 MOSS-Audio-Tokenizer-Nano tensors),
//! - Full canonical tensor names in KV `audiocpp.tensor_names` (resolving `_audiocpp.<idx>`
//!   aliases used when a tensor name exceeds GGUF's 63-byte limit),
//! - Original PyTorch tensor shapes in `audiocpp.tensor_ranks` + `audiocpp.tensor_shapes`,
//! - Embedded JSON configs (`config.json`, `speech_tokenizer/config.json`, `tokenizer.json`)
//!   in `audiocpp.embedded_files.{names, offsets, data}`.

use candle_core::{
    DType, Device, Module, Shape, Tensor,
    quantized::{GgmlDType, QMatMul, QStorage, QTensor},
};
use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors};
use std::{borrow::Cow, collections::HashMap, path::Path};

// ============================================================================
// 1. Shared CandleLinear (Dense or Quantized Q8_0 MatMul)
// ============================================================================

#[derive(Debug)]
pub enum CandleLinear {
    Dense {
        /// `[out, in]`, contiguous. `forward` multiplies by the transposed *view*: the CPU
        /// `gemm` and Accelerate backends take strides, so no second `[in, out]` copy of
        /// every weight matrix is kept in memory.
        weight: Tensor,
        bias: Option<Tensor>, // [out]
    },
    Quantized {
        qmatmul: QMatMul,     // [out, in] QTensor
        bias: Option<Tensor>, // [out] in F32
    },
}

impl CandleLinear {
    pub fn from_dense(weight: Tensor, bias: Option<Tensor>) -> Result<Self, String> {
        let weight = weight
            .contiguous()
            .map_err(|e| format!("CandleLinear contiguous lỗi: {e}"))?;
        if weight.rank() != 2 {
            return Err(format!(
                "CandleLinear cần weight 2 chiều, nhận {:?}",
                weight.dims()
            ));
        }
        Ok(Self::Dense { weight, bias })
    }

    pub fn from_qtensor(qtensor: QTensor, bias: Option<Tensor>) -> Result<Self, String> {
        let qmatmul = QMatMul::from_qtensor(qtensor)
            .map_err(|e| format!("CandleLinear QMatMul lỗi: {e}"))?;
        let bias = match bias {
            Some(b) => Some(
                b.to_dtype(DType::F32)
                    .map_err(|e| format!("CandleLinear bias cast lỗi: {e}"))?,
            ),
            None => None,
        };
        Ok(Self::Quantized { qmatmul, bias })
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::Dense { weight, bias } => {
                let weight_t = &weight.t()?;
                let target_dtype = weight_t.dtype();
                let x_in = if x.dtype() != target_dtype {
                    x.to_dtype(target_dtype)?
                } else {
                    x.clone()
                };
                let dims = x_in.dims();
                let out = if dims.len() == 2 {
                    x_in.matmul(weight_t)?
                } else {
                    let last = *dims.last().unwrap_or(&1);
                    let leading: usize = dims[..dims.len() - 1].iter().product();
                    let out_features = weight_t.dim(1)?;
                    let x2d = x_in.reshape((leading, last))?;
                    let y2d = x2d.matmul(weight_t)?;
                    let mut out_shape = dims[..dims.len() - 1].to_vec();
                    out_shape.push(out_features);
                    y2d.reshape(out_shape)?
                };
                if let Some(b) = bias {
                    out.broadcast_add(b)
                } else {
                    Ok(out)
                }
            }
            Self::Quantized { qmatmul, bias } => {
                if x.device().is_cuda() {
                    // `QCudaStorage` requires contiguous inputs and natively supports BF16/F16/F32.
                    let x_in = x.contiguous()?;
                    let mut out = qmatmul.forward(&x_in)?;
                    if let Some(b) = bias {
                        let b_in = if b.dtype() != out.dtype() {
                            b.to_dtype(out.dtype())?
                        } else {
                            b.clone()
                        };
                        out = out.broadcast_add(&b_in)?;
                    }
                    Ok(out)
                } else {
                    // CPU and Metal `QStorage` require contiguous F32 for M > 1.
                    let orig_dtype = x.dtype();
                    let x_f32 = if orig_dtype != DType::F32 {
                        x.to_dtype(DType::F32)?.contiguous()?
                    } else {
                        x.contiguous()?
                    };
                    let mut out = qmatmul.forward(&x_f32)?;
                    if let Some(b) = bias {
                        out = out.broadcast_add(b)?;
                    }
                    if orig_dtype != DType::F32 {
                        out.to_dtype(orig_dtype)
                    } else {
                        Ok(out)
                    }
                }
            }
        }
    }

    /// Input feature dimension (`in_features`) when statically known.
    pub fn in_features(&self) -> Option<usize> {
        match self {
            Self::Dense { weight, .. } => weight.dim(1).ok(),
            Self::Quantized {
                qmatmul: QMatMul::QTensor(qt),
                ..
            } => qt.shape().dims().get(1).copied(),
            Self::Quantized { .. } => None,
        }
    }

    /// Pre-allocates Candle's global per-device `fast_mmvq` / `fast_mmq` CUDA scratch
    /// workspaces up to `max_tokens` so pointers captured inside CUDA Graphs never dangle.
    pub fn warm_cuda_workspace(
        &self,
        max_tokens: usize,
        in_dim: usize,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<()> {
        if self.is_quantized() && device.is_cuda() {
            let dummy_small = Tensor::zeros((8, in_dim), dtype, device)?;
            let _ = self.forward(&dummy_small)?;
            let dummy_large = Tensor::zeros((max_tokens.max(16), in_dim), dtype, device)?;
            let _ = self.forward(&dummy_large)?;
        }
        Ok(())
    }

    /// The `[out, in]` FP32-capable dense weight when this layer has no bias and is not
    /// quantized (used by the host FP32 decode kernels).
    pub fn dense_weight_no_bias(&self) -> Option<&Tensor> {
        match self {
            Self::Dense {
                weight, bias: None, ..
            } => Some(weight),
            _ => None,
        }
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::Quantized { .. })
    }
}

// ============================================================================
// 2. WeightStore Abstraction (SafeTensors or AudiocppGguf)
// ============================================================================

pub enum WeightStore<'a> {
    SafeTensors {
        st: SafeTensors<'a>,
        prefix: String,
    },
    Gguf {
        gguf: &'a AudiocppGguf,
        prefix: String,
    },
}

impl<'a> WeightStore<'a> {
    pub fn from_safetensors(st: SafeTensors<'a>, prefix: impl Into<String>) -> Self {
        Self::SafeTensors {
            st,
            prefix: prefix.into(),
        }
    }

    pub fn from_gguf(gguf: &'a AudiocppGguf, prefix: impl Into<String>) -> Self {
        Self::Gguf {
            gguf,
            prefix: prefix.into(),
        }
    }

    fn full_name(&self, name: &str) -> String {
        let prefix = match self {
            Self::SafeTensors { prefix, .. } | Self::Gguf { prefix, .. } => prefix.as_str(),
        };
        if prefix.is_empty() {
            name.to_string()
        } else {
            format!("{prefix}{name}")
        }
    }

    pub fn contains(&self, name: &str) -> bool {
        let key = self.full_name(name);
        match self {
            Self::SafeTensors { st, .. } => st.tensor(&key).is_ok(),
            Self::Gguf { gguf, .. } => gguf.contains_tensor(&key),
        }
    }

    pub fn load_tensor(
        &self,
        name: &str,
        device: &Device,
        target_dtype: DType,
    ) -> Result<Tensor, String> {
        let key = self.full_name(name);
        match self {
            Self::SafeTensors { st, .. } => load_safetensor_as(st, &key, device, target_dtype),
            Self::Gguf { gguf, .. } => gguf.load_dense_tensor(&key, device, target_dtype),
        }
    }

    pub fn load_linear(
        &self,
        weight_name: &str,
        bias_name: Option<&str>,
        device: &Device,
        target_dtype: DType,
    ) -> Result<CandleLinear, String> {
        let bias = match bias_name {
            Some(bn) if self.contains(bn) => Some(self.load_tensor(bn, device, target_dtype)?),
            Some(bn) => return Err(format!("Thiếu tensor bias `{bn}`")),
            None => None,
        };
        let key = self.full_name(weight_name);
        match self {
            Self::SafeTensors { st, .. } => {
                let w = load_safetensor_as(st, &key, device, target_dtype)?;
                CandleLinear::from_dense(w, bias)
            }
            Self::Gguf { gguf, .. } => gguf.load_linear(&key, bias, device, target_dtype),
        }
    }
}

pub fn load_safetensor_as(
    st: &SafeTensors<'_>,
    name: &str,
    device: &Device,
    target_dtype: DType,
) -> Result<Tensor, String> {
    let view = st
        .tensor(name)
        .map_err(|e| format!("Thiếu tensor `{name}` trong safetensors: {e}"))?;
    let shape: Vec<usize> = view.shape().to_vec();
    let bytes = view.data();
    let raw_tensor = match view.dtype() {
        StDtype::F32 => {
            let vals: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Tensor::from_vec(vals, shape.as_slice(), device)
        }
        StDtype::BF16 => {
            if target_dtype == DType::BF16 {
                let vals: Vec<bf16> = bytes
                    .chunks_exact(2)
                    .map(|c| bf16::from_le_bytes([c[0], c[1]]))
                    .collect();
                Tensor::from_vec(vals, shape.as_slice(), device)
            } else {
                let vals: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect();
                Tensor::from_vec(vals, shape.as_slice(), device)
            }
        }
        StDtype::F16 => {
            if target_dtype == DType::F16 {
                let vals: Vec<f16> = bytes
                    .chunks_exact(2)
                    .map(|c| f16::from_le_bytes([c[0], c[1]]))
                    .collect();
                Tensor::from_vec(vals, shape.as_slice(), device)
            } else {
                let vals: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect();
                Tensor::from_vec(vals, shape.as_slice(), device)
            }
        }
        other => {
            return Err(format!(
                "Kiểu dữ liệu safetensors chưa hỗ trợ cho `{name}`: {other:?}"
            ));
        }
    }
    .map_err(|e| format!("Không tạo được Candle Tensor cho `{name}`: {e}"))?;

    if raw_tensor.dtype() != target_dtype {
        raw_tensor
            .to_dtype(target_dtype)
            .map_err(|e| format!("Lỗi chuyển dtype `{name}` sang {target_dtype:?}: {e}"))
    } else {
        Ok(raw_tensor)
    }
}

// ============================================================================
// 3. `audiocpp` Packed GGUF v3 Parser
// ============================================================================

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Bytes(Vec<u8>),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::U8(v) => Some(*v as usize),
            Self::U16(v) => Some(*v as usize),
            Self::U32(v) => Some(*v as usize),
            Self::U64(v) => usize::try_from(*v).ok(),
            Self::I32(v) if *v >= 0 => Some(*v as usize),
            Self::I64(v) if *v >= 0 => usize::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_str_vec(&self) -> Option<Vec<String>> {
        match self {
            Self::Array(items) => items
                .iter()
                .map(|v| v.as_str().map(str::to_string))
                .collect(),
            _ => None,
        }
    }

    fn as_usize_vec(&self) -> Option<Vec<usize>> {
        match self {
            Self::Array(items) => items.iter().map(Self::as_usize).collect(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorEntry {
    pub shape: Vec<usize>,
    pub ggml_type: u32,
    pub byte_offset: usize,
    pub byte_len: usize,
}

pub struct AudiocppGguf {
    raw: Vec<u8>,
    pub architecture: String,
    pub weight_type: String,
    pub embedded_files: HashMap<String, Vec<u8>>,
    pub tensors: HashMap<String, GgufTensorEntry>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos.checked_add(n).is_none_or(|end| end > self.buf.len()) {
            return Err(format!(
                "GGUF bị cắt tại offset {} (cần thêm {n} byte, tổng {}).",
                self.pos,
                self.buf.len()
            ));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_bytes(1)?[0] as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| "Độ dài chuỗi GGUF vượt giới hạn.".to_string())?;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| format!("Chuỗi GGUF không phải UTF-8 hợp lệ: {e}"))
    }

    fn read_value(&mut self, val_type: u32) -> Result<GgufValue, String> {
        match val_type {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::Str(self.read_str()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = usize::try_from(self.read_u64()?)
                    .map_err(|_| "Độ dài mảng GGUF vượt giới hạn.".to_string())?;
                if elem_type == 0 {
                    let bytes = self.read_bytes(len)?;
                    return Ok(GgufValue::Bytes(bytes.to_vec()));
                }
                let mut items = Vec::with_capacity(len.min(65_536));
                for _ in 0..len {
                    items.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(items))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(format!("Kiểu giá trị KV GGUF chưa hỗ trợ: {other}")),
        }
    }
}

fn ggml_tensor_byte_len(ggml_type: u32, elem_count: usize) -> Result<usize, String> {
    match ggml_type {
        0 => Ok(elem_count * 4),  // F32
        1 => Ok(elem_count * 2),  // F16
        30 => Ok(elem_count * 2), // BF16
        8 => {
            // Q8_0: 32 elems per block, 34 bytes per block (f16 scale + 32 i8)
            if elem_count % 32 != 0 {
                return Err(format!(
                    "Tensor Q8_0 có số phần tử {elem_count} không chia hết cho 32."
                ));
            }
            Ok((elem_count / 32) * 34)
        }
        other => Err(format!("Kiểu ggml_type={other} chưa được hỗ trợ.")),
    }
}

pub fn dequantize_q8_0_to_f32(raw: &[u8], elem_count: usize) -> Result<Vec<f32>, String> {
    if elem_count % 32 != 0 {
        return Err(format!(
            "Q8_0 yêu cầu số phần tử chia hết cho 32, nhận {elem_count}."
        ));
    }
    let blocks = elem_count / 32;
    let needed = blocks * 34;
    if raw.len() < needed {
        return Err(format!(
            "Dữ liệu Q8_0 bị thiếu byte: cần {needed}, có {}.",
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(elem_count);
    for b in 0..blocks {
        let off = b * 34;
        let d = f16::from_le_bytes([raw[off], raw[off + 1]]).to_f32();
        for j in 0..32 {
            let q = raw[off + 2 + j] as i8;
            out.push(d * (q as f32));
        }
    }
    Ok(out)
}

impl AudiocppGguf {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path)
            .map_err(|e| format!("Không đọc được tệp GGUF {}: {e}", path.display()))?;
        Self::from_bytes(raw)
    }

    pub fn from_bytes(raw: Vec<u8>) -> Result<Self, String> {
        let (architecture, weight_type, embedded_files, tensors) = {
            let mut cur = Cursor::new(&raw);
            let magic = cur.read_bytes(4)?;
            if magic != b"GGUF" {
                return Err("Tệp không có magic header GGUF hợp lệ.".to_string());
            }
            let version = cur.read_u32()?;
            if version < 2 || version > 3 {
                return Err(format!("Phiên bản GGUF v{version} chưa được hỗ trợ."));
            }
            let n_tensors = usize::try_from(cur.read_u64()?)
                .map_err(|_| "Số tensor GGUF vượt giới hạn.".to_string())?;
            let n_kv = usize::try_from(cur.read_u64()?)
                .map_err(|_| "Số cặp KV GGUF vượt giới hạn.".to_string())?;

            let mut kv: HashMap<String, GgufValue> = HashMap::with_capacity(n_kv);
            for _ in 0..n_kv {
                let k = cur.read_str()?;
                let vt = cur.read_u32()?;
                let v = cur.read_value(vt)?;
                kv.insert(k, v);
            }

            let architecture = kv
                .get("general.architecture")
                .and_then(GgufValue::as_str)
                .unwrap_or("unknown")
                .to_string();
            let weight_type = kv
                .get("audiocpp.weight_type")
                .and_then(GgufValue::as_str)
                .unwrap_or("unknown")
                .to_string();
            let alignment = kv
                .get("general.alignment")
                .and_then(GgufValue::as_usize)
                .filter(|&a| a > 0)
                .unwrap_or(32);

            let mut embedded_files = HashMap::new();
            if let (Some(names), Some(offsets), Some(GgufValue::Bytes(blob))) = (
                kv.get("audiocpp.embedded_files.names")
                    .and_then(GgufValue::as_str_vec),
                kv.get("audiocpp.embedded_files.offsets")
                    .and_then(GgufValue::as_usize_vec),
                kv.get("audiocpp.embedded_files.data"),
            ) {
                for (i, fname) in names.into_iter().enumerate() {
                    if i + 1 < offsets.len() {
                        let start = offsets[i];
                        let end = offsets[i + 1];
                        if start <= end && end <= blob.len() {
                            embedded_files.insert(fname, blob[start..end].to_vec());
                        }
                    }
                }
            }

            let canonical_names = kv
                .get("audiocpp.tensor_names")
                .and_then(GgufValue::as_str_vec);
            let canonical_ranks = kv
                .get("audiocpp.tensor_ranks")
                .and_then(GgufValue::as_usize_vec);
            let canonical_shapes = kv
                .get("audiocpp.tensor_shapes")
                .and_then(GgufValue::as_usize_vec);

            struct RawTensorMeta {
                name: String,
                gguf_dims: Vec<usize>,
                ggml_type: u32,
                rel_offset: usize,
            }

            let mut raw_metas = Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let name = cur.read_str()?;
                let n_dims = cur.read_u32()? as usize;
                let mut gguf_dims = Vec::with_capacity(n_dims);
                for _ in 0..n_dims {
                    let d = usize::try_from(cur.read_u64()?)
                        .map_err(|_| "Kích thước chiều tensor GGUF vượt giới hạn.".to_string())?;
                    gguf_dims.push(d);
                }
                let ggml_type = cur.read_u32()?;
                let rel_offset = usize::try_from(cur.read_u64()?)
                    .map_err(|_| "Offset tensor GGUF vượt giới hạn.".to_string())?;
                raw_metas.push(RawTensorMeta {
                    name,
                    gguf_dims,
                    ggml_type,
                    rel_offset,
                });
            }

            let data_start = cur.pos.div_ceil(alignment) * alignment;

            let mut tensors = HashMap::with_capacity(n_tensors);
            let mut shape_cursor = 0usize;
            for (ti, meta) in raw_metas.into_iter().enumerate() {
                let full_name = canonical_names
                    .as_ref()
                    .and_then(|v| v.get(ti))
                    .cloned()
                    .unwrap_or(meta.name);

                let shape = if let (Some(ranks), Some(shapes)) =
                    (canonical_ranks.as_ref(), canonical_shapes.as_ref())
                {
                    if let Some(&r) = ranks.get(ti) {
                        if shape_cursor + r <= shapes.len() {
                            let s = shapes[shape_cursor..shape_cursor + r].to_vec();
                            shape_cursor += r;
                            s
                        } else {
                            let mut rev = meta.gguf_dims;
                            rev.reverse();
                            rev
                        }
                    } else {
                        let mut rev = meta.gguf_dims;
                        rev.reverse();
                        rev
                    }
                } else {
                    let mut rev = meta.gguf_dims;
                    rev.reverse();
                    rev
                };

                let elem_count: usize = shape.iter().copied().product();
                let byte_len = ggml_tensor_byte_len(meta.ggml_type, elem_count)?;
                let byte_offset = data_start
                    .checked_add(meta.rel_offset)
                    .ok_or_else(|| format!("Overflow offset cho tensor `{full_name}`."))?;
                if byte_offset + byte_len > raw.len() {
                    return Err(format!(
                        "Tensor `{full_name}` vượt ranh giới tệp GGUF ({byte_offset} + {byte_len} > {}).",
                        raw.len()
                    ));
                }
                tensors.insert(
                    full_name,
                    GgufTensorEntry {
                        shape,
                        ggml_type: meta.ggml_type,
                        byte_offset,
                        byte_len,
                    },
                );
            }

            (architecture, weight_type, embedded_files, tensors)
        };

        Ok(Self {
            raw,
            architecture,
            weight_type,
            embedded_files,
            tensors,
        })
    }

    pub fn embedded_file_utf8(&self, name: &str) -> Result<String, String> {
        let bytes = self
            .embedded_files
            .get(name)
            .ok_or_else(|| format!("Tệp GGUF thiếu tệp nhúng `{name}`."))?;
        String::from_utf8(bytes.clone())
            .map_err(|e| format!("Tệp nhúng `{name}` trong GGUF không phải UTF-8: {e}"))
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn load_dense_tensor(
        &self,
        name: &str,
        device: &Device,
        target_dtype: DType,
    ) -> Result<Tensor, String> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Thiếu tensor `{name}` trong GGUF."))?;
        let slice = &self.raw[entry.byte_offset..entry.byte_offset + entry.byte_len];
        let elem_count: usize = entry.shape.iter().copied().product();

        let tensor = match entry.ggml_type {
            0 => {
                let vals: Vec<f32> = slice
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Tensor::from_vec(vals, entry.shape.as_slice(), device)
            }
            1 => {
                if target_dtype == DType::F16 {
                    let vals: Vec<f16> = slice
                        .chunks_exact(2)
                        .map(|c| f16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    Tensor::from_vec(vals, entry.shape.as_slice(), device)
                } else {
                    let vals: Vec<f32> = slice
                        .chunks_exact(2)
                        .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect();
                    Tensor::from_vec(vals, entry.shape.as_slice(), device)
                }
            }
            30 => {
                if target_dtype == DType::BF16 {
                    let vals: Vec<bf16> = slice
                        .chunks_exact(2)
                        .map(|c| bf16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    Tensor::from_vec(vals, entry.shape.as_slice(), device)
                } else {
                    let vals: Vec<f32> = slice
                        .chunks_exact(2)
                        .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect();
                    Tensor::from_vec(vals, entry.shape.as_slice(), device)
                }
            }
            8 => {
                let vals = dequantize_q8_0_to_f32(slice, elem_count)?;
                Tensor::from_vec(vals, entry.shape.as_slice(), device)
            }
            other => {
                return Err(format!(
                    "ggml_type={other} chưa hỗ trợ khi giải nén tensor `{name}`."
                ));
            }
        }
        .map_err(|e| format!("Lỗi tạo tensor Candle `{name}` từ GGUF: {e}"))?;

        if tensor.dtype() != target_dtype {
            tensor
                .to_dtype(target_dtype)
                .map_err(|e| format!("Lỗi chuyển dtype `{name}` sang {target_dtype:?}: {e}"))
        } else {
            Ok(tensor)
        }
    }

    pub fn load_linear(
        &self,
        name: &str,
        bias: Option<Tensor>,
        device: &Device,
        target_dtype: DType,
    ) -> Result<CandleLinear, String> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Thiếu tensor linear `{name}` trong GGUF."))?;
        if entry.ggml_type == 8 && entry.shape.len() == 2 && entry.shape[1] % 32 == 0 {
            let slice = &self.raw[entry.byte_offset..entry.byte_offset + entry.byte_len];
            // Copy into u64-aligned buffer so CUDA/Metal `as_t_slice::<BlockQ8_0>` alignment
            // assertions never fail regardless of `raw` Vec alignment.
            let n_u64 = slice.len().div_ceil(8);
            let mut aligned_u64 = vec![0u64; n_u64];
            let aligned_bytes: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(aligned_u64.as_mut_ptr() as *mut u8, slice.len())
            };
            aligned_bytes.copy_from_slice(slice);

            if let Ok(qstorage) =
                QStorage::from_data(Cow::Borrowed(aligned_bytes), device, GgmlDType::Q8_0)
            {
                if let Ok(qtensor) = QTensor::new(qstorage, Shape::from_dims(&entry.shape)) {
                    if let Ok(lin) = CandleLinear::from_qtensor(qtensor, bias.clone()) {
                        return Ok(lin);
                    }
                }
            }
        }
        let w = self.load_dense_tensor(name, device, target_dtype)?;
        CandleLinear::from_dense(w, bias)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn audiocpp_gguf_parses_embedded_files_long_names_and_q8_matmul_parity() {
        // Build a synthetic audiocpp GGUF v3 with:
        // - 1 embedded file ("config.json")
        // - 1 Q8_0 [2, 32] weight tensor (shortened table name "_audiocpp.0")
        // - 1 BF16 [2] bias tensor
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&2u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&8u64.to_le_bytes()); // n_kv

        // 1. general.architecture = "audiocpp"
        push_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, "audiocpp");

        // 2. audiocpp.weight_type = "q8_0"
        push_gguf_str(&mut buf, "audiocpp.weight_type");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, "q8_0");

        // 3. audiocpp.embedded_files.names = ["config.json"]
        push_gguf_str(&mut buf, "audiocpp.embedded_files.names");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        push_gguf_str(&mut buf, "config.json");

        // 4. audiocpp.embedded_files.offsets = [0, 14]
        let cfg_bytes = br#"{"hidden":768}"#;
        push_gguf_str(&mut buf, "audiocpp.embedded_files.offsets");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&10u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&(cfg_bytes.len() as u64).to_le_bytes());

        // 5. audiocpp.embedded_files.data = bytes
        push_gguf_str(&mut buf, "audiocpp.embedded_files.data");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(cfg_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(cfg_bytes);

        // 6. audiocpp.tensor_names
        let full_w = "model_weights/semantic_backbone.layers.0.self_attn.very_long_q_proj.weight";
        let full_b = "model_weights/bias.weight";
        push_gguf_str(&mut buf, "audiocpp.tensor_names");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        push_gguf_str(&mut buf, full_w);
        push_gguf_str(&mut buf, full_b);

        // 7. audiocpp.tensor_ranks = [2, 1]
        push_gguf_str(&mut buf, "audiocpp.tensor_ranks");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());

        // 8. audiocpp.tensor_shapes = [2, 32, 2]
        push_gguf_str(&mut buf, "audiocpp.tensor_shapes");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&10u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());

        // Tensor table:
        // [0] _audiocpp.0, dims=[32, 2], type=8 (Q8_0), rel_off=0 (2 blocks = 68 bytes)
        push_gguf_str(&mut buf, "_audiocpp.0");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // [1] model_weights/bias.weight, dims=[2], type=30 (BF16), rel_off=96
        push_gguf_str(&mut buf, full_b);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&30u32.to_le_bytes());
        buf.extend_from_slice(&96u64.to_le_bytes());

        // Pad to 32-byte alignment
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        let data_start = buf.len();

        // Write Q8_0 data (2 rows x 32 cols = 2 blocks x 34 bytes = 68 bytes)
        let scale0 = f16::from_f32(0.25);
        buf.extend_from_slice(&scale0.to_le_bytes());
        for j in 0..32i8 {
            buf.push((j - 16) as u8);
        }
        let scale1 = f16::from_f32(0.5);
        buf.extend_from_slice(&scale1.to_le_bytes());
        for j in 0..32i8 {
            buf.push((j % 7 - 3) as u8);
        }

        // Pad to rel_off=96
        while buf.len() < data_start + 96 {
            buf.push(0);
        }
        // Write BF16 bias [1.5, -2.0]
        buf.extend_from_slice(&bf16::from_f32(1.5).to_le_bytes());
        buf.extend_from_slice(&bf16::from_f32(-2.0).to_le_bytes());

        let gguf = AudiocppGguf::from_bytes(buf).expect("parse synthetic audiocpp gguf");
        assert_eq!(gguf.architecture, "audiocpp");
        assert_eq!(gguf.weight_type, "q8_0");
        assert_eq!(
            gguf.embedded_file_utf8("config.json").unwrap(),
            r#"{"hidden":768}"#
        );

        let dev = Device::Cpu;
        let dense_w = gguf.load_dense_tensor(full_w, &dev, DType::F32).unwrap();
        let bias = gguf.load_dense_tensor(full_b, &dev, DType::F32).unwrap();
        assert_eq!(dense_w.dims(), &[2, 32]);
        assert_eq!(bias.dims(), &[2]);

        let q_lin = gguf
            .load_linear(full_w, Some(bias.clone()), &dev, DType::F32)
            .unwrap();
        assert!(q_lin.is_quantized());

        let d_lin = CandleLinear::from_dense(dense_w, Some(bias)).unwrap();
        let x_vals: Vec<f32> = (0..64).map(|i| (i as f32) * 0.05 - 1.0).collect();
        let x = Tensor::from_vec(x_vals, (1, 2, 32), &dev).unwrap();

        let y_q = q_lin.forward(&x).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let y_d = d_lin.forward(&x).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(y_q.len(), y_d.len());
        for (a, b) in y_q.iter().zip(y_d.iter()) {
            // Candle's CPU Q8_0 matmul quantizes activations on-the-fly (`vec_dot_q8_0_q8_0`),
            // matching llama.cpp with ~0.5% relative tolerance.
            let tol = 0.05f32.max(b.abs() * 0.01);
            assert!(
                (a - b).abs() < tol,
                "Q8_0 mismatch: q={a} vs dense={b} (tol={tol})"
            );
        }
    }
}
