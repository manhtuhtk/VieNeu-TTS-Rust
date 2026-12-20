# VieNeu-TTS-Rust

[![CI](https://github.com/vuisme/VieNeu-TTS-Rust/actions/workflows/ci.yml/badge.svg)](https://github.com/vuisme/VieNeu-TTS-Rust/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/vuisme/VieNeu-TTS-Rust?color=f97316&label=Release)](https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-22d3ee.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20(x86__64%20%26%20ARM64)%20%7C%20macOS%20(ARM64%20%26%20Intel)%20%7C%20Docker-10b981.svg)](https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest)

![VieNeu-TTS-Rust — Động cơ Giọng đọc AI Tiếng Việt 48 kHz & Nhân bản Giọng Thuần Rust](./docs/images/hero-4k.png)

**VieNeu-TTS thuần Rust `v0.2.1` — Kiến trúc Đa Backend (`Candle` Thuần Rust mặc định + `ONNX Runtime` động), Không Python, không PyTorch.**
Thư viện Rust (`vieneu-tts`), CLI dòng lệnh (`vieneu`) và **HTTP API chuẩn OpenAI** (`vieneu serve`) cho tổng hợp tiếng nói tiếng Việt **48 kHz (`v3-Turbo`)** & **24 kHz siêu nhẹ (`v3-Nano`)** với **33 giọng 3 miền Bắc · Trung · Nam** & **Zero-Shot Voice Cloning**:
- **Mặc định 100% Thuần Rust (`Candle`)**: Chạy trực tiếp trọng số `.safetensors` (`BF16`/`FP32`), tệp lượng tử đơn lẻ **`.gguf` `Q8_0` chỉ 179 MB** (đóng gói sẵn cả model + MOSS codec), và **mọi checkpoint fine-tune tuỳ chỉnh trên HuggingFace** (`--hf-repo <owner/repo>`) mà **không cần tải hay cài ONNX Runtime** cho TTS & Streaming.
- **Tăng tốc phần cứng chuẩn PyTorch**: Native **CUDA `BF16`** (khắc phục hoàn toàn sai lệch `INT8/FP32` của bản ONNX), **Apple Metal GPU + Accelerate AMX** tích hợp sẵn trên macOS Apple Silicon (`arm64`), và **CPU SIMD** đa nền tảng.
- **Giữ song song `ONNX Runtime` động (`load-dynamic`)**: Phục vụ **Zero-Shot Voice Cloning** (`speaker_encoder.onnx` + `denoiser.onnx`), mô hình siêu nhẹ **`VieNeu-TTS-v3-Nano` (48M tham số, 24 kHz cho VPS 1–2 vCPU)**, và chế độ tương thích ngược `--backend onnx`.

> [!TIP]
> **Có gì mới ở `v0.2.1`:** Bổ sung **8 giọng đọc tiếng Việt mới** (*Bảo Trang, Gia Huy, Hà My, Hữu Đức, Kim Oanh, Mai Chi, Quang Minh, Tiến Đạt*) nâng bộ giọng dựng sẵn lên **33 giọng** dùng chung cho cả `base`, `q8` (GGUF) và `enhanced` (**không cần tải lại model**), đồng thời tự ưu tiên danh mục giọng mới khi nâng cấp Docker/Binary trên thư mục `models/` cũ. Xem chi tiết tại [CHANGELOG.md](CHANGELOG.md) hoặc nhảy tới mục [Hướng dẫn Cập nhật / Nâng cấp mọi trường hợp](#-hướng-dẫn-cập-nhật--nâng-cấp-lên-phiên-bản-mới-mọi-trường-hợp).

---

## 1. So sánh hiệu năng, kiến trúc & chất lượng âm thanh (`v0.2.0` Pure-Rust Candle vs ONNX vs Python gốc)

![VieNeu-TTS-Rust — So sánh thực chiến Rust vs Python gốc & 4 tính năng nổi bật](./docs/images/benchmark-4k.png)

Đo thực tế trên cùng cấu hình: **Intel Core Gen 13 (6 luồng) + NVIDIA GeForce RTX 3060 12 GB**, Windows 11 x64 (bản `Candle CUDA BF16` đo trực tiếp bằng image phát hành `ghcr.io/vuisme/vieneu-tts-rust:0.2.0-cuda12` trên cùng GPU RTX 3060), giọng **Hải Đăng** (`v3-Turbo` **48 kHz**) / **Minh Quân** (`v3-Nano` **24 kHz**), câu mẫu tiếng Việt dài **~4.6–5.3 giây**, `seed = 42`:

### Bảng 1A — Đối chiếu trên GPU (`NVIDIA RTX 3060 12 GB`, `v3-Turbo` 48 kHz)

| Tiêu chí | **VieNeu-Rust `v0.2.0` (`Candle CUDA BF16`)** | **VieNeu-Rust (`ONNX CUDA`)** | Python `vieneu 3.8.3` (`PyTorch CUDA BF16`) |
| :--- | :---: | :---: | :---: |
| **Thời gian import + nạp model (Cold Start)** | **`0.42 s`** (`0 ms` import — **17× nhanh hơn**) | `2.43 s` (`0 ms` import) | `7.20 s` (`1.19 s` import + `6.01 s` load) |
| **Độ trễ âm thanh đầu tiên — Streaming (`TTFA`)** | **`234 ms`** (**2.6× nhanh hơn** Python) | **`154 ms`** (**3.9× nhanh hơn**) | `607 ms` |
| **Tổng thời gian Streaming & `RTF`** | **`1.63 s` (`RTF = 0.351`, 1.94×)** | **`1.58 s` (`RTF = 0.329`, 2.07×)** | `3.33 s` (`RTF = 0.681`) |
| **Tổng hợp Batch & `RTF`** | **`1.56 s` (`RTF = 0.337`)** | `1.40 s` (`RTF = 0.292`) | **`0.53 s` (`RTF = 0.108`)**\* |
| **Độ chính xác trọng số & Codec (48 kHz)** | **Backbone `BF16` + Acoustic `BF16` + MOSS** *(chuẩn PyTorch, 0 suy hao `INT8`)* | Backbone `FP32` + Acoustic `INT8` + MOSS ONNX | Backbone `BF16` + Acoustic `BF16` + MOSS PyTorch |
| **RAM tiến trình (Working Set / RSS)** | **`~0.99 GB`** | `~1.04 GB` | `~2.4–3.2 GB` (`Python` + `PyTorch CUDA`) |
| **Dung lượng bộ chạy & Phụ thuộc Runtime** | **1 binary thuần Rust (`0 cần ORT / Python`)** *(sẵn trong `:cuda12`)* | Binary + ORT CUDA (`~195 MB`) | `~5.5 GB` (`Python` + `PyTorch CUDA` venv) |
| **HTTP API chuẩn OpenAI & Tự giải phóng RAM (`20s`)** | **Tích hợp sẵn (`vieneu serve`)** | **Tích hợp sẵn (`vieneu serve`)** | Cần dựng thêm FastAPI / Uvicorn |

### Bảng 1B — Đối chiếu trên CPU (`Intel Core Gen 13`, không cần GPU)

| Tiêu chí | **VieNeu-Rust `v0.2.0` (`Candle Q8_0 GGUF`)** | **VieNeu-Rust `v0.2.0` (`Candle Base FP32`)** | **VieNeu-Rust `v0.2.0` (`v3-Nano 24 kHz`)** | **VieNeu-Rust (`ONNX CPU`)** | Python `vieneu 3.8.3` (`ONNX CPU`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Thời gian nạp model (Cold Start)** | **`0.21 s`** (**22× nhanh hơn**) | **`0.69 s`** (**6.7× nhanh hơn**) | **`0.68 s`** (**6.8× nhanh hơn**) | `2.35 s` (`0 ms` import) | `4.66 s` (`1.20 s` import + `3.46 s` load) |
| **Độ trễ âm đầu — Streaming (`TTFA`)** | **`264 ms`** (**1.47× nhanh hơn**) | `388 ms` | `580 ms` *(theo câu)* | **`180 ms`** (**2.15× nhanh hơn**) | `387 ms` |
| **Tổng hợp Streaming & `RTF`** | **`1.55 s` (`RTF = 0.334`, 2.06×)** | `3.08 s` (`RTF = 0.663`) | **`0.58 s` (`RTF = 0.110`, 6.2×)** | `1.69 s` (`RTF = 0.346`, 1.98×) | `3.24 s` (`RTF = 0.687`) |
| **Tổng hợp Batch & `RTF`** | **`1.57 s` (`RTF = 0.338`, 1.77×)** | `2.95 s` (`RTF = 0.636`) | **`0.58 s` (`RTF = 0.109`, 5.5×)** | `1.64 s` (`RTF = 0.336`, 1.78×) | `2.83 s` (`RTF = 0.599`) |
| **Tần số & Trọng số** | **48 kHz** · `Q8_0` + MOSS `F16` *(1 file `179 MB`)* | **48 kHz** · `FP32` gốc *(0 suy hao `INT8`)* | **24 kHz** · Flow-Matching `48M` | **48 kHz** · `FP32` + Acoustic `INT8` | **48 kHz** · `FP32` + Acoustic `INT8` |
| **RAM tiến trình (Peak Working Set)** | **`~625 MB`** (**2.8× nhẹ hơn**) | `~1.25 GB` | **`~357 MB`** (**5× nhẹ hơn**, chạy tốt VPS 1 GB) | `~1.46 GB` | `~1.6–1.9 GB` |
| **Phụ thuộc `ONNX Runtime` / Python** | **Không (`0 ORT · 0 Python`)** | **Không (`0 ORT · 0 Python`)** | Chỉ ORT CPU (`0 Python`) | Chỉ ORT CPU (`0 Python`) | Python + wheels (`~350–500 MB`) |

> **\*Ghi chú khách quan:**
> - **Pure-Rust `Candle` (`v0.2.0`) khắc phục triệt để 2 điểm yếu của `v0.1.x`:** (1) Trên GPU (`:cuda12` / `--features cuda`), **Candle CUDA `BF16`** nạp model trong **`0.42 s`** (nhanh hơn Python **17×**), chạy nguyên bản cả Semantic Backbone lẫn Acoustic Decoder ở **`BF16` không lượng tử hoá `INT8`** (độ chính xác ngang PyTorch `BF16`, streaming nhanh hơn **1.94×–2.6×**, tốn chỉ `~0.99 GB` RAM); bản `Q8_0 GGUF` trên CUDA cũng chạy mượt (`load = 0.36 s`, `TTFA = 246 ms`, `RTF = 0.379`). (2) Trên CPU không GPU, **`Candle Q8_0 GGUF`** gói gọn cả model + MOSS codec trong **1 file duy nhất `179 MB`**, **không cần tải `onnxruntime`**, khởi động trong **`0.21 s`**, tốn chỉ **`~625 MB` RAM** nhưng đạt **`RTF = 0.334–0.338`** (nhanh ngang ONNX CPU và gấp **~2×** Python ONNX CPU).
> - Trên VPS giá rẻ `1–2 vCPU` / `1 GB RAM`, **`VieNeu-TTS-v3-Nano` (`24 kHz`)** đạt **`RTF = 0.109`** (**nhanh gấp 9.2× thời gian thực trên CPU**) và chỉ dùng **`~357 MB` RAM**.
> - Ở chế độ Batch không stream trên GPU, Python PyTorch tận dụng kernel hợp nhất `BF16` nên đạt `0.53 s` (`RTF = 0.108`), đổi lại nặng ~`5.5 GB` môi trường, khởi động lạnh `7.20 s` và Streaming TTFA chậm hơn **2.6×–3.9×**.

### 🎧 Nghe đối chiếu trực tiếp 9 mẫu âm thanh ngay trên README

Cả **9 mẫu** dưới đây đều được tổng hợp trên cùng máy (**RTX 3060 12 GB + Intel Core Gen 13**), cùng giọng **Hải Đăng** (`v3-Turbo` 48 kHz) / **Minh Quân** (`v3-Nano` 24 kHz — cùng giọng nam miền Bắc mặc định), `seed = 42`, `temperature = 0.8, top_k = 25, top_p = 0.95, repetition_penalty = 1.2`, cho cùng một câu tiếng Việt:
> *"Xin chào các bạn, đây là bản thu tiếng Việt bốn mươi tám kilôhéc để so sánh trực tiếp chất lượng âm thanh giữa bốn chế độ chạy."*

> 💡 **Bấm `▶` trên từng khung bên dưới để nghe trực tiếp ngay tại trang `README.md` này** *(khung phát mặc định của GitHub bật chế độ tắt tiếng ở lần phát đầu — bấm biểu tượng loa `🔊` góc dưới bên phải khung phát nếu chưa nghe tiếng; hoặc mở [Studio so sánh A/B toàn màn hình](https://vuisme.github.io/VieNeu-TTS-Rust/) để nghe bản `.wav` gốc không nén)*.

<table>
<tr>
<td width="50%" valign="top">

**1. VieNeu-Rust `v0.2.0` — `Candle CUDA BF16`** *(Base)*<br>
`48 kHz` · Backbone `BF16` + Acoustic `BF16` · `0 ORT` · `6.64 s` · `RTF 0.337` · **SECS `0.853`**

https://github.com/user-attachments/assets/34f8348d-7f44-419b-8578-5c27cac0a4b9

</td>
<td width="50%" valign="top">

**2. VieNeu-Rust `v0.2.0` — `Candle CPU FP32`** *(Base)*<br>
`48 kHz` · Backbone `FP32` + Acoustic `FP32` · `0 ORT` · `6.56 s` · `RTF 0.636` · **SECS `0.874`**

https://github.com/user-attachments/assets/4754af2a-8cdf-4131-ac6f-dea9cb68c42c

</td>
</tr>
<tr>
<td width="50%" valign="top">

**3. VieNeu-Rust `v0.2.0` — `Candle CPU Q8_0 GGUF`** *(179 MB)*<br>
`48 kHz` · 1 file `.gguf` `Q8_0` + MOSS `F16` · `0 ORT` · `6.48 s` · `RTF 0.338` · **SECS `0.849`**

https://github.com/user-attachments/assets/78dbf8fd-39fc-40fc-9831-71a126a76c15

</td>
<td width="50%" valign="top">

**4. VieNeu-Rust `v0.2.0` — `v3-Turbo Enhanced`** *(Gated)*<br>
`48 kHz` · Checkpoint fine-tune nâng cao `enhanced` · `6.40 s` · `RTF 0.365` · **SECS `0.874`**

https://github.com/user-attachments/assets/248b5e8c-3bb0-4850-8948-209fc9ad848b

</td>
</tr>
<tr>
<td width="50%" valign="top">

**5. VieNeu-Rust `v0.2.0` — `VieNeu-TTS-v3-Nano`** *(VPS nhẹ)*<br>
`24 kHz` · Flow-Matching `48M` · `6.91 s` · **`RTF 0.109`** · `357 MB RAM` · Giọng `Minh Quân`\*

https://github.com/user-attachments/assets/ecfb7a4a-5202-457b-ab79-2517f87cd6ca

</td>
<td width="50%" valign="top">

**6. VieNeu-Rust — `ONNX Runtime CUDA`** *(Dynamic ORT)*<br>
`48 kHz` · Backbone `FP32` + Acoustic `INT8` · `6.24 s` · `TTFA 154 ms` · **SECS `0.884`**

https://github.com/user-attachments/assets/efeee924-8a04-4819-bf2a-4d98256fe384

</td>
</tr>
<tr>
<td width="50%" valign="top">

**7. VieNeu-Rust — `ONNX Runtime CPU`** *(Dynamic ORT)*<br>
`48 kHz` · Backbone `FP32` + Acoustic `INT8` · `5.68 s` · `TTFA 180 ms` · SECS `0.832`

https://github.com/user-attachments/assets/f43ab772-e463-4eb0-bd5d-20ee306fa3e9

</td>
<td width="50%" valign="top">

**8. Python `vieneu 3.8.3` — `PyTorch CUDA BF16`** *(Gốc)*<br>
`48 kHz` · Backbone `BF16` + Acoustic `BF16` · `6.24 s` · `Load 7.20 s` · SECS `0.843`

https://github.com/user-attachments/assets/cf491b07-d8b6-4aed-8e5d-91dcfdda8ae9

</td>
</tr>
<tr>
<td width="50%" valign="top">

**9. Python `vieneu 3.8.3` — `ONNX CPU`** *(Gốc)*<br>
`48 kHz` · Backbone `FP32` + Acoustic `INT8` · `6.72 s` · `Load 4.66 s` · SECS `0.860`

https://github.com/user-attachments/assets/80b3b26e-b5cd-45af-99fe-4842d2fe68fd

</td>
<td width="50%" valign="middle">

**🎧 Studio nghe file `.wav` gốc không nén (48 kHz / 24 kHz)**<br><br>
Muốn chuyển nhanh A/B giữa cả 9 bản thu WAV PCM16 gốc không nén AAC (tự dừng mẫu cũ khi chuyển mẫu mới)?<br><br>
👉 [**Mở Studio A/B Trực Tuyến (GitHub Pages)**](https://vuisme.github.io/VieNeu-TTS-Rust/)<br><br>
<sub>*Ghi chú mẫu #5 (`v3-Nano`): xuất ở tần số gốc `24 kHz` dùng bộ giọng preset riêng (`Minh Quân` trong `voices_v3_nano.json`), đo chéo `SECS = 0.676` so với vector `Hải Đăng` 48 kHz.*</sub>

</td>
</tr>
</table>

> **Kiểm chứng độ khớp số học từng tầng — Pure-Rust `Candle` (`v0.2.0`) vs `PyTorch` / `ONNX`:**
> - **MOSS Audio Codec 48 kHz thuần Rust (`Candle`) vs `ONNX` / `PyTorch`:** Giải mã `.safetensors` đạt tương quan **`r = 1.000000`** (`GGUF F16` đạt **`r = 0.999999`**), sai số giữa `decode_full` và streaming `decode_step` chỉ **`1.79×10⁻⁶`**, mã hoá RVQ 16 tầng (`encode_wav_48k`) khớp tuyệt đối **`100.00%` (`320/320`)**.
> - **Semantic Backbone 12 lớp Qwen3 (`Candle` vs `ONNX` / `PyTorch`):** Hidden state cuối của `Candle` (`.safetensors`) khớp **`cosine = 1.000000`**; bản nén 1 file **`GGUF Q8_0`** vẫn đạt **`cosine = 0.999826`**.
> - **Acoustic Decoder 16 tầng RVQ (Vì sao `v0.2.0 Candle` vượt trội bản `onnx_update` cũ):** Ở gói `onnx_update/` thượng nguồn (`vieneu_acoustic_cached.onnx`), 5 ma trận chiếu của Acoustic Decoder bị lượng tử hoá động sang `INT8` (`DynamicQuantizeLinear` + `MatMulInteger`), đôi khi tạo khác biệt nhẹ về sắc thái ở tầng RVQ cao so với PyTorch `BF16`. Từ `v0.2.0`, **Pure-Rust `Candle`** nạp trực tiếp `.safetensors` gốc nên chạy nguyên vẹn cả Backbone lẫn Acoustic Decoder ở **`BF16`/`FP32` chuẩn PyTorch** mà không bị suy hao `INT8`.
> - *Lưu ý khi dùng `--backend onnx` hoặc `clone`:* Không nên dùng thư mục `onnx_int8` trên CPU thiếu tập lệnh `VNNI` (dễ bão hoà `MatMulInteger` gây méo tiếng); với Voice Cloning từ đoạn mẫu thu âm sẵn sạch, nên thử thêm `--no-denoise` để giữ nguyên 100% âm sắc gốc.

---

## 2. Các Model & Backend Hỗ Trợ — Hướng Dẫn Tải & Chọn Model Chi Tiết

| Model (`--model`) | Định dạng & Backend | Kho HuggingFace | Tần số & Giọng | Dung lượng tải | Khuyến nghị sử dụng |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`base` *(Mặc định)*** | **Pure-Rust `Candle`** (`.safetensors` + MOSS `.safetensors`) — hoặc `--backend onnx` | [`pnnbao-ump/VieNeu-TTS-v3-Turbo`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) | **48 kHz** · 33 giọng | **~343 MB** *(0 cần ORT)* | Mặc định cho chất lượng gốc chuẩn PyTorch (`BF16` CUDA / `FP16` Metal / `FP32` CPU). |
| **`q8` *(GGUF 1 file)*** | **Pure-Rust `Candle`** (`audiocpp` `.gguf` `Q8_0` tích hợp sẵn MOSS codec + tokenizer) | [`pnnbao-ump/VieNeu-TTS-v3-Turbo`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) (`gguf/vieneu-v3-turbo-q8_0.gguf`) | **48 kHz** · 33 giọng | **~186 MB** *(1 file duy nhất, 0 cần ORT)* | Tải nhanh nhất, tiết kiệm RAM (`~625 MB`), load `0.21 s` mà vẫn giữ âm thanh 48 kHz. |
| **`nano` *(Siêu nhẹ VPS)*** | **Dynamic `ORT`** (Flow-matching 48M tham số, Euler ODE) | [`pnnbao-ump/VieNeu-TTS-v3-Nano`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Nano) | **24 kHz** · 11 giọng | **~285 MB** + ORT CPU | Tối ưu riêng cho VPS giá rẻ 1–2 vCPU / 1 GB RAM (`RTF = 0.109`, ~`357 MB` RAM). |
| **`enhanced` *(Gated)*** | **Pure-Rust `Candle`** (`.safetensors`) — hoặc `--backend onnx` | [`blaze-voice-ai/vienue-v3-turbo-enhanced`](https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced) | **48 kHz** · 33 giọng | **~585 MB** *(cần Accept + `HF_TOKEN`)* | Bản tinh chỉnh nâng cao (cải thiện độ tự nhiên & sắc thái giọng). |
| **`--hf-repo <owner/repo>`** | **Tự nhận diện** (`.safetensors` / `.gguf` / `onnx_update/` / `onnx_int8/` / Nano) | Bất kỳ repo fine-tune VieNeu nào trên HuggingFace | 48 kHz / 24 kHz | Tự động | Chạy thẳng mọi checkpoint cộng đồng fine-tune mà không cần viết lại code hay convert ONNX. |
| **Codec 48 kHz *(tự tải kèm)*** | **Pure-Rust `Candle`** (`.safetensors`) / ONNX | [`OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano`](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano) | **48 kHz** (full, stream, encode) | ~88 MB | Tự động dùng chung cho `base`, `enhanced` và model custom `.safetensors` (bản `q8` đã nhúng sẵn bên trong `.gguf`). |

### 2.1. Mặc định `./vieneu download` tải gì & Cách đổi sang tải model khác

Khi gõ **`./vieneu download`** không truyền thêm cờ nào, công cụ mặc định tải gói **`base` (Pure-Rust Candle)** gồm 4 thành phần vào thư mục `./models/` (tổng **~343 MB**, **không tải `onnxruntime`**):
1. Trọng số `pnnbao-ump/VieNeu-TTS-v3-Turbo` (`.safetensors` + `config.json` + `tokenizer.json`) → `models/vieneu-tts-v3-turbo/update/`
2. Codec 48 kHz `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano` (`.safetensors`) → `models/moss-audio-tokenizer-nano/`
3. Từ điển phát âm tiếng Việt `sea_g2p.bin` → `models/sea_g2p.bin`
4. Danh mục 33 giọng preset → `models/voices_v3_turbo.json`

Để **đổi sang tải model khác** (hoặc tải thêm nhiều bản song song trong cùng thư mục `models/`), chỉ cần truyền cờ `--model`:

```bash
# 1. Mặc định: tải bản gốc `base` (.safetensors thuần Rust Candle, 48 kHz, ~343 MB, 0 tải ORT)
./vieneu download
# (tương đương: ./vieneu download --model base)

# 2. Đổi sang tải bản nén gọn 1 file duy nhất `q8` (GGUF Q8_0 chỉ 179 MB — đã nhúng sẵn MOSS 48 kHz, 0 tải ORT)
./vieneu download --model q8

# 3. Đổi sang tải bản siêu nhẹ `nano` (24 kHz, 48M tham số cho VPS 1-2 vCPU; tự kèm `voices_v3_nano.json` & ORT CPU)
./vieneu download --model nano

# 4. Tải bản nâng cao `enhanced` (Gated repo — cần Accept & HF_TOKEN, xem hướng dẫn bên dưới)
./vieneu download --model enhanced --hf-token hf_xxxxxxxxxxxxx

# 5. Tải cả 2 bản `base` và `enhanced` cùng lúc
./vieneu download --model all --hf-token hf_xxxxxxxxxxxxx

# 6. Tải kèm tài nguyên Nhân bản giọng mẫu mới (`speaker_encoder.onnx` + `denoiser.onnx` + ORT)
#    Thêm `--with-clone` vào bất kỳ lệnh tải nào (bản phát hành GitHub Releases đã có sẵn ORT trong `runtime/`):
./vieneu download --model base --with-clone
./vieneu download --model q8 --with-clone

# 7. Tải đồ thị ONNX cũ (`onnx_update/`) thay vì `.safetensors` (và tuỳ chọn ORT CUDA trên Windows/Linux)
./vieneu download --model base --backend onnx
./vieneu download --model base --backend onnx --ort cuda      # tự dò CUDA 12 / CUDA 13
```

> [!IMPORTANT]
> **Hướng dẫn tải bản `enhanced` (Gated Repository trên HuggingFace):**
> Kho [`blaze-voice-ai/vienue-v3-turbo-enhanced`](https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced) yêu cầu xác nhận điều khoản trước khi tải. Nếu bạn muốn dùng bản `enhanced`, hãy làm đúng **3 bước** sau:
> 1. Đăng nhập tài khoản HuggingFace, truy cập **https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced** và bấm **Accept / Agree** để mở quyền tải.
> 2. Tạo Access Token (chỉ cần quyền **Read**) tại **https://huggingface.co/settings/tokens** (dạng `hf_...`).
> 3. Truyền token khi tải model:
>    ```bash
>    # Truyền trực tiếp qua tham số:
>    ./vieneu download --model enhanced --hf-token hf_xxxxxxxxxxxxx
>
>    # Hoặc qua biến môi trường:
>    # Linux / macOS:
>    HF_TOKEN=hf_xxxxxxxxxxxxx ./vieneu download --model enhanced
>    # Windows PowerShell:
>    $env:HF_TOKEN = "hf_xxxxxxxxxxxxx"; .\vieneu.exe download --model enhanced
>    ```

### 2.2. Tải nhiều Model Custom (HuggingFace Fine-tune hoặc tệp `.gguf` / `.safetensors` riêng)

Bạn có thể tải **nhiều model custom khác nhau** cùng lúc mà không sợ ghi đè lên model gốc hay ghi đè lẫn nhau. Khi dùng `--hf-repo <owner>/<repo>`, công cụ tự động quét cấu trúc repo trên HuggingFace (nhận diện `.safetensors`, `.gguf`, `onnx_update/`, `onnx_int8/` hoặc `v3-Nano`) và lưu vào thư mục riêng theo quy tắc **đổi dấu `/` thành `--`**: `models/<owner>--<repo>/`:

```bash
# Tải model custom #1 từ HuggingFace -> tự lưu vào ./models/user-a--vieneu-podcast-v3/
./vieneu download --hf-repo user-a/vieneu-podcast-v3

# Tải thêm model custom #2 (chỉ định nhánh/tag cụ thể) -> tự lưu vào ./models/team-b--vieneu-cskh-nam/
./vieneu download --hf-repo team-b/vieneu-cskh-nam --hf-rev v1.2

# Nếu repo custom là private / gated -> truyền thêm --hf-token (hoặc đặt biến môi trường HF_TOKEN):
./vieneu download --hf-repo team-b/vieneu-private --hf-token hf_xxxxxxxxxxxxx
```

Sau khi tải nhiều model chuẩn và model custom, thư mục `models/` của bạn được tổ chức tách biệt gọn gàng như sau:

```text
models/
├── vieneu-tts-v3-turbo/                  # Model `base` (update/) và `q8` (gguf/vieneu-v3-turbo-q8_0.gguf)
├── vieneu-tts-v3-nano/                   # Model `nano` (24 kHz)
├── vienue-v3-turbo-enhanced/             # Model `enhanced`
├── user-a--vieneu-podcast-v3/            # Model custom #1 tải từ `--hf-repo user-a/vieneu-podcast-v3`
├── team-b--vieneu-cskh-nam/              # Model custom #2 tải từ `--hf-repo team-b/vieneu-cskh-nam`
├── moss-audio-tokenizer-nano/            # Codec 48 kHz dùng chung cho mọi model v3-Turbo .safetensors
├── sea_g2p.bin                           # Từ điển phát âm G2P dùng chung
├── voices_v3_turbo.json                  # 33 giọng preset v3-Turbo
└── voices_v3_nano.json                   # 11 giọng preset v3-Nano
```

> Ngoài `--hf-repo`, bạn cũng có thể chép thủ công bất kỳ thư mục checkpoint tự train nào (chứa `model.safetensors`, `update/model.safetensors`, `onnx_update/`, `vector_estimator.onnx`) hoặc tệp `.gguf` đơn lẻ vào bất kỳ vị trí nào trên ổ cứng (ví dụ `./my_models/giong_sach_q8.gguf`) để chạy trực tiếp.

### 2.3. Cách chọn & chuyển đổi Model khi chạy (`speak`, `stream`, `serve`, Docker)

Mọi lệnh (`speak`, `stream`, `serve`, `worker`, `voices`, `clone`) đều dùng chung cờ **`--model`** (viết tắt **`-m`**) hoặc **`--checkpoint`** để chỉ định model sẽ chạy:

#### A. Chọn giữa 4 model tích hợp sẵn (`base` · `q8` · `nano` · `enhanced`)
```bash
# 1. Mặc định (không truyền --model): chạy `base` (48 kHz, Candle .safetensors)
./vieneu speak -v hai_dang -t "Xin chào từ model gốc mặc định." -o base.wav

# 2. Chuyển sang bản nén 1 file `q8` (GGUF 179 MB, 48 kHz, load 0.21s)
./vieneu speak  --model q8 -v hai_dang -t "Xin chào từ bản GGUF siêu gọn." -o q8.wav
./vieneu stream --model q8 -v hai_dang -t "Streaming độ trễ thấp với GGUF." -o q8_stream.wav
./vieneu serve  --model q8 --host 0.0.0.0 --port 8080

# 3. Chuyển sang bản siêu nhẹ `nano` (24 kHz cho VPS 1-2 vCPU)
./vieneu voices --model nano                                       # Xem 11 giọng riêng của Nano
./vieneu speak  --model nano -v minh_quan -t "Đọc cực nhanh bằng v3-Nano." -o nano.wav
#    Tuỳ chỉnh tốc độ / số bước ODE cho Nano (--steps 8 tăng tốc ~2×):
./vieneu speak  --model nano -v minh_quan --steps 8 --sway -1.0 --speed 1.05 -t "Đọc nhanh hơn." -o nano_fast.wav
./vieneu serve  --model nano --host 0.0.0.0 --port 8080

# 4. Chuyển sang bản `enhanced` (sau khi đã tải bằng HF_TOKEN)
./vieneu speak  --model enhanced -v hai_dang -t "Đọc bằng bản nâng cao Enhanced." -o enh.wav
./vieneu serve  --model enhanced --host 0.0.0.0 --port 8080
```

#### B. Gọi đúng từng Model Custom khi trong máy đã tải nhiều model custom
Chỉ cần truyền **đường dẫn thư mục `models/<owner>--<repo>`** (hoặc **đường dẫn tới tệp `.gguf` bất kỳ**) vào `--model` (hoặc `--checkpoint`, hai cờ hoạt động giống nhau cho model custom):

```bash
# Gọi Model Custom #1 (đã tải từ `--hf-repo user-a/vieneu-podcast-v3`):
./vieneu speak --model ./models/user-a--vieneu-podcast-v3 -v hai_dang -t "Thử giọng model podcast." -o pod.wav

# Đổi sang Model Custom #2 (đã tải từ `--hf-repo team-b/vieneu-cskh-nam`):
./vieneu speak --model ./models/team-b--vieneu-cskh-nam -v thuy_dung -t "Chào mừng quý khách gọi tới tổng đài." -o cskh.wav

# Chạy thẳng từ 1 tệp `.gguf` rời bất kỳ trên máy:
./vieneu speak --model ./my_models/giong_sach_q8.gguf -v hai_dang -t "Chạy trực tiếp từ file GGUF rời." -o custom_gguf.wav

# Mở HTTP API Server phục vụ bằng đúng Model Custom bạn muốn:
./vieneu serve --model ./models/user-a--vieneu-podcast-v3 --host 0.0.0.0 --port 8080
# (Hoặc dùng cờ `--checkpoint` tương đương:)
./vieneu serve --checkpoint ./models/team-b--vieneu-cskh-nam --host 0.0.0.0 --port 8080
```

#### C. Đặt Model mặc định bằng biến môi trường `VIENEU_MODEL` (không cần gõ `--model` lặp lại)
```bash
# Linux / macOS:
export VIENEU_MODEL=./models/user-a--vieneu-podcast-v3    # hoặc: base | q8 | nano | enhanced | /path/to/model.gguf
./vieneu speak -v hai_dang -t "Tự dùng model trong VIENEU_MODEL!" -o out.wav
./vieneu serve --host 0.0.0.0 --port 8080

# Windows PowerShell:
$env:VIENEU_MODEL = ".\models\user-a--vieneu-podcast-v3"
.\vieneu.exe speak -v hai_dang -t "Tự dùng model trong VIENEU_MODEL!" -o out.wav

# Docker Compose (thư mục ./models trên máy chủ được gắn vào /app/models trong container):
VIENEU_MODEL=q8 docker compose up -d
VIENEU_MODEL=/app/models/user-a--vieneu-podcast-v3 docker compose up -d
```

#### D. Chạy song song nhiều Model khác nhau trên nhiều cổng API (tự giải phóng RAM khi nhàn rỗi)
Vì mặc định `--idle-timeout 20` tự giải phóng RAM về `~42 MB` sau 20 giây không có request, bạn có thể chạy song song nhiều server cho các model khác nhau trên cùng 1 VPS mà không tốn RAM cố định:

```bash
./vieneu serve --model q8 --port 8080 --idle-timeout 20 &
./vieneu serve --model ./models/team-b--vieneu-cskh-nam --port 8081 --idle-timeout 20 &
./vieneu serve --model nano --port 8082 --idle-timeout 20 &
```

### 2.4. Chọn Backend (`Candle` vs `ONNX`), Thiết bị (`GPU` vs `--cpu`) & Kiểm tra bằng `vieneu info`

Khi trong cùng một thư mục checkpoint có cả `.safetensors` lẫn `onnx_update/`, bạn có thể kiểm soát backend và thiết bị qua `--backend` (`VIENEU_BACKEND`) và `--cpu`:

```bash
# Kiểm tra toàn bộ model đã tải, tăng tốc Candle (CPU/CUDA/Metal/Accelerate) & trạng thái ONNX Runtime:
./vieneu info

# --backend auto (mặc định): ưu tiên Pure-Rust Candle; tự dùng ORT nếu chỉ có onnx_update/ hoặc dùng --model nano
./vieneu speak --model base -v hai_dang -t "Chạy mặc định auto." -o a.wav

# Ép chạy 100% thuần Rust Candle (không đụng tới ONNX Runtime):
./vieneu speak --backend candle --model base -v hai_dang -t "Chạy thuần Candle." -o c.wav

# Ép chạy đồ thị ONNX Runtime (tương thích ngược v0.1.x):
./vieneu speak --backend onnx --model base -v hai_dang -t "Chạy bằng ONNX Runtime." -o o.wav

# Ép chạy CPU dù máy có GPU CUDA / Apple Metal:
./vieneu speak --model base --cpu -v hai_dang -t "Chạy thuần CPU." -o cpu.wav
```

---

## 3. Cài đặt & Hướng dẫn chạy nhanh (macOS · Linux · Windows)

Mọi gói phát hành trên [GitHub Releases](https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest) đã đóng gói sẵn binary `vieneu`, thư viện `ONNX Runtime` CPU và danh mục **33 giọng Việt 3 miền** (`assets/voices_v3_turbo.json`) — bạn chỉ cần giải nén và gõ `download` để tải model gốc miễn phí từ HuggingFace (không cần Python, không cần `HF_TOKEN`).

| Nền tảng | Kiến trúc | Tệp phát hành (GitHub Releases) | Tăng tốc Candle & ONNX Runtime đóng gói sẵn |
| :--- | :---: | :--- | :--- |
| **macOS Apple Silicon (M1–M4)** | `arm64` | `vieneu-macos-arm64.tar.gz` | **Candle Metal GPU + Accelerate AMX** + ORT `v1.19.2` (tự nâng `v1.31.1` trên macOS 14.4+) |
| **macOS Intel** | `x86_64` | `vieneu-macos-x86_64.tar.gz` | **Candle Accelerate** + ORT `v1.19.2` (tự nâng `v1.23.2` trên macOS 14.4+) |
| **Linux (Ubuntu 18.04–26.04 / Debian / RHEL)** | `x86_64` | `vieneu-linux-x86_64.tar.gz` | **Candle Pure-Rust** (`GLIBC 2.27+`) + ORT `v1.31.1` (tự hạ `v1.19.2` nếu `glibc < 2.28`) |
| **Linux ARM64 (Oracle Ampere / Graviton / Hetzner CAX)** | `arm64` | `vieneu-linux-arm64.tar.gz` | **Candle Pure-Rust** (`GLIBC 2.28+`) + ORT `v1.31.1` (tự hạ `v1.19.2` nếu `glibc < 2.28`) |
| **Windows 10 / 11** | `x86_64` | `vieneu-windows-x86_64.zip` | **Candle Pure-Rust** + ORT `v1.31.1` (CPU, nâng cấp CUDA qua `--ort cuda\|cuda12\|cuda13`) |
| **Docker Image (GHCR)** | `amd64` & `arm64` | `ghcr.io/vuisme/vieneu-tts-rust:latest` / `:cuda12` | `:cuda12` biên dịch sẵn **Candle CUDA `BF16`** + ORT CUDA 12 + `ffmpeg` |

### 🍎 macOS (Apple Silicon M1–M4 & Intel `x86_64`)

```bash
# 1A. Máy Mac Apple Silicon (M1 / M2 / M3 / M4 — arm64):
curl -fLO https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest/download/vieneu-macos-arm64.tar.gz
tar -xzf vieneu-macos-arm64.tar.gz && cd vieneu-macos-arm64

# 1B. HOẶC máy Mac chip Intel (x86_64):
curl -fLO https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest/download/vieneu-macos-x86_64.tar.gz
tar -xzf vieneu-macos-x86_64.tar.gz && cd vieneu-macos-x86_64

# Gỡ chặn Gatekeeper nếu tải qua trình duyệt:
xattr -dr com.apple.quarantine . 2>/dev/null || true

# 2. Tải model gốc miễn phí + Codec 48 kHz + sea_g2p.bin từ HuggingFace
./vieneu download

# 3. Đọc thử & phát âm thanh ngay trên loa Mac (afplay có sẵn trên macOS)
./vieneu speak -v hai_dang -t "Xin chào, đây là giọng tiếng Việt chạy trực tiếp trên máy Mac!" -o hello.wav && afplay hello.wav

# 4. (Tuỳ chọn) Nhân bản giọng từ đoạn mẫu 3.5–5 giây & nghe thử
./vieneu clone --ref sample_4s.wav --id giong_toi -t "Thử nhân bản giọng nói trên macOS." -o cloned.wav && afplay cloned.wav

# 5. (Tuỳ chọn) Mở máy chủ HTTP API chuẩn OpenAI tại cổng 8080
./vieneu serve --host 127.0.0.1 --port 8080
```

> **Mẹo trên macOS:**
> - File `.wav` chạy **100% thuần Rust** không cần cài thêm gì. Nếu muốn nhân bản giọng từ `.mp3`/`.m4a` hoặc trả `mp3`/`opus` qua HTTP API, cài thêm FFmpeg: `brew install ffmpeg`.
> - **Tương thích mọi đời macOS (11 Big Sur → 15 Sequoia+):** Cả 2 gói `arm64` và `x86_64` đóng sẵn ONNX Runtime `v1.19.2` (`minos 11.0`, tránh lỗi thiếu symbol `CoreML` như `MLComputePlan` trên macOS 11–14.3). Khi chạy `./vieneu download`, chương trình tự động nhận diện phiên bản macOS thực tế: giữ `v1.19.2` nếu macOS `< 14.4`, và tự nâng lên `v1.31.1` (Apple Silicon) hoặc `v1.23.2` (Intel) trên macOS `>= 14.4`.

### 🐧 Linux & Ubuntu VPS (`x86_64` & `arm64` — Ubuntu 18.04–26.04 / Debian 10–13 / Rocky / Alma / WSL2)

```bash
# 1A. Máy chủ / VPS chip x86_64 (Intel / AMD — phổ biến nhất):
curl -fLO https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest/download/vieneu-linux-x86_64.tar.gz
tar -xzf vieneu-linux-x86_64.tar.gz && cd vieneu-linux-x86_64 && chmod +x ./vieneu

# 1B. HOẶC VPS chip ARM64 / aarch64 (Oracle Cloud Ampere A1, AWS Graviton, Hetzner CAX):
curl -fLO https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest/download/vieneu-linux-arm64.tar.gz
tar -xzf vieneu-linux-arm64.tar.gz && cd vieneu-linux-arm64 && chmod +x ./vieneu

# 2A. Tải model gốc miễn phí (tự kiểm tra glibc: dùng v1.31.1 trên Ubuntu 20.04+ hoặc tự tải v1.19.2 trên glibc < 2.28)
./vieneu download

# 2B. HOẶC nếu VPS có GPU NVIDIA (x86_64): tự nhận diện CUDA 12 / CUDA 13 (hoặc chỉ định rõ cuda12/cuda13)
./vieneu download --ort cuda     # tự dò CUDA 12 hay CUDA 13 trên hệ thống
# ./vieneu download --ort cuda12 # hoặc: --ort cuda13
./vieneu info

# 3. Tổng hợp giọng đọc 48 kHz (chạy thuần headless không cần X11/ALSA/PulseAudio/OpenSSL)
./vieneu speak -v hai_dang -t "Xin chào, đây là giọng tiếng Việt thuần Rust trên Ubuntu VPS!" -o hello.wav

# 4. (Tuỳ chọn) Nhân bản giọng từ tệp mẫu 3.5–5 giây
./vieneu clone --ref sample_4s.wav --id giong_toi -t "Thử nhân bản giọng nói trên Linux." -o cloned.wav

# 5. Mở máy chủ HTTP API chuẩn OpenAI (hỗ trợ sẵn SIGTERM cho systemd / Docker)
./vieneu serve --host 0.0.0.0 --port 8080
```

> **Mẹo triển khai trên Ubuntu VPS:**
> - **Tương thích mọi đời Ubuntu / Debian (`GLIBC 2.27+`):** Binary `vieneu` được biên dịch ở ngưỡng `GLIBC 2.27` (`x86_64`) / `2.28` (`arm64`), chạy thẳng không cần cài thêm gói hệ thống trên **Ubuntu 20.04 / 22.04 / 24.04 / 26.04, Debian 11/12/13, Rocky/Alma/RHEL 8–10** (với Ubuntu 18.04 `glibc 2.27`, chạy `./vieneu download` sẽ tự động đổi sang `ONNX Runtime v1.19.2` tương thích).
> - **Tập lệnh CPU (`Không bắt buộc AVX2`):** Cả binary `vieneu` lẫn `ONNX Runtime` (`MLAS` / `CPUIDInfo`) đều biên dịch ở mức nền chuẩn **`SSE2`** trên `x86_64` (và **`NEON`** mặc định trên `ARM64`), tự nhận diện `CPUID` lúc chạy (`SSE2` → `AVX` → `AVX2 + FMA` → `AVX-512` / `VNNI`) nên chạy an toàn trên cả CPU cũ hoặc vCPU không có `AVX2` mà không bị lỗi `Illegal instruction`. Tuy nhiên, CPU có **`AVX2 + FMA`** (Intel Gen 4+ / Xeon v3+ / mọi đời AMD Ryzen & EPYC) sẽ suy luận `FP32` nhanh hơn **~2×–3.5×** — khi thuê KVM VPS nên ưu tiên cấu hình `host-passthrough` (kiểm tra bằng `lscpu | grep -i avx2`) thay vì `qemu64` bị ẩn cờ `AVX2`, và tránh dùng bản lượng tử hoá toàn bộ Backbone `onnx_int8` trên CPU thiếu `VNNI`.
> - **Hỗ trợ MP3 / Opus / FLAC / AAC:** Chỉ cần cài `sudo apt-get update && sudo apt-get install -y ffmpeg` — `vieneu` tự động nhận diện `/usr/bin/ffmpeg` của Ubuntu/Debian.
> - **GPU NVIDIA trên Ubuntu VPS:** `vieneu` tự nạp trước thư viện CUDA/cuDNN từ `/usr/local/cuda/lib64`, `runtime/cuda` hoặc biến `VIENEU_CUDA_LIB_DIR` (nếu thiếu CUDA/cuDNN, tự động fallback mượt sang CPU).
> - **Tài nguyên VPS khuyến nghị:**
>   - Ổ cứng: `~710 MB` (model `base` + codec MOSS + `sea_g2p.bin` + runtime; nên trống **≥ 1.5 GB**).
>   - RAM thực đo trên Linux: **`~1.0–1.4 GB`** lúc đang tổng hợp, tự động hạ về **`~42 MB`** sau **20 giây** nhàn rỗi nhờ `malloc_trim(0)` (`--idle-timeout 20`). VPS **≥ 2 GB RAM** chạy mượt ngay; với **VPS 1 GB RAM**, nên bật thêm **2 GB Swap** (`sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile`).
> - **Chạy nền bền vững bằng `systemd`:** `vieneu serve` bắt chuẩn cả `SIGINT` lẫn `SIGTERM`, phù hợp cấu hình service `/etc/systemd/system/vieneu.service`:
>   ```ini
>   [Unit]
>   Description=VieNeu-TTS-Rust OpenAI HTTP API
>   After=network.target
>
>   [Service]
>   WorkingDirectory=/opt/vieneu-linux-x86_64
>   ExecStart=/opt/vieneu-linux-x86_64/vieneu serve --host 0.0.0.0 --port 8080 --idle-timeout 20
>   Restart=on-failure
>   RestartSec=3
>
>   [Install]
>   WantedBy=multi-user.target
>   ```

### 🐳 Triển khai nhanh bằng Docker & Docker Compose (GHCR dựng sẵn — CPU & NVIDIA GPU)

Docker image được build và phát hành tự động lên **GitHub Container Registry (GHCR)** qua GitHub Actions ([`.github/workflows/docker.yml`](.github/workflows/docker.yml)), tích hợp sẵn `ffmpeg` cho MP3/Opus/FLAC/AAC + `HEALTHCHECK` không đánh thức model khi đang giải phóng RAM:

| Image GHCR | Kiến trúc | Mô tả |
| :--- | :---: | :--- |
| `ghcr.io/vuisme/vieneu-tts-rust:latest` (hoặc `:0.2.1`, `:cpu`) | `linux/amd64`, `linux/arm64` | Bản CPU (Ubuntu 24.04 + Pure-Rust Candle + ORT `v1.31.1` + `ffmpeg`) cho mọi VPS x86_64 & ARM64 |
| `ghcr.io/vuisme/vieneu-tts-rust:cuda12` (hoặc `:0.2.1-cuda12`, `:gpu`) | `linux/amd64` | Bản GPU NVIDIA (CUDA 12.6 + cuDNN 9 + **Candle CUDA `BF16`** + ORT CUDA 12 + `ffmpeg`) |

#### Cách 1: Chạy ngay bằng Docker Compose (2 lệnh — không cần clone repo hay cài Rust!)

```bash
# 1. Tải đúng tệp docker-compose.yml về VPS
curl -fLO https://raw.githubusercontent.com/vuisme/VieNeu-TTS-Rust/main/docker-compose.yml

# 2A. Chạy trên mọi VPS / máy chủ CPU (kéo image dựng sẵn từ GHCR, tự tải model `base` vào ./models ở lần đầu):
docker compose up -d

# 2B. HOẶC chạy trên VPS có GPU NVIDIA (yêu cầu nvidia-container-toolkit):
docker compose --profile gpu up -d vieneu-gpu

# 3. Theo dõi tiến độ tải model & kiểm tra API:
docker compose logs -f
curl http://127.0.0.1:8080/health
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"voice":"hai_dang","input":"Xin chào từ VieNeu Rust chạy trên Docker Compose!","response_format":"mp3"}' \
  --output hello.mp3

# 4. Dừng dịch vụ êm ái (bắt SIGTERM trực tiếp tại PID 1 trong < 2 giây):
docker compose down
```

#### Cách 2: Chạy 1 lệnh `docker run` trực tiếp (không cần cả `docker-compose.yml`)

```bash
# CPU (tự chọn amd64 hoặc arm64 theo máy chủ):
docker run -d --name vieneu-tts --restart unless-stopped \
  -p 8080:8080 -v ./models:/app/models -v ./voices:/app/voices \
  ghcr.io/vuisme/vieneu-tts-rust:latest

# GPU NVIDIA (CUDA 12 + cuDNN 9):
docker run -d --gpus all --name vieneu-tts-gpu --restart unless-stopped \
  -p 8080:8080 -v ./models:/app/models -v ./voices:/app/voices \
  ghcr.io/vuisme/vieneu-tts-rust:cuda12
```

> **Tự build Docker image cục bộ từ mã nguồn:** `git clone https://github.com/vuisme/VieNeu-TTS-Rust.git && cd VieNeu-TTS-Rust && docker build -t ghcr.io/vuisme/vieneu-tts-rust:latest .` (hoặc thêm `--build-arg RUNTIME_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 --build-arg ORT_FLAVOR=cuda12` cho GPU).

**Biến môi trường hỗ trợ trong `docker-compose.yml` (có thể đặt trong tệp `.env` cùng thư mục):**

| Biến môi trường | Mặc định | Ý nghĩa |
| :--- | :---: | :--- |
| `VIENEU_PORT` | `8080` | Cổng HTTP ánh xạ ra máy chủ (`<VIENEU_PORT>:8080`) |
| `VIENEU_BACKEND` | `auto` | Runtime backend (`auto` = ưu tiên Pure-Rust Candle; `candle`; `onnx`) |
| `VIENEU_MODEL` | `base` | Model sử dụng: `base` (Candle 48 kHz), `q8` (GGUF 179 MB 48 kHz), `nano` (24 kHz VPS nhẹ), `enhanced` (cần `HF_TOKEN`) |
| `CANDLE_NUM_THREADS` | *tự động* | Số luồng Candle; mặc định theo số CPU thực được cấp (tôn trọng `taskset`/cgroup/`docker --cpus`) |
| `VIENEU_HOST_KERNELS` | `1` trên CPU | `0` = tắt kernel `FP32` SIMD tối ưu, quay về đồ thị Candle gốc (để đối chiếu / gỡ lỗi) |
| `VIENEU_PROFILE` | *trống* | `1` = in thời gian từng giai đoạn (prefill, decode, acoustic, LM head, codec) |
| `VIENEU_IDLE_TIMEOUT` | `20` | Số giây nhàn rỗi trước khi tự giải phóng model khỏi RAM/VRAM (`0` để giữ nóng liên tục) |
| `VIENEU_API_KEY` | *(trống)* | Khoá bảo mật `Authorization: Bearer <key>` cho mọi API trừ `/health` |
| `HF_TOKEN` | *(trống)* | HuggingFace Read Token (chỉ cần khi đặt `VIENEU_MODEL=enhanced`) |
| `HF_ENDPOINT` | `https://huggingface.co` | Tuỳ chọn mirror HuggingFace (ví dụ `https://hf-mirror.com`) |

> Dữ liệu model (`./models:/app/models`) và thư viện giọng nhân bản (`./voices:/app/voices`) được gắn volume bền vững trên máy chủ — khi `docker compose restart` hay cập nhật image sẽ không cần tải lại model.

### 🪟 Windows (`x86_64` — PowerShell)

```powershell
# 1. Tải bản dựng sẵn cho Windows x64 & giải nén
Invoke-WebRequest -Uri "https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest/download/vieneu-windows-x86_64.zip" -OutFile "vieneu-win.zip"
Expand-Archive -Path "vieneu-win.zip" -DestinationPath "vieneu" -Force
Set-Location "vieneu"

# 2. Tải model gốc miễn phí (thêm `--ort cuda12` hoặc `--ort cuda13` nếu máy có GPU NVIDIA)
.\vieneu.exe download

# 3. Tổng hợp giọng đọc 48 kHz & mở nghe ngay
.\vieneu.exe speak -v hai_dang -t "Xin chào từ VieNeu Rust trên Windows!" -o hello.wav
Start-Process .\hello.wav

# 4. (Tuỳ chọn) Mở máy chủ HTTP API chuẩn OpenAI tại cổng 8080
.\vieneu.exe serve --host 127.0.0.1 --port 8080
```

### Cách B: Build trực tiếp từ mã nguồn (macOS / Linux / Windows)
Yêu cầu: Rust `1.92+` (Edition 2024).

```bash
git clone https://github.com/vuisme/VieNeu-TTS-Rust.git
cd VieNeu-TTS-Rust

# Build mặc định (100% Pure Rust, không cần CUDA/Xcode):
cargo build --release --bin vieneu
# Tuỳ chọn bật GPU native cho Candle:
#   macOS Apple Silicon: cargo build --release --features metal,accelerate --bin vieneu
#   Linux/Windows CUDA : cargo build --release --features cuda --bin vieneu

# Tải model gốc mặc định (Pure-Rust Candle .safetensors — không cần ONNX Runtime):
./target/release/vieneu download --model base
# Hoặc tải bản GGUF Q8_0 gọn nhẹ 1 file duy nhất (179 MB):
./target/release/vieneu download --model q8
# Hoặc tải bản siêu nhẹ VieNeu-TTS-v3-Nano (24 kHz cho VPS 1-2 vCPU):
./target/release/vieneu download --model nano

# Kiểm tra hệ thống (Candle accelerators, ONNX Runtime, trạng thái model)
./target/release/vieneu info
```

> **Tuỳ chọn tải nâng cao:**
> - Tải kèm tài nguyên nhân bản giọng (`speaker_encoder.onnx` + `denoiser.onnx` + ORT): thêm `--with-clone`
> - Tải qua mirror HuggingFace: `HF_ENDPOINT=https://hf-mirror.com ./vieneu download` (hoặc `--hf-endpoint ...`)
> - Tải bản ONNX cũ thay vì Candle: `./vieneu download --model base --backend onnx`
> - Tải bất kỳ checkpoint fine-tune VieNeu nào trên HuggingFace (`.safetensors` / `.gguf` / ONNX / Nano): `./vieneu download --hf-repo <owner/repo> --hf-rev main`
> - Tự động tải model ở lần chạy đầu tiên nếu thư mục `models/` còn trống: thêm `--auto-download` vào `speak`, `stream`, `clone` hoặc `serve`.

### 🔄 Hướng dẫn Cập nhật / Nâng cấp lên phiên bản mới (Mọi trường hợp)

> [!NOTE]
> **An toàn dữ liệu tuyệt đối khi nâng cấp:** Mọi trọng số model bạn đã tải trong thư mục **`models/`** (`base`, `q8`, `nano`, `enhanced`, custom `--hf-repo`) và toàn bộ hồ sơ giọng nhân bản trong **`voices/`** đều được **giữ nguyên 100%** — khi cập nhật lên `v0.2.1`, bạn **không cần tải lại model** và danh mục **33 giọng mới** trong `assets/voices_v3_turbo.json` sẽ tự động được kích hoạt ngay lập tức (không bị tệp 25 giọng cũ trong `models/` che khuất).

#### Trường hợp 1 — Đang chạy bằng Docker Compose (CPU hoặc GPU NVIDIA trên VPS / Server)
```bash
# 1A. Bản CPU (mặc định dùng tag :latest trong docker-compose.yml):
docker compose pull
docker compose up -d

# 1B. Bản GPU NVIDIA (--profile gpu, dùng tag :cuda12):
docker compose --profile gpu pull vieneu-gpu
docker compose --profile gpu up -d vieneu-gpu

# 2. (Tuỳ chọn) Dọn image cũ không còn sử dụng để tiết kiệm ổ cứng VPS:
docker image prune -f

# 3. Kiểm tra phiên bản mới & xác nhận đã nhận đủ 33 giọng preset:
curl -s http://127.0.0.1:8080/health
docker compose exec vieneu vieneu voices
```
> *Lưu ý nếu trước đó bạn ghim cứng tag cũ (ví dụ `:0.2.0` / `:0.2.0-cuda12`) hoặc dùng tệp `docker-compose.yml` từ thời `v0.1.x`:* hãy tải lại tệp `docker-compose.yml` mới nhất (`curl -fLO https://raw.githubusercontent.com/vuisme/VieNeu-TTS-Rust/main/docker-compose.yml`) — hoặc đổi tag thành `:0.2.1` / `:0.2.1-cuda12` / `:latest` — rồi chạy lại `docker compose pull && docker compose up -d`. Toàn bộ dữ liệu gắn volume `./models` và `./voices` vẫn giữ nguyên.

#### Trường hợp 2 — Đang chạy lẻ bằng `docker run` (không dùng Docker Compose)
```bash
# 2A. Cập nhật container CPU (:latest):
docker pull ghcr.io/vuisme/vieneu-tts-rust:latest
docker rm -f vieneu-tts
docker run -d --name vieneu-tts --restart unless-stopped \
  -p 8080:8080 -v ./models:/app/models -v ./voices:/app/voices \
  ghcr.io/vuisme/vieneu-tts-rust:latest

# 2B. Cập nhật container GPU NVIDIA (:cuda12):
docker pull ghcr.io/vuisme/vieneu-tts-rust:cuda12
docker rm -f vieneu-tts-gpu
docker run -d --gpus all --name vieneu-tts-gpu --restart unless-stopped \
  -p 8080:8080 -v ./models:/app/models -v ./voices:/app/voices \
  ghcr.io/vuisme/vieneu-tts-rust:cuda12
```

#### Trường hợp 3 — Linux / Ubuntu VPS dùng Binary dựng sẵn (CLI hoặc dịch vụ nền `systemd`)
Chạy ngay bên trong thư mục cài đặt hiện tại (ví dụ `/opt/vieneu-linux-x86_64`) để **chỉ thay binary `vieneu`, `assets/` và `runtime/`**, giữ nguyên `models/` và `voices/`:
```bash
# Thay `x86_64` thành `arm64` nếu VPS dùng chip ARM64 (Ampere / Graviton / CAX):
ARCH="x86_64"
curl -fLO "https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest/download/vieneu-linux-${ARCH}.tar.gz"
mkdir -p /tmp/vieneu_upd
tar -xzf "vieneu-linux-${ARCH}.tar.gz" -C /tmp/vieneu_upd

# Nếu đang chạy dịch vụ nền systemd, tạm dừng trước khi thay binary:
sudo systemctl stop vieneu 2>/dev/null || true

# Chép đè binary, danh mục 33 giọng & runtime (KHÔNG động vào models/ và voices/):
cp -f "/tmp/vieneu_upd/vieneu-linux-${ARCH}/vieneu" ./vieneu
chmod +x ./vieneu
cp -rf "/tmp/vieneu_upd/vieneu-linux-${ARCH}/assets" ./
cp -rf "/tmp/vieneu_upd/vieneu-linux-${ARCH}/runtime" ./
rm -rf /tmp/vieneu_upd "vieneu-linux-${ARCH}.tar.gz"

# Khởi động lại systemd (nếu có) & kiểm tra:
sudo systemctl start vieneu 2>/dev/null || true
./vieneu --help | head -n 1
./vieneu voices
```

#### Trường hợp 4 — macOS (Apple Silicon M1–M4 `arm64` & Intel `x86_64` — Binary dựng sẵn)
Chạy ngay bên trong thư mục `vieneu-macos-arm64` (hoặc `vieneu-macos-x86_64`) hiện có:
```bash
# Chọn đúng kiến trúc máy Mac: `arm64` (Apple Silicon M1-M4) hoặc `x86_64` (Intel)
ARCH="arm64"
curl -fLO "https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest/download/vieneu-macos-${ARCH}.tar.gz"
mkdir -p /tmp/vieneu_upd
tar -xzf "vieneu-macos-${ARCH}.tar.gz" -C /tmp/vieneu_upd

cp -f "/tmp/vieneu_upd/vieneu-macos-${ARCH}/vieneu" ./vieneu
chmod +x ./vieneu
cp -rf "/tmp/vieneu_upd/vieneu-macos-${ARCH}/assets" ./
cp -rf "/tmp/vieneu_upd/vieneu-macos-${ARCH}/runtime" ./
rm -rf /tmp/vieneu_upd "vieneu-macos-${ARCH}.tar.gz"

# Gỡ cờ Gatekeeper macOS (nếu cần) & kiểm tra đủ 33 giọng:
xattr -dr com.apple.quarantine . 2>/dev/null || true
./vieneu voices
```

#### Trường hợp 5 — Windows 10 / 11 (PowerShell — Binary dựng sẵn)
Chạy trong thư mục `vieneu` hiện tại (tắt cửa sổ `vieneu.exe serve` nếu đang chạy trước để Windows không khoá tệp `.exe`):
```powershell
# 1. Tải gói phát hành mới nhất ra thư mục tạm
Invoke-WebRequest -Uri "https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest/download/vieneu-windows-x86_64.zip" -OutFile "vieneu-upd.zip"
Expand-Archive -Path "vieneu-upd.zip" -DestinationPath "_upd" -Force

# 2. Chép đè binary, assets (33 giọng) & runtime (giữ nguyên models\ và voices\)
Copy-Item "_upd\vieneu.exe" ".\vieneu.exe" -Force
Copy-Item "_upd\assets" ".\" -Recurse -Force
Copy-Item "_upd\runtime" ".\" -Recurse -Force
Remove-Item "_upd", "vieneu-upd.zip" -Recurse -Force

# 3. Kiểm tra phiên bản & danh mục 33 giọng
.\vieneu.exe --help | Select-Object -First 1
.\vieneu.exe voices
```

#### Trường hợp 6 — Tự biên dịch từ mã nguồn (`git clone` / Cargo)
```bash
git pull origin main
# (Hoặc khoá đúng bản phát hành ổn định: git fetch --tags && git checkout v0.2.1)

# Biên dịch lại theo nền tảng:
cargo build --release --bin vieneu                                  # CPU mặc định (Win / Linux / macOS)
# cargo build --release --features metal,accelerate --bin vieneu    # macOS Apple Silicon (Metal GPU)
# cargo build --release --features cuda --bin vieneu                # Linux / Windows NVIDIA CUDA

# Kiểm tra:
./target/release/vieneu voices
```

#### Trường hợp 7 — Nâng cấp từ `v0.1.x` (ONNX cũ) sang `v0.2.x` (Pure-Rust Candle) HOẶC chỉ cập nhật nóng 33 giọng
- **7A. Đang nâng cấp từ nhánh `v0.1.x` lên `v0.2.1`:** Thư mục `models/` cũ chứa `onnx_update/` vẫn tiếp tục chạy bình thường với `--backend onnx`. Tuy nhiên, để chuyển sang động cơ **Pure-Rust `Candle`** mới (không suy hao `INT8`, hỗ trợ `BF16` CUDA / `FP16` Metal hoặc bản 1 file `GGUF Q8_0` 179 MB nhẹ RAM), sau khi cập nhật binary theo Trường hợp 1–6 ở trên, chỉ cần tải thêm trọng số Candle:
  ```bash
  ./vieneu download                     # Tải base Pure-Rust Candle (.safetensors + MOSS .safetensors, ~343 MB)
  # Hoặc bản nén 1 file GGUF Q8_0 siêu gọn (179 MB):
  ./vieneu download --model q8
  # Hoặc nếu bạn đang dùng model enhanced:
  ./vieneu download --model enhanced --hf-token hf_xxxxxxxxxxxxx
  ```
- **7B. Đã đang chạy `v0.2.0` và chỉ muốn cập nhật nóng đủ 33 giọng ngay lập tức (chưa cần đổi binary / kéo lại Docker image):** Chỉ cần tải tệp `voices_v3_turbo.json` mới đè vào `models/voices_v3_turbo.json` (và `assets/voices_v3_turbo.json` nếu có), sau đó khởi động lại `vieneu serve` nếu đang chạy server:
  ```bash
  # Linux / macOS:
  curl -fSL https://raw.githubusercontent.com/vuisme/VieNeu-TTS-Rust/main/assets/voices_v3_turbo.json -o models/voices_v3_turbo.json
  cp models/voices_v3_turbo.json assets/voices_v3_turbo.json 2>/dev/null || true

  # Windows PowerShell:
  Invoke-WebRequest -Uri "https://raw.githubusercontent.com/vuisme/VieNeu-TTS-Rust/main/assets/voices_v3_turbo.json" -OutFile "models\voices_v3_turbo.json"
  if (Test-Path "assets") { Copy-Item "models\voices_v3_turbo.json" "assets\voices_v3_turbo.json" -Force }
  ```

---

## 4. Danh sách đầy đủ 33 Giọng Đọc Tiếng Việt Hỗ Trợ Sẵn

Thư viện đóng gói sẵn **33 giọng đọc tiếng Việt** (dùng chung cho cả `base`, `q8` GGUF và `enhanced`) phủ đủ **3 miền (21 Bắc · 2 Trung · 10 Nam)** và cả **2 giới tính (18 Nam · 15 Nữ)** trong `assets/voices_v3_turbo.json`.
Bạn có thể gọi giọng bằng **tên có dấu** (`"Hải Đăng"`, `"Bảo Trang"`), **slug không dấu** (`hai_dang` / `bao_trang` — rất tiện cho terminal/API), hoặc **bí danh** (`"Minh Quân Pro"`, `baotrang`, `giahuy`...).

| # | Tên giọng | Slug không dấu | Giới tính | Vùng miền | Phong cách | Bí danh (Aliases) |
| :-: | :--- | :--- | :---: | :---: | :--- | :--- |
| 1 | ⭐ **Adam bựa** | `adam_bua` | Nam | Bắc | Tự nhiên | — |
| 2 | ⭐ **Trúc Ly** | `truc_ly` | Nữ | Bắc | Tự nhiên | — |
| 3 | ⭐ **Thiện Minh** | `thien_minh` | Nam | Bắc | Kể chuyện | `Anh Khôi` |
| 4 | ⭐ **Mai Anh** | `mai_anh` | Nữ | Bắc | Tin tức | — |
| 5 | ⭐ **Hải Đăng** *(Mặc định)* | `hai_dang` | Nam | Bắc | Tự nhiên | `Minh Quân Pro`, `Minh Quân` |
| 6 | ⭐ **Thùy Dung** | `thuy_dung` | Nữ | Nam | Tin tức | — |
| 7 | ⭐ **Thiền Tâm Đức** | `thien_tam_duc` | Nam | Bắc | Kể chuyện | — |
| 8 | ⭐ **Ngọc Huyền** | `ngoc_huyen` | Nữ | Bắc | Tự nhiên | — |
| 9 | ⭐ **Quang Sơn** | `quang_son` | Nam | Trung | Tự nhiên | — |
| 10 | ⭐ **Ngọc Trân** | `ngoc_tran` | Nữ | Trung | Tự nhiên | — |
| 11 | **Adam** | `adam` | Nam | Nam | Tự nhiên | — |
| 12 | **Bảo Trang** *(Mới)* | `bao_trang` | Nữ | Bắc | Tự nhiên | `baotrang` |
| 13 | **Gia Huy** *(Mới)* | `gia_huy` | Nam | Nam | Kể chuyện | `giahuy` |
| 14 | **Hà My** *(Mới)* | `ha_my` | Nữ | Bắc | Tự nhiên | `hamy` |
| 15 | **Hữu Đức** *(Mới)* | `huu_duc` | Nam | Bắc | Tin tức | `huuduc` |
| 16 | **Kim Oanh** *(Mới)* | `kim_oanh` | Nữ | Nam | Đọc truyện | `kimoanh` |
| 17 | **Kim Thanh** | `kim_thanh` | Nữ | Nam | Đọc truyện | — |
| 18 | **Mai Chi** *(Mới)* | `mai_chi` | Nữ | Bắc | Tự nhiên | `maichi` |
| 19 | **Minh Triết** | `minh_triet` | Nam | Nam | Tin tức | — |
| 20 | **Minh Đức** | `minh_duc` | Nam | Bắc | Tin tức | — |
| 21 | **Mỹ Duyên** | `my_duyen` | Nữ | Nam | Đọc truyện | — |
| 22 | **Ngọc Linh** | `ngoc_linh` | Nữ | Bắc | Kể chuyện | — |
| 23 | **Phạm Tuyên** | `pham_tuyen` | Nam | Bắc | Tự nhiên | — |
| 24 | **Quang Minh** *(Mới)* | `quang_minh` | Nam | Bắc | Tin tức | `quangminh` |
| 25 | **Quốc Tuấn** | `quoc_tuan` | Nam | Bắc | Tự nhiên | `Mạnh Dũng` |
| 26 | **Quỳnh Anh** | `quynh_anh` | Nữ | Bắc | Đọc truyện | — |
| 27 | **Thanh Bình** | `thanh_binh` | Nam | Bắc | Kể chuyện | — |
| 28 | **Thái Sơn** | `thai_son` | Nam | Nam | Kể chuyện | — |
| 29 | **Thục Đoan** | `thuc_doan` | Nữ | Nam | Kể chuyện | — |
| 30 | **Tiến Đạt** *(Mới)* | `tien_dat` | Nam | Bắc | Tự nhiên | `tiendat` |
| 31 | **Xuân Vĩnh** | `xuan_vinh` | Nam | Bắc | Tự nhiên | — |
| 32 | **Đoan Trang** | `doan_trang` | Nữ | Bắc | Tự nhiên | — |
| 33 | **Đức Trí** | `duc_tri` | Nam | Nam | Đọc truyện | — |

> *Mẹo tra cứu nhanh ngay trên terminal:*
> ```bash
> ./vieneu voices                        # Liệt kê đủ 33 giọng + các giọng clone đã lưu
> ./vieneu voices --region Nam           # Lọc giọng miền Nam (Bắc | Trung | Nam)
> ./vieneu voices --gender nu --region Bac
> ./vieneu voices --style tin_tuc        # Lọc theo phong cách (tu_nhien | tin_tuc | doc_truyen)
> ./vieneu voices --json                 # Xuất JSON đầy đủ để tích hợp tool khác
> ```

### Ánh xạ bí danh OpenAI TTS SDK (trên HTTP API `/v1/audio/speech`)
Giúp các ứng dụng/SDK vốn gọi OpenAI TTS chạy thẳng sang tiếng Việt mà không cần sửa cấu hình tên giọng:

| OpenAI Voice | Ánh xạ sang giọng VieNeu | Đặc trưng |
| :--- | :--- | :--- |
| `alloy` | **Hải Đăng** (`hai_dang`) | Nam · Bắc · Tự nhiên (mặc định) |
| `echo` | **Minh Đức** (`minh_duc`) | Nam · Bắc · Tin tức |
| `fable` | **Thanh Bình** (`thanh_binh`) | Nam · Bắc · Kể chuyện |
| `onyx` | **Đức Trí** (`duc_tri`) | Nam · Nam · Đọc truyện |
| `nova` | **Ngọc Huyền** (`ngoc_huyen`) | Nữ · Bắc · Tự nhiên |
| `shimmer` | **Mai Anh** (`mai_anh`) | Nữ · Bắc · Tin tức |

### Thẻ cảm xúc nội tuyến & Chuẩn hoá văn bản G2P thuần Rust
Động cơ `sea-g2p` tự động chuẩn hoá số, tiền tệ, phần trăm, ngày giờ, chữ viết tắt song ngữ Việt–Anh (ví dụ `"Giá SP500 hôm nay là 4.200,5 điểm"` → `"giá ét pê năm trăm hôm nay là bốn nghìn hai trăm phẩy năm điểm"`) và hỗ trợ chèn trực tiếp thẻ cảm xúc vào văn bản:

| Thẻ trong văn bản | Token nội bộ | Hiệu ứng |
| :--- | :--- | :--- |
| `[cười]` | `<\|emotion_1\|>` | Bật cười tự nhiên trong câu thoại |
| `[thở dài]` | `<\|emotion_2\|>` | Thở dài nhẹ diễn cảm |
| `[hắng giọng]` | `<\|emotion_3\|>` | Hắng giọng trước khi nói tiếp |

---

## 5. Nhân bản Giọng nói (Zero-Shot Voice Cloning)

`VieNeu-TTS-Rust` tích hợp hoàn chỉnh đường ống **Zero-Shot Voice Cloning** chạy 100% bằng Rust + ONNX Runtime (không cần fine-tune, chỉ cần **1 đoạn ghi âm mẫu ngắn 3.5–5.0 giây**):

```text
Tệp giọng mẫu (.wav / .mp3 / .m4a / .ogg / .flac)
   │
   ▼ 1. Giải mã đơn kênh (WAV thuần Rust; tự fallback FFmpeg cho MP3/M4A/OGG)
   ▼ 2. Cắt khoảng lặng 2 đầu (Edge-only silence trim `top_db = 30`, tối đa 8s, giữ nguyên nhịp thở giữa câu)
   ▼ 3. Phát hiện & tách nhạc nền tự động (AudioSet ONNX -> nếu có BGM, tự tách lời bằng HTDemucs ONNX)
   ▼ 4. Khử nhiễu thông minh (`denoiser.onnx` + Adaptive Denoise Gate):
        • Độ giống formant ≥ 0.94  → Dùng bản khử nhiễu (Accept)
        • Độ giống 0.86 – 0.94     → Trộn 50/50 giữa gốc & khử nhiễu (Blend)
        • Độ giống < 0.86          → Bỏ qua khử nhiễu (Bypass) để bảo vệ chất giọng trầm/khàn
   ▼ 5. Trích xuất đặc trưng kép:
        • `speaker_encoder.onnx` (Kaldi 80-mel Povey) → vector 192 chiều (`speaker_emb`)
        • `moss_audio_tokenizer_encode.onnx` (48 kHz) → chuỗi mã âm học 16 codebook (`ref_codes`)
   ▼ 6. Tổng hợp & chọn lọc Best-of-4 `SECS` (Speaker Encoder Cosine Similarity) → giọng giống mẫu nhất!
```

### Chuẩn bị tệp giọng mẫu để đạt độ giống cao nhất
| Yếu tố | Khuyến nghị tối ưu | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| **Độ dài đoạn mẫu (`--ref`)** | **3.5 – 5.0 giây** | Dưới 2.5s dễ thiếu ngữ điệu; trên 6–8s bị cắt ở ngưỡng 8s và tốn cửa sổ ngữ cảnh. |
| **Chất lượng thu âm** | 1 người nói, ít vang phòng, nói tự nhiên | Nếu tệp mẫu đã thu bằng micro sạch trong phòng kín, có thể thử thêm `--no-denoise` để giữ nguyên 100% âm sắc gốc. |
| **Định dạng đầu vào** | `.wav` (16/24/32-bit PCM hoặc Float32) | Hỗ trợ thêm `.mp3`, `.m4a`, `.ogg`, `.flac`, `.mp4` khi có `ffmpeg` trên `PATH` (hoặc `runtime/ffmpeg.exe` trên Windows). |
| **Đọc chỉ số `SECS`** | `≥ 0.80`: rất giống · `0.70–0.79`: giống tốt · `< 0.65`: nên đổi đoạn mẫu sạch hơn | `vieneu clone` và header `X-SECS` của `/v1/audio/clone` tự động tính và hiển thị điểm này. |
| **Tuỳ chỉnh lấy mẫu** | Mặc định: `--temp 0.8 --top-k 25 --top-p 0.95` | Giảm `--temp 0.65` để giọng ổn định, ít biến thiên; thêm `--no-ref-codes` nếu chỉ muốn giữ âm sắc `speaker_emb` mà không bám nhịp đọc của đoạn mẫu. |

### A. Dùng Voice Cloning qua CLI (Dùng chung thư viện `voices/` với HTTP API)

```bash
# 1. Nhân bản và ĐĂNG KÝ vào thư viện giọng chung (`voices/giong_toi.json`) + đọc thử ngay:
./vieneu clone --ref sample_4s.wav --id giong_toi --name "Giọng Của Tôi" \
  -t "Xin chào, đây là giọng nói đã được nhân bản trực tiếp bằng Rust." \
  -o cloned.wav

# 2. Chỉ đăng ký lưu hồ sơ (không cần sinh audio ngay):
./vieneu clone --ref sample_4s.mp3 --id giong_toi --name "Giọng Của Tôi"

# 3. Tái sử dụng tức thì ở mọi lệnh `speak` / `stream` (không phải mã hoá lại giọng mẫu!):
./vieneu speak  -v giong_toi -t "Đoạn văn mới dùng lại hồ sơ giọng đã lưu." -o out.wav
./vieneu stream -v giong_toi -t "Streaming độ trễ thấp từ giọng nhân bản." -o stream.wav

# 4. Hoặc xuất/đọc từ tệp `.json` ở đường dẫn tuỳ ý:
./vieneu clone --ref sample_4s.wav --save-voice ./my_profile.json
./vieneu speak --voice-file ./my_profile.json -t "Đọc từ tệp hồ sơ rời." -o out2.wav

# 5. Quản lý giọng nhân bản đã lưu:
./vieneu voices                     # Hiển thị cả 33 giọng dựng sẵn + danh sách voices/*.json
./vieneu voices --delete giong_toi  # Xoá hồ sơ giọng nhân bản
```

### B. Dùng Voice Cloning qua HTTP API

```bash
# 1. Đăng ký giọng clone bằng multipart/form-data (hỗ trợ .wav/.mp3/.m4a)
curl -X POST http://127.0.0.1:8080/v1/voices/clone \
  -F "name=Giọng Của Tôi" \
  -F "id=giong_toi" \
  -F "audio=@sample_4s.wav"

# 2. Xem chi tiết giọng vừa lưu (hoặc xem bất kỳ giọng preset nào như /v1/voices/hai_dang)
curl http://127.0.0.1:8080/v1/voices/giong_toi

# 3. Gọi đọc văn bản (batch hoặc streaming) bằng chính voice ID vừa đăng ký
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"voice":"giong_toi","input":"Đây là câu nói dùng giọng clone đã lưu.","response_format":"wav","stream":true}' \
  --output cloned_stream.wav

# 4. Nhân bản + đọc ngay trong 1 request duy nhất (không lưu hồ sơ, trả kèm header X-SECS)
curl -D - -X POST http://127.0.0.1:8080/v1/audio/clone \
  -F "input=Nhân bản nhanh trong một lệnh gọi duy nhất." \
  -F "audio=@sample_4s.wav" \
  --output oneshot_clone.wav

# 5. Xoá hồ sơ giọng clone
curl -X DELETE http://127.0.0.1:8080/v1/voices/giong_toi
```

### C. Dùng Voice Cloning trong code Rust (`vieneu-tts` crate)

```rust
use rand::{SeedableRng, rngs::StdRng};
use std::path::Path;
use vieneu_tts::{
    ModelVariant, SynthParams, VOICE_SAMPLE_RATE, VieNeuEngine, VoiceProfile,
    resolve_home, write_wav_pcm16_mono,
};

fn main() -> Result<(), String> {
    let home = resolve_home(None);
    // Dùng ModelVariant::Base (mặc định mở) hoặc ModelVariant::Enhanced (sau khi tải với HF_TOKEN)
    let mut engine = VieNeuEngine::load_variant(&home, &ModelVariant::Base, 0, true)?;

    // 1. Trích xuất & lưu hồ sơ giọng từ tệp mẫu 3.5-5s
    let profile = engine.enroll_voice_profile(
        Path::new("sample_4s.wav"),
        "Giọng Của Tôi",
        true, // Adaptive Denoise + tách BGM tự động
        true, // Giữ 16-codebook MOSS prompt codes
    )?;
    profile.save_to_file(Path::new("my_voice.json"))?;

    // 2. Nạp lại hồ sơ & tổng hợp giọng nói
    let loaded = VoiceProfile::load_from_file(Path::new("my_voice.json"))?;
    let mut rng = StdRng::seed_from_u64(42);
    let wav = engine.infer_text(
        "Xin chào, đây là giọng nói được nhân bản trực tiếp bằng thư viện Rust!",
        &loaded.speaker_emb,
        loaded.codes.as_deref(),
        &SynthParams::default(),
        true,
        &mut rng,
    )?;

    // 3. Chấm điểm độ tương đồng SECS & lưu WAV 48 kHz
    let secs = engine.measure_similarity_to_emb(&wav, VOICE_SAMPLE_RATE, &loaded.speaker_emb)?;
    println!("SECS = {secs:.3}");
    write_wav_pcm16_mono(Path::new("cloned.wav"), &wav, VOICE_SAMPLE_RATE)?;
    Ok(())
}
```

---

## 6. Hướng dẫn sử dụng HTTP API Chuẩn OpenAI (`vieneu serve`)

Khởi chạy server (mặc định dùng model gốc `base` tại `127.0.0.1:8080`, tự dùng GPU CUDA nếu có).
Mặc định, cả `vieneu serve` và `vieneu worker` sẽ **tự động giải phóng model khỏi RAM/VRAM sau `20 giây` không có request** (đưa RAM tiến trình từ ~1.04–1.46 GB về mức tối thiểu) và **tự nạp lại mượt mà** khi có request mới (các lời gọi `GET /health` hoặc `GET /v1/voices` không đánh thức model). Người dùng có thể tuỳ chỉnh số giây qua `--idle-timeout <giây>` (hoặc biến môi trường `VIENEU_IDLE_TIMEOUT`), hoặc đặt `--idle-timeout 0` để giữ nóng model liên tục không tự unload:

```bash
# Mặc định: tự giải phóng model khỏi RAM/VRAM sau 20 giây nhàn rỗi
./vieneu serve --host 127.0.0.1 --port 8080

# Tuỳ chỉnh thời gian tự giải phóng RAM (ví dụ 120 giây; hoặc VIENEU_IDLE_TIMEOUT=120):
./vieneu serve --host 127.0.0.1 --port 8080 --idle-timeout 120

# Đặt 0 để TẮT tự động unload (giữ nóng model liên tục trong RAM/VRAM, độ trễ thấp nhất):
./vieneu serve --host 127.0.0.1 --port 8080 --idle-timeout 0

# Chạy với model Enhanced (sau khi đã tải bằng HF_TOKEN) và bật Bearer API Key:
./vieneu serve --model enhanced --host 0.0.0.0 --port 8080 --api-key "sk-my-secret"

# Tự động tải model gốc nếu thư mục models/ còn trống:
./vieneu serve --auto-download
```

### Bảng Endpoints đầy đủ

| Method & Route | Mô tả |
| :--- | :--- |
| `GET /health` | Trạng thái server, model, backend (`CUDA`/`CPU`), `model_loaded` (`true`/`false`), `idle_timeout_secs`, `sample_rate` (`48000`), số giọng preset & custom |
| `GET /v1/models` | Danh sách model chuẩn OpenAI (`pnnbao-ump/VieNeu-TTS-v3-Turbo`, `blaze-voice-ai/vienue-v3-turbo-enhanced`, `tts-1`, `tts-1-hd`) |
| `POST /v1/models/unload` | Giải phóng thủ công model khỏi RAM/VRAM ngay lập tức (tự nạp lại ở request tổng hợp tiếp theo) |
| `GET /v1/voices` | Danh sách chi tiết 33 giọng dựng sẵn (`id`, `name`, `region`, `gender`, `style`, `featured`, `aliases`), bí danh OpenAI & giọng clone đã lưu |
| `GET /v1/voices/{id}` | Tra cứu chi tiết 1 giọng theo tên, slug (`hai_dang`), bí danh hoặc ID giọng clone |
| `POST /v1/voices/clone` | Đăng ký tệp giọng mẫu (`multipart/form-data` hoặc JSON `audio_base64`) → lưu vào `voices/<id>.json` |
| `DELETE /v1/voices/{id}` | Xoá hồ sơ giọng clone đã lưu |
| `POST /v1/audio/speech` | Tổng hợp giọng nói chuẩn OpenAI (`wav`, `pcm`, `mp3`/`opus`/`flac` nếu có FFmpeg; hỗ trợ `"stream": true`) |
| `POST /v1/audio/clone` | Nhân bản giọng + đọc văn bản ngay trong 1 request (hỗ trợ cả batch trả `X-SECS` lẫn `"stream": true`) |
| `POST /v1/g2p` | Chuẩn hoá văn bản, tách câu, phiên âm IPA và trả danh sách `token_ids` |

### Dùng trực tiếp với OpenAI SDK (Python / Node.js)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
with client.audio.speech.with_streaming_response.create(
    model="tts-1-hd",
    voice="hai_dang",  # chấp nhận "Hải Đăng", "hai_dang", "alloy", hoặc ID giọng clone "giong_toi"
    input="Xin chào, đây là giọng tiếng Việt gọi qua OpenAI SDK!",
    response_format="wav",
) as resp:
    resp.stream_to_file("hello.wav")
```

---

## 7. Tóm tắt Lệnh CLI & Cấu trúc Workspace

```bash
./vieneu info                                         # Kiểm tra tăng tốc Candle (CPU/CUDA/Metal/Accelerate), ORT & model
./vieneu download [--model base|q8|nano|enhanced|all] [--backend auto|candle|onnx] [--with-clone] [--hf-repo owner/repo] [--hf-token hf_xxx]
./vieneu voices [--model base|nano] [--region Bắc|Trung|Nam] [--gender nam|nu] [--style tu_nhien|tin_tuc|doc_truyen] [--json] [--delete <id>]
./vieneu g2p "Giá SP500 là 4.200,5 điểm. [cười]"      # Kiểm tra chuẩn hoá + IPA + tokens
./vieneu speak  [--backend auto|candle|onnx] [--model base|q8|nano|enhanced] -v hai_dang -t "Xin chào!" -o out.wav
./vieneu stream [--backend auto|candle|onnx] [--model base|q8|nano] -v hai_dang -t "Xin chào!" -o s.wav
./vieneu clone  --ref sample.wav --id my_voice -t "Thử giọng." -o clone.wav
./vieneu serve  [--backend auto|candle|onnx] [--model base|q8|nano|enhanced] --host 127.0.0.1 --port 8080 [--idle-timeout 20|0|<giây>]
./vieneu worker [--backend auto|candle|onnx] [--model base|q8|nano] [--idle-timeout 20|0|<giây>]
```

```text
VieNeu-TTS-Rust/
├── .github/workflows/
│   ├── ci.yml                     # CI đa nền tảng (Windows / Linux / macOS ARM64 & Intel)
│   ├── release.yml                # Tự đóng gói 5 bản phát hành (Win / Linux x86_64 & ARM64 / macOS ARM64 & Intel) khi gắn tag v*
│   └── docker.yml                 # Tự build & đẩy Docker image đa kiến trúc (CPU amd64/arm64 & CUDA 12) lên GHCR
├── assets/
│   └── voices_v3_turbo.json       # 33 giọng đọc tiếng Việt 3 miền dựng sẵn (Apache-2.0)
├── crates/
│   ├── sea-g2p/                   # Chuẩn hoá văn bản & G2P tiếng Việt thuần Rust
│   ├── vieneu-tts/                # Thư viện suy luận, Voice Cloning & trình tải HuggingFace/ORT
│   └── vieneu-cli/                # Binary CLI (`vieneu`) + HTTP API Server (`vieneu serve`)
├── docs/
│   ├── index.html                 # Studio Web Audio Player (GitHub Pages) phát trực tiếp 9 mẫu so sánh A/B
│   ├── compare/                   # 9 mẫu WAV đối chiếu mọi loại Model & Backend (Candle / Enhanced / Nano / ONNX / Python)
│   └── images/                    # Ảnh bìa Hero 4K & bảng so sánh hiệu năng 4K
├── examples/
│   └── compare/                   # 4 mẫu WAV gốc (v0.1.x) giữ tương thích ngược link cũ
├── Dockerfile                     # Multi-stage Docker image (amd64 & arm64, hỗ trợ CPU & NVIDIA CUDA 12/13)
├── docker-compose.yml             # Khởi chạy nhanh 1 lệnh cho CPU & GPU NVIDIA (--profile gpu)
├── Cargo.toml
├── CHANGELOG.md                   # Lịch sử thay đổi chi tiết qua từng phiên bản
├── LICENSE                        # Apache License 2.0
└── README.md
```

---

## 8. Ghi công & Giấy phép

- Dự án phát hành theo giấy phép **Apache License 2.0** (xem [LICENSE](LICENSE)).
- Trọng số mô hình & thành phần nguồn mở thượng nguồn:
  - [`pnnbao97/VieNeu-TTS`](https://github.com/pnnbao97/VieNeu-TTS), [`pnnbao-ump/VieNeu-TTS-v3-Turbo`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) & [`pnnbao-ump/VieNeu-TTS-v3-Nano`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Nano) (Apache-2.0)
  - [`blaze-voice-ai/vienue-v3-turbo-enhanced`](https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced) (Gated Repo — Cần Accept & `HF_TOKEN`)
  - [`pnnbao97/sea-g2p`](https://github.com/pnnbao97/sea-g2p) (Apache-2.0)
  - [`OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano`](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano) & [`MOSS-Audio-Tokenizer-Nano-ONNX`](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX)
  - [`huggingface/candle`](https://github.com/huggingface/candle) & [`microsoft/onnxruntime`](https://github.com/microsoft/onnxruntime)
