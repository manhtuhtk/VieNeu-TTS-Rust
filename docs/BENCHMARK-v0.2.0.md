# Benchmark v0.2.0 — GPU RTX 3060 & CPU Intel Gen 13 (lưu trữ)

> Số đo của bản `v0.2.0`, giữ lại để tham khảo. Kết quả mới nhất, đo tự động trên Windows / Linux x64 / Linux ARM64 / macOS kèm audio mẫu: [docs/bench](bench/README.md). Quay lại [README](../README.md).

![VieNeu-TTS-Rust — So sánh thực chiến Rust vs Python gốc & 4 tính năng nổi bật](images/benchmark-4k.png)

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
