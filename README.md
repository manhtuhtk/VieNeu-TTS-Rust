# VieNeu-TTS-Rust

[![CI](https://github.com/vuisme/VieNeu-TTS-Rust/actions/workflows/ci.yml/badge.svg)](https://github.com/vuisme/VieNeu-TTS-Rust/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/vuisme/VieNeu-TTS-Rust?color=f97316&label=Release)](https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-22d3ee.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20(x86__64%20%26%20ARM64)%20%7C%20macOS%20%7C%20Docker-10b981.svg)](https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest)

![VieNeu-TTS-Rust — Giọng đọc AI tiếng Việt 48 kHz & nhân bản giọng, thuần Rust](./docs/images/hero-4k.png)

**Đọc văn bản tiếng Việt thành giọng nói 48 kHz bằng một file chạy duy nhất — không Python, không PyTorch.**
Gồm thư viện Rust (`vieneu-tts`), CLI (`vieneu`) và HTTP API tương thích OpenAI (`vieneu serve`), chạy mô hình [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) v3-Turbo (48 kHz) và v3-Nano (24 kHz).

- **33 giọng dựng sẵn** 3 miền Bắc · Trung · Nam, và **nhân bản giọng** từ 3–5 giây ghi âm.
- **Chạy được mọi nơi:** Windows, Linux x64/ARM64, macOS, Docker; CPU, NVIDIA CUDA hoặc Apple Metal.
- **Nhẹ & CPU-first mặc định:** mặc định chạy **Rust thuần trên CPU** (thư viện [Candle](https://github.com/huggingface/candle)) trên mọi nền tảng; tăng tốc **GPU (Metal / CUDA)** là tuỳ chọn bật thêm qua `--gpu` hoặc `VIENEU_DEVICE=gpu`. Bản `q8` chỉ là 1 file ~186 MB (179 MiB GGUF). Toàn bộ lõi TTS & streaming `v3-Turbo` chạy 100% thuần Rust Candle (không dùng ONNX Runtime; thư viện `onnxruntime` CPU nhỏ kèm sẵn chỉ nạp động khi nhân bản giọng `speaker_encoder.onnx`, chạy model `nano` hoặc `--backend onnx`).
- **Sẵn để tích hợp:** HTTP API đúng chuẩn OpenAI TTS (dùng được với OpenAI SDK), streaming, tự giải phóng RAM khi nhàn rỗi.

> [!TIP]
> **Có gì mới ở `v0.2.8`:**
> - **Động cơ GPU thông lượng cao (Pure-Rust Candle `v3-Turbo` — NVIDIA CUDA & Apple Metal):** *Device-Resident Zero-Sync Decode* + *Static/Ring KV Cache* + **CUDA Graphs** (`--no-cuda-graphs` / `VIENEU_CUDA_GRAPHS=0`), **Static Batching** (`--max-batch-size <1–64>`, mặc định `32` trên GPU) tăng tốc văn bản dài / sách nói / nhân bản giọng Best-of-4 / gom batch HTTP / `worker` nhiều `scenes`, và **Continuous Batching Streaming** (`--max-streams <1–64>`, mặc định `16` luồng đồng thời trên 1 GPU, `leadin=2, K=4`). Xem [mục 2](#động-cơ-gpu-thông-lượng-cao-pure-rust-candle-v3-turbo).
> - **Từ `v0.2.7` — Sửa lỗi rerank giọng clone đã lưu & `--clone-candidates <1–4>` (`#5`):** không còn sinh thừa 4 bản rồi bỏ 3 khi thiếu `speaker_encoder.onnx` (~3,5–4× nhanh hơn); tách `raw_ref_emb` theo từng `VoiceProfile` tránh chấm nhầm giọng trên server/worker; đặt `--clone-candidates 1` để tắt rerank lấy độ trễ thấp.
> - **Từ `v0.2.6` / `v0.2.5`:** **Ngữ cảnh → Ngữ điệu tự động (`--prosody auto`)**, **`--speed <0.5–2.0>`** giữ cao độ giọng, và **🧪 cảm xúc do model tự sinh + `--emotion-ref`** *(Đang thử nghiệm / Experimental)* — 🎧 [Emotion Studio 36 mẫu](https://vuisme.github.io/VieNeu-TTS-Rust/emotions/) · [bảng Markdown](docs/emotions/README.md) · [CHANGELOG](CHANGELOG.md).

**Mục lục:** [Bắt đầu nhanh](#1-bắt-đầu-nhanh) · [Hiệu năng](#2-hiệu-năng) · [Chọn model](#3-chọn-model) · [Dùng CLI](#4-dùng-cli) · [HTTP API](#5-http-api-chuẩn-openai) · [Giọng đọc, Ngữ cảnh & Cảm xúc](#6-giọng-đọc-ngữ-cảnh--cảm-xúc) · [Nhân bản giọng](#7-nhân-bản-giọng) · [Cấu hình & tinh chỉnh](#8-cấu-hình--tinh-chỉnh) · [Docker](#9-docker) · [Cập nhật & build](#10-cập-nhật--build-từ-mã-nguồn)

---

## 1. Bắt đầu nhanh

Tải gói cho máy của bạn từ [Releases](https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest) (đã kèm 33 giọng; thư mục `runtime/` kèm sẵn ONNX Runtime CPU gọn nhẹ cho tính năng clone / `nano`):

| Máy | Tệp | Mặc định (0 cờ) | Tuỳ chọn GPU (`--gpu` / `VIENEU_DEVICE=gpu`) |
| :--- | :--- | :--- | :--- |
| Windows 10/11 x64 | `vieneu-windows-x86_64.zip` | Candle CPU (AVX2 / AVX-512) | Bản nén là **CPU phổ thông**; để bật **Candle CUDA** (batching + CUDA Graphs) hãy tự build `--features cuda` hoặc dùng Docker `:cuda12` (WSL2). Dùng `download --ort cuda --backend onnx` chạy đồ thị ONNX CUDA cũ (`batch = 1`) |
| Linux x64 (glibc 2.27+) | `vieneu-linux-x86_64.tar.gz` | Candle CPU (AVX2 / AVX-512) | Bản nén là **CPU phổ thông**; để bật **Candle CUDA** (batching + CUDA Graphs) hãy dùng **Docker `:cuda12`** hoặc tự build `--features cuda`. Dùng `download --ort cuda --backend onnx` chạy đồ thị ONNX CUDA cũ (`batch = 1`) |
| Linux ARM64 (Ampere, Graviton…) | `vieneu-linux-arm64.tar.gz` | Candle CPU (NEON / dotprod) | – |
| macOS Apple Silicon | `vieneu-macos-arm64.tar.gz` | Candle CPU (Accelerate + NEON) | **Đã biên dịch sẵn `--features metal,accelerate`:** thêm `--gpu` hoặc `VIENEU_DEVICE=gpu` chạy thẳng **Candle Apple Metal GPU (F16)** có Static Batching & Continuous Streaming |
| macOS Intel | `vieneu-macos-x86_64.tar.gz` | Candle CPU (Accelerate + AVX2) | – *(chủ đích giữ CPU ổn định, không bật Metal trên iGPU Intel/AMD cũ)* |
| Docker | `ghcr.io/vuisme/vieneu-tts-rust:latest` / `:cuda12` | `:latest` = CPU · `:cuda12` = **Candle CUDA BF16 / Q8_0** | `:cuda12` biên dịch sẵn `--features cuda` + đặt sẵn `VIENEU_DEVICE=gpu` (batching + CUDA Graphs; xem [Docker](#9-docker)) |

> [!NOTE]
> **Triết lý CPU-first & cách bật GPU khi cần:**
> - Khi gõ lệnh mặc định không cờ (`vieneu speak`, `vieneu serve`, `vieneu worker`), chương trình luôn chạy **CPU-first** (nhanh, ổn định, không tốn VRAM, nhất quán trên mọi máy).
> - **Bật GPU trên macOS Apple Silicon:** gói `vieneu-macos-arm64.tar.gz` đã biên dịch sẵn `--features metal,accelerate` — chỉ cần thêm `--gpu` (hoặc `export VIENEU_DEVICE=gpu`) để chạy **Candle Apple Metal F16** (có Static Batching & Continuous Streaming).
> - **Bật GPU NVIDIA trên Windows/Linux** (chọn 1 trong 3 cách; lưu ý 2 file nén `vieneu-windows-x86_64.zip` và `vieneu-linux-x86_64.tar.gz` là bản **CPU phổ thông** không gắn cứng CUDA Toolkit để chạy ngay trên mọi máy không có GPU NVIDIA):
>   1. **Docker `:cuda12` (Candle CUDA `v3-Turbo` + CUDA Graphs + Batching — khuyên dùng trên Linux / WSL2):** kéo `ghcr.io/vuisme/vieneu-tts-rust:cuda12` (đã biên dịch `--features cuda` và đặt sẵn `VIENEU_DEVICE=gpu`; dành cho GPU NVIDIA Ampere trở lên: RTX 30xx/40xx/50xx/A100/L4, `sm >= 8.0`).
>   2. **Tự biên dịch từ mã nguồn (Candle CUDA `v3-Turbo` + CUDA Graphs + Batching):** `cargo build --release --features cuda --bin vieneu` (hỗ trợ cả đời GPU Turing `sm_75` như RTX 20xx / T4), sau đó chạy kèm `--gpu` hoặc `VIENEU_DEVICE=gpu`.
>   3. **Dùng chính gói tải sẵn (ONNX CUDA cũ, `batch = 1`):** chạy `vieneu download --ort cuda` + `vieneu download --backend onnx`, rồi thêm `--gpu` (chỉ chạy đồ thị ONNX cũ, không có batching/CUDA Graphs của Candle `v3-Turbo`).
> - Nếu truyền `--gpu` nhưng máy thiếu driver/runtime GPU, chương trình sẽ **in `[cảnh báo]` cụ thể** ra `stderr` kèm hướng dẫn và tự lùi an toàn về CPU. Chạy `vieneu info` để kiểm tra chi tiết SIMD, RAM, GPU và model đã tải.

**Linux / macOS** (đổi tên tệp theo máy; ví dụ dưới là Linux x64):

```bash
curl -fLO https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest/download/vieneu-linux-x86_64.tar.gz
tar -xzf vieneu-linux-x86_64.tar.gz && cd vieneu-linux-x86_64
# macOS tải qua trình duyệt: xattr -dr com.apple.quarantine .

./vieneu download                      # tải model mặc định `base` (~343 MB)
./vieneu speak -v hai_dang -t "Xin chào, đây là giọng tiếng Việt thuần Rust!" -o hello.wav
./vieneu serve --host 0.0.0.0 --port 8080   # (tuỳ chọn) mở HTTP API
```

**Windows (PowerShell):**

```powershell
Invoke-WebRequest "https://github.com/vuisme/VieNeu-TTS-Rust/releases/latest/download/vieneu-windows-x86_64.zip" -OutFile vieneu.zip
Expand-Archive vieneu.zip -DestinationPath vieneu -Force; Set-Location vieneu

.\vieneu.exe download
.\vieneu.exe speak -v hai_dang -t "Xin chào từ VieNeu Rust trên Windows!" -o hello.wav
Start-Process .\hello.wav
```

Gõ `vieneu --help` để xem toàn bộ lệnh, `vieneu info` để kiểm tra GPU/ONNX Runtime và model đã tải.

---

## 2. Hiệu năng

Đo tự động bằng GitHub Actions ([workflow](.github/workflows/bench.yml)) trên máy ảo CPU của GitHub: cùng một câu ~7 giây, giọng *Hải Đăng*, `--seed 7`, mỗi lượt là một tiến trình mới. Python gốc là `vieneu 3.8.7` chế độ FP32 (ONNX Runtime) — cùng độ chính xác với `base` của Rust. Số liệu từ [lần chạy commit `a8df947`](https://github.com/vuisme/VieNeu-TTS-Rust/actions/runs/50605225101).

**Thời gian sinh giọng (giây, thấp hơn là tốt hơn):**

| Máy (CPU của GitHub runner) | Python FP32 | Rust `v0.2.1` base | **Rust mới** base FP32 | **Rust mới** q8 |
| :--- | :---: | :---: | :---: | :---: |
| Linux x64 — AMD EPYC 7763, 2 nhân / 4 luồng | 4.36 | 9.31 | **3.52** | **3.52** |
| Windows x64 — AMD EPYC 7763, 2 nhân / 4 luồng | 3.37 | 6.48 | **3.12** | **1.98** |
| Linux ARM64 — Neoverse-N2, 4 nhân | 4.89 | 7.22 | **2.67** | **2.27** |
| macOS — Apple M1 (máy ảo, 3 nhân), `--cpu` | 4.31 | 6.88 | **3.16** | **2.75** |

- RAM đỉnh: Python ~1.5 GB · Rust `v0.2.1` base ~1.3 GB · **Rust mới base ~0.7 GB, q8 ~0.4–0.7 GB**.
- Ghim vào 1 core (VPS bị giới hạn CPU, issue #2): q8 trên Windows `110 s → 2.9 s`, trên Linux x64 `43 s → 7.4 s`.
- Máy ảo dùng chung nên số đo dao động giữa các lần chạy (macOS từng chênh gần 2×); hãy so tỉ lệ cũ / mới / Python trong cùng một lần chạy.
- **Nghe audio mẫu và xem số liệu đầy đủ** (từng nền tảng, Rust cũ/mới/Python, chạy ghim 1 core): [docs/bench](docs/bench/README.md) · [trang nghe trực tiếp](https://vuisme.github.io/VieNeu-TTS-Rust/bench/).
- **Số đo thực chiến `v0.2.2` (văn bản ngắn ~5.4s & đoạn dài ~35.5s trên i7-14700F + RTX 3060, đủ 11 chế độ):** [docs/BENCHMARK-v0.2.2.md](docs/BENCHMARK-v0.2.2.md) · [🎧 Studio nghe so sánh trực tiếp A/B](https://vuisme.github.io/VieNeu-TTS-Rust/) *(lưu trữ v0.2.0: [docs/BENCHMARK-v0.2.0.md](docs/BENCHMARK-v0.2.0.md))*.
- **Laptop phổ thông, chỉ CPU (Ryzen 7 7445HS, 6 nhân / 12 luồng), `v0.2.2`:** đoạn dài ~35 s, `q8` sinh trong `6.1 s` (RTF `0.175`, RAM `500 MB`), `base` FP32 `11.7 s` (RTF `0.321`, RAM `719 MB`). [Bảng đầy đủ](docs/BENCHMARK-v0.2.2.md#7-phần-5--máy-thứ-hai-laptop-amd-ryzen-7-7445hs-chỉ-cpu) · [🎧 nghe mẫu](https://vuisme.github.io/VieNeu-TTS-Rust/#laptop-long) · [so với `v0.2.1`](docs/bench-local/README.md).

### Động cơ GPU thông lượng cao (Pure-Rust Candle `v3-Turbo`)

Áp dụng khi chạy GPU với backend Candle `v3-Turbo` — **NVIDIA CUDA** (`BF16` / GGUF `Q8_0`) và **Apple Metal** (`F16`):

- **Device-Resident Zero-Sync Decode + Static/Ring KV Cache + CUDA Graphs:** embedding, tied LM head, `GpuRepHistory` (`ch=0`), lấy mẫu phân tầng 3 mức RVQ và GQA query-folding đều giữ trên GPU (thay thế 17 điểm dừng đồng bộ CPU↔GPU và 27 lần `Tensor::cat` mỗi frame). Trên CUDA, đồ thị được chụp và phát lại theo từng bucket `{1, 2, 4, 8, 16, 32, 64}` và tự lùi về *Device-Resident Eager* nếu phần cứng/driver không hỗ trợ. Có thể tắt bằng `--no-cuda-graphs` hoặc `VIENEU_CUDA_GRAPHS=0`.
- **Static Batching (`--max-batch-size <1–64>`, env `VIENEU_MAX_BATCH_SIZE`, mặc định `32` trên GPU / `1` trên CPU):** kết hợp prefill theo batch căn trái (*left-padded*), giải mã codec `MOSS` theo cửa sổ (`MOSS_BATCH_CHUNK_FRAMES = 16`) và hậu xử lý DSP 48 kHz song song trên CPU (`varispeed`, `WSOLA`, `AcousticShaper`). Tự động tăng tốc cho `speak` văn bản dài / HTTP batch, nhân bản giọng Best-of-N (khử trùng prefill 4×), `worker` nhiều scene và gom nhóm batch liên request trên HTTP.
- **Continuous Batching Streaming (`--max-streams <1–64>`, env `VIENEU_MAX_STREAMS`, mặc định `16` trên GPU / `1` trên CPU):** `TurboStreamScheduler` ghép kênh nhiều luồng HTTP đồng thời trên một GPU với `leadin = 2`, bước `K = 4`, bể codec `MossBatchedStreamPool` căn phải (không tốn chi phí codec cho slot rảnh, hỗ trợ *partial-cache-commit* cho luồng lệch pha), backpressure không khoá qua `try_send` (`4 MiB / 2 MiB` HWM/LWM), giải phóng slot tức thì khi client ngắt kết nối, xen kẽ quantum với request batch và giữ nguyên tự giải phóng model `--idle-timeout`.
- **Tính tất định & tương thích:** hạt giống con `StdRng` theo từng dòng giữ nguyên tính bất biến của `--seed` qua các kích thước batch và số luồng đồng thời. Đường CPU `host_fast` (`FP32` / `Q8_0` SIMD) và ONNX / `v3-Nano` được giữ nguyên hoàn toàn.

**Tự đo thông lượng trên NVIDIA CUDA hoặc Apple Metal** (chỉ cần Python 3 stdlib, không cần cài thư viện ngoài; xem tuỳ chọn đầy đủ bằng `--help`):

```bash
# 1A. NVIDIA CUDA qua Docker :cuda12 (đã đặt sẵn VIENEU_DEVICE=gpu, batch=32, streams=16, CUDA Graphs):
docker run --rm --gpus all -p 8080:8080 -v ./models:/app/models -v ./voices:/app/voices \
  ghcr.io/vuisme/vieneu-tts-rust:cuda12

# 1B. Hoặc chạy binary CLI (gói macos-arm64 tải sẵn, hoặc Linux/Windows tự build `--features cuda`):
./vieneu serve --gpu --max-batch-size 32 --max-streams 16

# 2. Chạy benchmark HTTP (ngắn, dài 35s/180s, clone Best-of-4 khi thêm --clone-voice, và stream 16 CCU):
python3 scripts/bench_gpu_throughput.py --url http://127.0.0.1:8080 --ccu 16
# Tuỳ chọn: --scenarios short,long35,long180,clone,stream --clone-voice <id> --json-out bench.json
```

---

## 3. Chọn model

| `--model` | Dùng khi | Chất lượng & độ chính xác | Tải về | RAM khi chạy CPU |
| :--- | :--- | :--- | :---: | :---: |
| **`base`** *(mặc định ưu tiên)* | Chất lượng giọng gốc tốt nhất trên PC / Mac / Server (RAM ≥ 2 GB, có AVX2) | 48 kHz · FP32 trên CPU · F16 trên Metal · BF16 trên CUDA | ~343 MB | ~0.7 GB |
| **`q8`** | Máy RAM thấp (< 2 GB), VPS KVM thiếu AVX2 (có SSSE3), hoặc ARM64 cần nhanh & nhẹ | 48 kHz · lượng tử Q8_0 (1 file 179 MiB GGUF + từ điển; hỗ trợ cả CPU SIMD lẫn GPU CUDA/Metal) | ~186 MB | ~0.45–0.5 GB |
| **`nano`** | VPS siêu nhỏ 1–2 vCPU / 1 GB RAM | 24 kHz · 11 giọng riêng, chỉ chạy CPU qua ONNX Runtime | ~285 MB | ~0.36 GB |
| **`enhanced`** | Muốn giọng tự nhiên/biểu cảm hơn nữa | 48 kHz · bản tinh chỉnh (repo gated) | ~585 MB | ~0.7 GB |
| `--hf-repo owner/repo` | Model fine-tune của cộng đồng | tự nhận diện `.safetensors` / `.gguf` / ONNX / Nano | tuỳ repo | – |

> [!IMPORTANT]
> **Luồng mặc định ưu tiên `base` & cảnh báo tự động theo phần cứng:**
> - Khi không truyền `--model`, cả `vieneu download` lẫn `vieneu speak`/`serve` đều ưu tiên **`base`** để đảm bảo chất lượng giọng gốc 48 kHz tốt nhất *(nếu bạn chưa tải `base` mà chỉ tải `q8`, chương trình vẫn tự nhận file `q8` trong `models/vieneu-tts-v3-turbo/gguf/`)*.
> - Chương trình sẽ **tự phát hiện và in `[cảnh báo]` ra `stderr`** kèm lệnh chuyển đổi nếu chạy `base` trên môi trường chưa thuận lợi:
>   - **RAM thấp (< 1.8 GB tổng hoặc < 800 MB trống):** gợi ý chuyển sang `--model q8` (~450 MB RAM) hoặc `--model nano` (~360 MB RAM).
>   - **CPU x86_64 thiếu `AVX2+FMA`** *(thường gặp trên VPS KVM cấu hình `kvm64` / `x86-64-v2`)*: cảnh báo `base` FP32 đang chạy nhân vô hướng chậm hơn ~2–3× và gợi ý chuyển sang `--model q8` (có tăng tốc SIMD `SSSE3`) hoặc bật `host-passthrough`.
>   - **Thiếu `base` nhưng trên máy đã có sẵn `nano` hoặc `enhanced`:** báo rõ tên model đã có sẵn để thêm `--model nano` / `VIENEU_MODEL=nano` ngay.
> - Đặt `VIENEU_MODEL=q8` (hoặc `nano`) để **cả `vieneu download` lẫn `vieneu speak`/`serve`** cùng dùng model đó mà không cần lặp lại `--model`.

```bash
./vieneu download                                  # base
./vieneu download --model q8                       # q8 (1 file GGUF, đã gồm codec)
./vieneu download --model nano                     # nano (+ ONNX Runtime CPU)
./vieneu download --model enhanced --hf-token hf_xxx
./vieneu download --hf-repo user/vieneu-finetune   # lưu vào models/user--vieneu-finetune/
./vieneu download --model base --with-clone        # thêm tài nguyên nhân bản giọng
./vieneu download --model base --backend onnx      # đồ thị ONNX cũ (tương thích v0.1.x)
```

- **`enhanced`** là repo gated: đăng nhập HuggingFace, bấm *Accept* tại [blaze-voice-ai/vienue-v3-turbo-enhanced](https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced), tạo token quyền *Read* tại [settings/tokens](https://huggingface.co/settings/tokens), rồi truyền `--hf-token` (hoặc biến `HF_TOKEN`).
- **Mạng chặn HuggingFace / proxy công ty:** dùng mirror `--hf-endpoint https://hf-mirror.com` (hoặc `HF_ENDPOINT`); sau proxy HTTP đặt `HTTPS_PROXY=http://host:port`, proxy SOCKS5 đặt `ALL_PROXY=socks5h://host:port`; proxy có kiểm tra TLS thì thêm `SSL_CERT_FILE` trỏ tới chứng chỉ của proxy. Tải bị đứt sẽ tự nối tiếp.
- Mọi model nằm trong `models/` (cạnh file chạy, hoặc thư mục `--home` / `VIENEU_HOME`); tải thêm model không ghi đè model khác.

---

## 4. Dùng CLI

```bash
# Đọc ra file WAV / streaming độ trễ thấp
./vieneu speak  -v hai_dang -t "Xin chào!" -o out.wav
./vieneu stream -v hai_dang -t "Xin chào!" -o stream.wav      # hoặc --raw-stdout

# Chọn model: tên dựng sẵn, thư mục checkpoint hoặc file .gguf
./vieneu speak --model q8 -v hai_dang -t "Bản GGUF gọn nhẹ." -o q8.wav
./vieneu speak --model ./models/user--vieneu-finetune -v hai_dang -t "Model tự train." -o ft.wav
./vieneu speak --model nano -v minh_quan --steps 8 -t "Bản Nano 24 kHz." -o nano.wav

# Chọn thiết bị / backend (mặc định: CPU-first & Candle thuần Rust)
./vieneu speak --gpu -v hai_dang -t "Bật GPU (Metal trên Mac M-series / CUDA nếu có)." -o gpu.wav
./vieneu speak --backend onnx -v hai_dang -t "Chạy bằng ONNX Runtime CPU." -o o.wav
./vieneu speak --backend onnx --gpu -v hai_dang -t "Chạy ONNX CUDA (sau download --ort cuda)." -o oc.wav
./vieneu speak --cpu -v hai_dang -t "Ép chạy CPU (ghi đè VIENEU_DEVICE=gpu)." -o cpu.wav

# Tiện ích
./vieneu voices --region Nam --gender nu        # lọc giọng; --json để xuất JSON
./vieneu g2p "Giá SP500 là 4.200,5 điểm. [cười]" # xem chuẩn hoá văn bản + IPA + token
./vieneu info                                   # GPU, ONNX Runtime, model đã tải
```

Tuỳ chọn hay dùng: `--speed <0.5–2>` (tốc độ đọc giữ nguyên cao độ giọng), `--seed <n>` (tái lập kết quả), `--temp 0.8 --top-k 25 --top-p 0.95` (lấy mẫu, đủ bảng ở [mục 5](#5-http-api-chuẩn-openai)), `--threads <n>` (số luồng CPU), `--auto-download` (tự tải model còn thiếu). `vieneu <lệnh> --help` liệt kê tuỳ chọn riêng của từng lệnh. Đặt `VIENEU_MODEL=q8` để khỏi gõ `--model` mỗi lần.

**Chuẩn hoá văn bản & Ngữ cảnh tự động (mặc định bật `auto`):** số, tiền tệ, ngày giờ, viết tắt Việt–Anh được tự đọc đúng (ví dụ `4.200,5` → “bốn nghìn hai trăm phẩy năm”). Khi chạy `speak` / `stream` / `serve` / `worker` không truyền cờ, hệ thống **tự bật `--prosody auto`** để ngắt nghỉ theo ngữ cảnh câu thoại, câu hỏi và dấu lửng (`--prosody expressive` để nhấn mạnh hơn, `--prosody off` để đọc phẳng). Xem hướng dẫn chi tiết, bảng tag cảm xúc *(🧪 thử nghiệm)* và ví dụ đầy đủ ở [mục 6](#6-giọng-đọc-ngữ-cảnh--cảm-xúc) hoặc nghe thử 36 mẫu tại [Emotion Studio](https://vuisme.github.io/VieNeu-TTS-Rust/emotions/).

---

## 5. HTTP API chuẩn OpenAI

```bash
./vieneu serve --host 0.0.0.0 --port 8080                      # model tự giải phóng khỏi RAM sau 20 s nhàn rỗi
./vieneu serve --model q8 --port 8080 --idle-timeout 0         # giữ model luôn nóng
./vieneu serve --gpu --max-batch-size 32 --max-streams 16      # GPU CUDA/Metal: static batching & continuous streaming
./vieneu serve --port 8080 --api-key "sk-my-secret"            # bắt buộc Authorization: Bearer
```

<sub>Tuỳ chọn thông lượng GPU cấp server (Candle `v3-Turbo`): `--max-batch-size <1–64>`, `--max-streams <1–64>`, `--no-cuda-graphs` — chi tiết ở [mục 2](#động-cơ-gpu-thông-lượng-cao-pure-rust-candle-v3-turbo) và [mục 8](#8-cấu-hình--tinh-chỉnh).</sub>

```bash
curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"voice":"hai_dang","input":"Xin chào từ VieNeu!","response_format":"mp3"}' -o hello.mp3
```

| Route | Chức năng |
| :--- | :--- |
| `POST /v1/audio/speech` | Đọc văn bản (`wav`, `pcm`; `mp3`/`opus`/`flac`/`aac` khi có `ffmpeg`; `"stream": true` để stream, chỉ áp dụng cho `wav`/`pcm`) |
| `POST /v1/audio/clone` | Nhân bản giọng + đọc trong 1 request (trả điểm giống giọng ở header `X-SECS`) |
| `GET /v1/voices` · `GET /v1/voices/{id}` | Danh sách / chi tiết giọng (cả giọng nhân bản) |
| `POST /v1/voices/clone` · `DELETE /v1/voices/{id}` | Lưu / xoá giọng nhân bản (`voices/<id>.json`) |
| `GET /v1/models` · `POST /v1/models/unload` | Danh sách model / giải phóng model khỏi RAM ngay |
| `POST /v1/g2p` | Chuẩn hoá văn bản, kế hoạch chia đoạn ngữ cảnh (`prosody`/`emotion`/`varispeed`/`gap_secs`), phiên âm IPA, token |
| `GET /health` | Trạng thái server, backend, `max_batch_size`, `max_streams`, `cuda_graphs` (không đánh thức model đang ngủ) |

Dùng với OpenAI SDK — các tên giọng OpenAI được ánh xạ sẵn (`alloy`→Hải Đăng, `echo`→Minh Đức, `fable`→Thanh Bình, `onyx`→Đức Trí, `nova`→Ngọc Huyền, `shimmer`→Mai Anh):

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
with client.audio.speech.with_streaming_response.create(
    model="tts-1-hd", voice="hai_dang", input="Xin chào từ OpenAI SDK!", response_format="wav",
) as resp:
    resp.stream_to_file("hello.wav")
```

Chạy dưới `systemd`: `ExecStart=/opt/vieneu/vieneu serve --host 0.0.0.0 --port 8080`, `Restart=on-failure` (server dừng êm khi nhận `SIGTERM`).

**Tham số tổng hợp** — dùng chung cho CLI, HTTP API và `worker`, cùng khoảng giá trị. Giá trị ngoài khoảng được kẹp về biên, giá trị sai kiểu bị từ chối. Cờ truyền cho `vieneu serve` / `vieneu worker` là mặc định; từng request ghi đè được.

| HTTP / worker (JSON) | CLI | Khoảng (mặc định) |
| :--- | :--- | :--- |
| `temperature` | `--temp` | 0–1.5 (0.8) |
| `top_k` · `topK` | `--top-k` | 0–100 (25) |
| `top_p` · `topP` | `--top-p` | 0.1–1 (0.95) |
| `repetition_penalty` · `repetitionPenalty` | `--rep-penalty` | 1–2 (1.2) |
| `repetition_window` · `repetitionWindow` | `--rep-window` | 0–256 (64) |
| `max_new_frames` · `maxNewFrames` | `--max-new-frames` | 50–1200 (300) |
| `max_chars` · `maxChars` | `--max-chars` | 60–400 (180) |
| `babble_retries` · `babbleRetries` | `--babble-retries` | 0–3 (2) |
| `clone_candidates` · `cloneCandidates` | `--clone-candidates` | 1–4 (4; đặt 1 để tắt rerank SECS trên `v3-Turbo`, tự bỏ qua nếu thiếu `speaker_encoder.onnx`) |
| `denoise` · `use_ref_codes` (`useRefCodes`) | `--no-denoise` · `--no-ref-codes` | true/false (true) |
| `seed` | `--seed` | số nguyên ≥ 0 |
| `speed` | `--speed` | 0.5–2 (1, giữ nguyên cao độ giọng — mọi model) |
| `prosody` | `--prosody` | `auto` *(mặc định bật)* · `expressive` · `off` (cũng nhận `true`/`false`) |
| `style` | `--style` | `auto` *(mặc định)* · `tu_nhien` · `tin_tuc` · `doc_truyen` |
| `emotion` | `--emotion` | `neutral` · `vui` · `buon` · `gian` · `gap_gap` · `thi_tham` · `ke_chuyen` · `kinh_di` · `trang_trong` (`neutral`) — *🧪 thử nghiệm* |
| `emotion_strength` · `emotionStrength` | `--emotion-strength` | 0–2 (1; chỉ tác động `vui`/`buon`/`gian`/`gap_gap` trên họ `v3-Turbo`; 0 = tắt) — *🧪 thử nghiệm* |
| `emotion_ref` · `emotionRef` | `--emotion-ref` | tên giọng / `id` giọng clone (`none` để xoá; CLI/server default nhận thêm tệp `.wav`/`.json`; HTTP request chặn tệp cục bộ) — *🧪 thử nghiệm* |
| `emotion_ref_weight` · `emotionRefWeight` | `--emotion-ref-weight` | 0–1 hoặc `auto` (`auto`: mẫu cùng người nói trộn 100%, khác người nói 35%; ghi `auto` để bỏ mức mặc định của server) — *🧪 thử nghiệm* |
| `steps` · `cfg` · `sway` | `--steps` · `--cfg` · `--sway` | chỉ model `nano`: 1–64 (16) · 0–10 (3) · -2–2 (0) |

- Trường `voice` nhận: tên/slug có sẵn, tên giọng OpenAI, hoặc id giọng clone đã lưu (cả CLI `-v` và `worker`).
- `/v1/audio/clone` và `/v1/voices/clone` nhận các trường trên ở cả JSON lẫn `multipart/form-data`; tệp mẫu đặt ở trường `audio`, `file` hoặc `ref`.
- Header phản hồi: `X-Synthesis-Ms`, `X-Audio-Seconds`, `X-RTF`, `X-Backend`, `X-SECS` (clone). `X-VieNeu-Warning` khi `steps`/`cfg`/`sway` gửi cho model không phải `nano`, hoặc `emotion_strength`/`emotion_ref_weight` gửi cho `nano` (bị bỏ qua); `X-VieNeu-Stream: buffered` khi xin stream với `mp3`/`opus`/`flac`/`aac` (trả cả tệp một lần).

**`vieneu worker`** — daemon JSON-lines cho ứng dụng nhúng (mỗi dòng stdin một request, mỗi dòng stdout một sự kiện; tự giải phóng model sau `--idle-timeout` giây):

```bash
echo '{"id":"1","directory":"/tmp/out","scenes":[{"narration":"Xin chào.","voice":"hai_dang"}],"options":{"seed":7,"top_k":25}}' \
  | ./vieneu worker --model q8
```

- Request: `directory` (thư mục ghi `scene-<n>.wav`, phải tồn tại), `scenes` (1–60 phần tử `{narration, voice?, prosody?, style?, emotion?, emotionStrength?, emotionRef?, emotionRefWeight?, options?}`, mỗi đoạn ≤ 600 ký tự), `voice` mặc định, `outputOffset`, `stream`, `referenceAudio` (đường dẫn mẫu để nhân bản), `voiceProfile` (hồ sơ `.json`), `options` (tham số ở bảng trên, mặc định `prosody: "auto"`; `threads` 0–16 trong JSON chỉ áp dụng cho session ONNX lúc nạp model — với backend mặc định Candle hãy truyền `--threads <N>` khi khởi chạy `vieneu worker`). `{"action":"unload"}` giải phóng model ngay.
- Sự kiện: `loading`, `loaded`, `scene` (xong một đoạn), `audio` (khi `stream`: PCM base64 từng phần), `timing`, `complete`, `error`, `unloaded`.

---

## 6. Giọng đọc, Ngữ cảnh & Cảm xúc

### 6.1 Danh mục 33 giọng dựng sẵn

33 giọng dùng chung cho `base`, `q8`, `enhanced` (21 Bắc · 2 Trung · 10 Nam; 18 nam · 15 nữ). Gọi bằng tên có dấu (`"Hải Đăng"`), slug (`hai_dang`) hoặc bí danh. ⭐ = giọng nổi bật.

| Miền | Nam | Nữ |
| :--- | :--- | :--- |
| **Bắc** | ⭐ `hai_dang` Hải Đăng *(mặc định)* · ⭐ `adam_bua` Adam bựa · ⭐ `thien_minh` Thiện Minh · ⭐ `thien_tam_duc` Thiền Tâm Đức · `huu_duc` Hữu Đức · `minh_duc` Minh Đức · `pham_tuyen` Phạm Tuyên · `quang_minh` Quang Minh · `quoc_tuan` Quốc Tuấn · `thanh_binh` Thanh Bình · `tien_dat` Tiến Đạt · `xuan_vinh` Xuân Vĩnh | ⭐ `truc_ly` Trúc Ly · ⭐ `mai_anh` Mai Anh · ⭐ `ngoc_huyen` Ngọc Huyền · `bao_trang` Bảo Trang · `ha_my` Hà My · `mai_chi` Mai Chi · `ngoc_linh` Ngọc Linh · `quynh_anh` Quỳnh Anh · `doan_trang` Đoan Trang |
| **Trung** | ⭐ `quang_son` Quang Sơn | ⭐ `ngoc_tran` Ngọc Trân |
| **Nam** | `adam` Adam · `gia_huy` Gia Huy · `minh_triet` Minh Triết · `thai_son` Thái Sơn · `duc_tri` Đức Trí | ⭐ `thuy_dung` Thùy Dung · `kim_oanh` Kim Oanh · `kim_thanh` Kim Thanh · `my_duyen` Mỹ Duyên · `thuc_doan` Thục Đoan |

Phong cách (tự nhiên / tin tức / kể chuyện / đọc truyện) và bí danh: `./vieneu voices` hoặc `--style tin_tuc`. Model `nano` có 11 giọng riêng: `./vieneu voices --model nano`.

### 6.2 Ngữ cảnh → Ngữ điệu *(Chính thức · Mặc định bật `auto`)*

Từ `v0.2.5`, mọi lệnh (`speak`, `stream`, `clone`, `serve`, `worker`, `g2p`) đều **tự bật `--prosody auto` theo mặc định**. Hệ thống phân tích văn bản tiếng Việt trước khi gấp dấu câu để tự nhận diện: lời thoại (`— …`), câu hỏi (`?`), câu cảm thán (`!`), câu lắng đọng/dấu lửng (`…`), câu dẫn truyện và câu tin tức/số liệu — từ đó chia nhịp nghỉ đa tầng và điều chỉnh nhịp đọc tự nhiên **mà không cần chèn thêm tag**.

| Chế độ (`--prosody` / JSON `prosody`) | Trạng thái | Cơ chế xử lý | Khi nào nên dùng |
| :--- | :---: | :--- | :--- |
| **`auto`** *(hoặc `true`)* | **Mặc định bật** | Tự nhận diện dấu `…`, `?`, `!`, lời thoại `— …`, số liệu; điều phối nhịp nghỉ 8 tầng & co giãn nhẹ (`0.985×–1.010×`), giữ màu âm gốc tự nhiên | Dùng hàng ngày cho đọc bài, tin tức, hội thoại, chatbot — không cần thêm cờ |
| **`expressive`** *(alias: `vivid`, `manh`)* | Chính thức | Tự tách riêng câu trầm tư (`…`, `0.965×`, nghỉ `1.30×`, âm ấm `StoryWarm`) và đẩy rõ lời thoại / cảm thán (`!`, `1.030×`, sáng giọng `HappyBright`) | Đọc truyện dài, lồng tiếng video Reels/YouTube từ văn xuôi không cần gõ tag |
| **`off`** *(hoặc `false`, `flat`)* | Chính thức | Tắt tự điều phối ngữ cảnh, chia đoạn phẳng như `v0.2.4` *(các tag gõ tay vẫn hoạt động)* | Khi cần giọng đọc đều nhịp tuyệt đối hoặc so sánh A/B với bản cũ |

- **Nhận diện theo từ nguyên vẹn:** các từ khoá ngữ cảnh chỉ khớp khi đứng thành từ riêng (`của` không còn bị tính là thán từ `ủa`).
- **Tông kinh dị không tự bật ở `auto`:** các cụm như `sau gáy`, `máu chảy` cũng xuất hiện trong văn bản y tế, tin tức, nên chỉ làm tối giọng khi dùng `--prosody expressive`, `--emotion kinh_di`, hoặc khi văn bản đã có tag `[kinh dị]` ở phía trước (tag đứng riêng một dòng cũng tính); `[/emotion]` hoặc `[bình thường]` kết thúc đoạn kinh dị.
- **Lời thoại nhận theo cấu trúc câu:** gạch đầu dòng `—`, hoặc phần trong ngoặc kép là một câu nói (`Ông nói: "…"`). Cụm ngắn trong ngoặc kép giữa câu (`thị trường "đóng băng"`, tên chương trình) và chữ `này,` giữa câu không còn bị tính là lời thoại. Câu nói kéo dài nhiều câu trong một cặp ngoặc `“…”` được giữ nhãn lời thoại đến khi đóng ngoặc.
- **Dấu lửng cuối câu dài là liệt kê:** câu trên 12 từ kết thúc bằng `…` (`nông sản, lâm sản, khoáng sản...`) vẫn nghỉ dài sau dấu lửng nhưng không bị đọc chậm kiểu trầm tư.
- **Đọc nguyên văn một cụm trong ngoặc vuông:** thêm `\` phía trước (`\[tin tức]`) để engine đọc thành chữ thay vì hiểu là tag.

```bash
# 1. Mặc định không cần truyền cờ -> tự chạy --prosody auto:
./vieneu speak -v hai_dang -t "Chiều mưa hôm ấy, con phố bỗng lặng lẽ… — Đi đâu thế? Quay lại đây đi!" -o auto.wav

# 2. Nhấn mạnh tương phản ngữ cảnh cho đọc truyện / video không gắn tag:
./vieneu speak -v hai_dang --prosody expressive -t "Chiều mưa hôm ấy, con phố bỗng lặng lẽ… — Đừng đi mà, ở lại đây đi!" -o expressive.wav

# 3. Tắt điều phối ngữ cảnh về đọc phẳng & xem kế hoạch chia đoạn bằng `g2p`:
./vieneu speak -v hai_dang --prosody off -t "Đọc phẳng truyền thống." -o flat.wav
./vieneu g2p --prosody expressive -f truyen.txt

# 4. Qua HTTP API (`prosody` mặc định là "auto" nếu không gửi):
curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"voice":"hai_dang","input":"Đêm mùa đông năm ấy… — Con đã về rồi đấy à?","prosody":"expressive"}' -o story.wav
```

### 6.3 Cảm xúc mở rộng & `--emotion-ref` *(🧪 Đang thử nghiệm)*

> [!NOTE]
> **Tính năng đang thử nghiệm (`Experimental`):** Các tiếng đệm gốc của model (`[cười]`, `[thở dài]`, `[hắng giọng]`) hoạt động ổn định sẵn; riêng nhóm **cảm xúc mở rộng (`--emotion`, tag cảm xúc `[vui]`/`[kinh dị]`/…, và `--emotion-ref`)** hiện đang ở trạng thái **thử nghiệm** — mức độ tương phản phụ thuộc vào từng chất giọng và đang tiếp tục được tinh chỉnh. Nghe đối chiếu trực tiếp 36 mẫu WAV 48 kHz + bảng số đo tại **[🎧 Studio Ngữ cảnh & Cảm xúc](https://vuisme.github.io/VieNeu-TTS-Rust/emotions/)** ([bảng Markdown](docs/emotions/README.md)).

**Các sắc thái cảm xúc (`--emotion` / JSON `emotion` / tag trong văn bản):**

| Giá trị `--emotion` | Tag trong văn bản | Cách tạo | Chi tiết |
| :--- | :--- | :---: | :--- |
| `neutral` *(mặc định)* | `[bình thường]`, `[/emotion]` | — | Theo chế độ `--prosody` |
| `vui` *(alias: `happy`)* | `[vui]`, `[hào hứng]` | **Model** | Liều 9, nghỉ `0.90×`. Thay đổi nhẹ nhất trong nhóm |
| `buon` *(alias: `sad`)* | `[buồn]`, `[trầm lắng]` | **Model** | Liều 9, nghỉ `1.25×`. Nói chậm hơn khoảng 10%, bớt căng |
| `gian` *(alias: `angry`)* | `[giận]`, `[tức giận]`, `[giận dữ]` | **Model** | Liều 9, nghỉ `0.90×`. Căng và cao giọng hơn, rõ nhất trong nhóm |
| `gap_gap` *(alias: `urgent`)* | `[gấp gáp]`, `[khẩn cấp]` | **Model** | Cùng hướng với `gian` ở liều 5, nghỉ `0.75×` |
| `ke_chuyen` *(alias: `story`)* | `[kể chuyện]`, `[đọc truyện]` | Hậu kỳ | `0.960×` (`-0.71 st`), tách câu `1.28×`, `StoryWarm` ấm giọng |
| `thi_tham` *(alias: `whisper`)* | `[thì thầm]`, `[nói nhỏ]` | Hậu kỳ | `0.945×` (`-0.98 st`), nghỉ `1.30×`, `WhisperSoft` dịu nhẹ |
| **`kinh_di`** *(alias: `horror`)* | `[kinh dị]`, `[ma mị]`, `[truyện ma]` | Hậu kỳ | `0.895×` (`-1.92 st`), tự tách vế hồi hộp (`0.48s–1.50s`), `HorrorDark` trầm gần mic + vang phòng tối nhẹ `89/149 ms` |
| `trang_trong` *(alias: `serious`)* | `[trang trọng]`, `[nghiêm túc]` | Hậu kỳ | `0.985×` (`-0.26 st`), nhịp chững chạc `0.92×`, rõ chữ |

- **Model** — engine dịch `speaker_emb` của giọng theo một hướng cảm xúc (trung bình trên nhiều người nói của bộ [ViSEC](https://huggingface.co/datasets/Dennis290/ViSEC) — Thanh và cs., ICASSP 2024, CC-BY-4.0) rồi để model tự sinh ngữ điệu: không đổi tốc độ băng, không EQ, không tốn thêm thời gian render. Chỉnh mức bằng `--emotion-strength <0–2>` (mặc định `1`; `0` cho kết quả trùng từng bit với lúc không đặt cảm xúc; trên `1.5` giọng bắt đầu lệch khỏi giọng gốc). Chỉ áp dụng cho họ `v3-Turbo` (`base`, `q8`, `enhanced`); model `nano` vẫn dùng hậu kỳ như `v0.2.5` — ở đó `gian` đọc như `gap_gap`, còn `--emotion-strength` / `--emotion-ref-weight` không có tác dụng (CLI in ghi chú, HTTP trả `X-VieNeu-Warning`).
- **Hậu kỳ** — đổi tốc độ băng (kéo theo cao độ) + EQ trên âm thanh đã sinh, như `v0.2.5`.
- Số đo từng cảm xúc: [docs/emotions/README.md § 4](docs/emotions/README.md#4-số-đo-cảm-xúc-v026).

**Tiếng đệm & ngắt nghỉ nội tuyến (tự khớp whitelist — các cụm thường như `[1]`, `[TP.HCM]` vẫn đọc bình thường):**
- Tiếng đệm gốc: `[cười]`, `[thở dài]`, `[hắng giọng]`.
- Biến thể thử nghiệm: `[khúc khích]`, `[cười lạnh]`, `[cười ma mị]`, `[haizz]`, `[rùng mình]`, `[ừm]`, `[ồ]`, `[suỵt]`, `[giật mình]`, `[nức nở]`.
- Ngắt nghỉ chủ động: `[nghỉ]`, `[nghỉ 0.8s]`, `[pause:500ms]`.

**Lấy cảm xúc từ một mẫu (`--emotion-ref` / JSON `emotion_ref` · `emotionRef`):** nhận tên giọng preset, `id` giọng clone hoặc tệp `.wav`/`.json`. Engine dùng mã âm thanh của mẫu làm ngữ cảnh và trộn `speaker_emb` của mẫu vào giọng `-v`; tỷ lệ trộn tự chọn theo độ giống giữa hai giọng, hoặc đặt tay bằng `--emotion-ref-weight <0–1>`:

| Mẫu `--emotion-ref` | Tỷ lệ trộn tự động | Kết quả đo được |
| :--- | :---: | :--- |
| Bản ghi có cảm xúc của **chính người đang đọc** (ví dụ giọng clone từ clip bình thường + một clip giận của người đó) | 100% | Cảm xúc của mẫu truyền sang rõ (giận: arousal 0.61 → 0.77) |
| Giọng của **người khác** | 35% | Cách đọc đổi nhẹ, màu giọng `-v` được giữ; cảm xúc của mẫu hầu như **không** truyền sang |
| **Hai giọng preset khác tên** (`-v "Hà My" --emotion-ref "Mai Chi"`) | luôn 35% | Hai preset là hai người khác nhau dù embedding giống nhau đến đâu, nên giọng `-v` không bị thay; muốn trộn nhiều hơn thì đặt `--emotion-ref-weight` |

Trong `speaker_emb`, cảm xúc và danh tính người nói trộn lẫn nhau, nên chưa có cách lấy cảm xúc của người khác mà vẫn giữ nguyên giọng: tăng `--emotion-ref-weight` lên `0.7` thì giọng đã ngả hẳn sang người trong mẫu. Tệp `.wav` cần bộ mã hoá giọng (`./vieneu download --with-clone`); thiếu nó engine báo rõ và chỉ dùng mã âm thanh. Vì lý do bảo mật, request qua HTTP API chỉ nhận tên giọng preset / `id` giọng clone (chặn đọc tệp cục bộ; truyền `"none"` để xoá mặc định server).

```bash
# Kể chuyện kinh dị đêm khuya (giọng Hải Đăng, trộn nhẹ cách đọc của Thiền Tâm Đức):
./vieneu speak -v hai_dang --emotion-ref thien_tam_duc \
  -t "[kinh dị] Đã quá hai giờ sáng… [cười lạnh] Đừng vội mừng. [thì thầm] Có ai đó đang đứng sát sau lưng bạn đấy!" -o horror.wav

# Giận ở mức vừa phải, rồi mạnh hơn:
./vieneu speak -v hai_dang --emotion gian --emotion-strength 0.7 -t "Tôi đã nói bao nhiêu lần rồi, đừng động vào đồ của tôi." -o gian_nhe.wav
./vieneu speak -v hai_dang --emotion gian --emotion-strength 1.4 -t "Tôi đã nói bao nhiêu lần rồi, đừng động vào đồ của tôi." -o gian_manh.wav

# Lấy cảm xúc từ bản ghi của chính người đọc (giọng clone `giong_toi` + clip người đó đang giận):
./vieneu speak -v giong_toi --emotion-ref toi_dang_gian.wav -t "Chuyện này không thể chấp nhận được." -o gian_that.wav

# Chuyển nhiều sắc thái trong cùng một câu lệnh:
./vieneu speak -v truc_ly \
  -t "[vui] [khúc khích] Kế hoạch thành công rồi! [nghỉ 0.6s] [thì thầm] [suỵt] Đừng nói lớn tiếng nhé." -o multi.wav

# HTTP API (kết hợp emotion + emotion_ref):
curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"voice":"hai_dang","input":"[kinh dị] Đã quá hai giờ sáng…","emotion":"kinh_di","emotion_ref":"thien_tam_duc"}' -o horror_api.wav

# Kiểm tra kế hoạch chia đoạn ngữ cảnh & cảm xúc qua API /v1/g2p:
curl -X POST http://127.0.0.1:8080/v1/g2p -H "Content-Type: application/json" \
  -d '{"text":"[kinh dị] Đã quá hai giờ sáng…","prosody":"expressive"}'
```

---

## 7. Nhân bản giọng

Chỉ cần 3.5–5 giây ghi âm một người nói. Chương trình tự cắt lặng, tách nhạc nền, khử nhiễu (tự bỏ qua nếu làm méo giọng), rồi chọn kết quả giống giọng mẫu nhất. Cần tài nguyên thêm: `./vieneu download --with-clone`.

```bash
./vieneu clone --ref mau_4s.wav --id giong_toi --name "Giọng của tôi" -t "Thử giọng nhân bản." -o clone.wav
./vieneu speak -v giong_toi -t "Dùng lại giọng đã lưu, không cần mã hoá lại." -o out.wav
./vieneu voices --delete giong_toi
```

```bash
curl -X POST http://127.0.0.1:8080/v1/voices/clone -F "id=giong_toi" -F "name=Giọng của tôi" -F "audio=@mau_4s.wav"
```

- Điểm giống giọng **SECS**: ≥ 0.80 rất giống · 0.70–0.79 tốt · < 0.65 nên đổi đoạn mẫu sạch hơn.
- Mẫu thu sạch trong phòng kín: thử `--no-denoise`. Giọng dao động nhiều: giảm `--temp 0.65`. Cần độ trễ thấp trên CPU khi đọc bằng giọng clone đã lưu: đặt `--clone-candidates 1` (tắt rerank 4 bản). File `.mp3`/`.m4a` cần `ffmpeg`.
- Dùng trong code Rust: xem `VieNeuEngine::enroll_voice_profile` và `infer_text` trong crate [`vieneu-tts`](crates/vieneu-tts).

---

## 8. Cấu hình & tinh chỉnh

| Biến môi trường | Mặc định | Ý nghĩa |
| :--- | :---: | :--- |
| `VIENEU_DEVICE` | `cpu` | Thiết bị mặc định: `cpu` (CPU-first) · `gpu` / `cuda` / `metal` (bật GPU; Docker `:cuda12` đặt sẵn `gpu`) |
| `VIENEU_MODEL` | `base` | Model mặc định cho mọi lệnh kể cả `download` (`base`, `q8`, `nano`, `enhanced`, đường dẫn thư mục hoặc `.gguf`) |
| `VIENEU_BACKEND` | `auto` | `auto` (ưu tiên Candle; tự sang ONNX CUDA khi có `--gpu` + ORT CUDA trên bản build chưa bật Candle GPU) · `candle` · `onnx` |
| `VIENEU_HOME` | cạnh file chạy | Thư mục chứa `models/`, `voices/`, `runtime/` |
| `VIENEU_IDLE_TIMEOUT` | `20` | Giây nhàn rỗi trước khi giải phóng model (`0` = giữ luôn) |
| `VIENEU_MAX_BATCH_SIZE` | `32` (GPU) / `1` (CPU) | Kích thước static batch (`1–64`, tương đương `--max-batch-size`) cho Candle `v3-Turbo` |
| `VIENEU_MAX_STREAMS` | `16` (GPU) / `1` (CPU) | Số luồng streaming đồng thời tối đa (`1–64`, tương đương `--max-streams`) trên Candle `v3-Turbo` |
| `VIENEU_CUDA_GRAPHS` | `1` (CUDA) | `0` = tắt chụp/phát lại CUDA Graph (`--no-cuda-graphs`), tự lùi về *Device-Resident Eager* |
| `VIENEU_API_KEY` | – | Khoá `Bearer` cho HTTP API |
| `HF_TOKEN` · `HF_ENDPOINT` | – | Token HuggingFace (model gated) · mirror HuggingFace |
| `HTTPS_PROXY` · `ALL_PROXY` · `NO_PROXY` · `SSL_CERT_FILE` | – | Tải model qua proxy HTTP hoặc SOCKS5 (`socks5h://`) / chứng chỉ của proxy |
| `CANDLE_NUM_THREADS` | tự động (≤ 16) | Số luồng CPU (tương đương `--threads`; `--threads` thắng nếu đặt cả hai); mặc định theo số CPU thực được cấp (tôn trọng `taskset`, cgroup, `docker --cpus`, tự kẹp tối đa 16 luồng) |
| `VIENEU_KERNEL_THREADS` | tự động (≤ 16) | Số luồng của kernel giải mã từng token |
| `VIENEU_HOST_KERNELS` | `1` | `0` = tắt kernel CPU tối ưu, quay về đồ thị Candle gốc (để đối chiếu/gỡ lỗi) |
| `VIENEU_KERNEL_SPIN_US` | `100` | Số µs luồng kernel chờ quay trước khi ngủ |
| `VIENEU_SUPPRESS_WARNINGS` | – | `1` = tắt các dòng `[cảnh báo]` phần cứng/RAM/GPU in ra `stderr` |
| `VIENEU_PROFILE` | – | `1` = in thời gian từng giai đoạn (prefill, decode, codec…) |
| `ORT_DYLIB_PATH` · `VIENEU_FFMPEG_PATH` | tự dò | Đường dẫn thư viện ONNX Runtime / `ffmpeg` nếu đặt ở chỗ khác |
| `VIENEU_VOICES_JSON` · `VIENEU_NANO_VOICES_JSON` | tự dò | Danh mục giọng có sẵn tuỳ chỉnh |

**Mẹo cho VPS:**
- CPU có **AVX2 + FMA** nhanh hơn nhiều; VPS KVM nên chọn CPU `host-passthrough` (kiểm tra `lscpu | grep avx2`). Không có AVX2 vẫn chạy được.
- VPS bị giới hạn CPU (Docker `--cpus`, cgroup, chia sẻ lõi): chương trình tự nhận số CPU thực được cấp; nếu vẫn chậm, thử `--threads 1` hoặc `--threads 2`.
- VPS 1 GB RAM: dùng `q8` hoặc `nano`, bật thêm swap 2 GB. Khi nhàn rỗi, `serve` tự trả RAM về ~42 MB.
- MP3/Opus/FLAC và nhân bản từ `.mp3`: cài `ffmpeg` (`apt install ffmpeg`, `brew install ffmpeg`).

---

## 9. Docker

Image dựng sẵn trên GHCR (có `ffmpeg`, healthcheck): `:latest` (CPU-first, `amd64` + `arm64`) và `:cuda12` (đặt sẵn `VIENEU_DEVICE=gpu`, **Candle CUDA BF16 / GGUF Q8_0 + CUDA Graphs + Static Batching `32` + Continuous Streaming `16`** cho GPU NVIDIA Ampere trở lên — RTX 30xx/40xx/50xx/A100/L4, `sm >= 8.0`; card cũ hơn như RTX 20xx / Tesla T4 dùng `--backend onnx` hoặc tự build từ mã nguồn).

```bash
curl -fLO https://raw.githubusercontent.com/vuisme/VieNeu-TTS-Rust/main/docker-compose.yml
docker compose up -d                                 # CPU; lần đầu tự tải model `base` vào ./models
docker compose --profile gpu up -d vieneu-gpu        # GPU NVIDIA (cần nvidia-container-toolkit)
VIENEU_MODEL=q8 docker compose up -d                 # đổi model
```

```bash
# CPU (:latest):
docker run -d --name vieneu-tts -p 8080:8080 -v ./models:/app/models -v ./voices:/app/voices \
  ghcr.io/vuisme/vieneu-tts-rust:latest

# GPU NVIDIA (:cuda12 — tuỳ chọn đổi batch/stream/CUDA Graphs bằng -e VIENEU_*):
docker run -d --name vieneu-tts-gpu --gpus all -p 8080:8080 \
  -v ./models:/app/models -v ./voices:/app/voices \
  -e VIENEU_MAX_BATCH_SIZE=32 -e VIENEU_MAX_STREAMS=16 \
  ghcr.io/vuisme/vieneu-tts-rust:cuda12
```

<sub>Lưu ý: `ENTRYPOINT` của image là `vieneu` (mặc định `CMD` là `serve --auto-download --host 0.0.0.0 --port 8080`), nên khi truyền cờ CLI tuỳ chỉnh hãy bắt đầu bằng `serve ...` hoặc đặt qua biến `-e VIENEU_*`.</sub>

`./models` và `./voices` là volume bền vững: cập nhật image không phải tải lại model. Các biến ở [mục 8](#8-cấu-hình--tinh-chỉnh) đặt được trong `.env` cạnh `docker-compose.yml` (thêm `VIENEU_PORT` để đổi cổng).

---

## 10. Cập nhật & build từ mã nguồn

**Cập nhật:** thay file `vieneu`, thư mục `assets/` và `runtime/` bằng bản mới; giữ nguyên `models/` và `voices/` (không cần tải lại model). Docker: `docker compose pull && docker compose up -d`. Hướng dẫn chi tiết từng trường hợp (Docker, systemd, macOS, Windows, nâng cấp từ v0.1.x): [docs/UPGRADE.md](docs/UPGRADE.md).

**Build** (Rust 1.92+):

```bash
git clone https://github.com/vuisme/VieNeu-TTS-Rust.git && cd VieNeu-TTS-Rust
cargo build --release --bin vieneu                              # CPU (mọi nền tảng)
cargo build --release --features metal,accelerate --bin vieneu  # macOS Apple Silicon
cargo build --release --features cuda --bin vieneu              # NVIDIA CUDA
```

**Cấu trúc repo:**

```text
crates/sea-g2p/      Chuẩn hoá văn bản & G2P tiếng Việt
crates/vieneu-tts/   Thư viện suy luận (Candle / ONNX Runtime), nhân bản giọng, tải model
crates/vieneu-cli/   CLI `vieneu` + HTTP API
assets/              33 giọng dựng sẵn (voices_v3_turbo.json)
docs/                Trang GitHub Pages, số đo & audio mẫu (docs/bench), hướng dẫn nâng cấp
.github/             CI, đóng gói release, Docker, benchmark tự động
```

---

## Ghi công & giấy phép

Phát hành theo **Apache License 2.0** ([LICENSE](LICENSE)). Dựa trên:
[`pnnbao97/VieNeu-TTS`](https://github.com/pnnbao97/VieNeu-TTS) và các model [`VieNeu-TTS-v3-Turbo`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo), [`VieNeu-TTS-v3-Nano`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Nano) ·
[`blaze-voice-ai/vienue-v3-turbo-enhanced`](https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced) ·
[`pnnbao97/sea-g2p`](https://github.com/pnnbao97/sea-g2p) ·
[`OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano`](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano) ·
[`huggingface/candle`](https://github.com/huggingface/candle) · [`microsoft/onnxruntime`](https://github.com/microsoft/onnxruntime).
