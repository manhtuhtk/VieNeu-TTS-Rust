# Changelog — VieNeu-TTS-Rust

Mọi thay đổi đáng chú ý của dự án **VieNeu-TTS-Rust** đều được ghi nhận tại đây.

---

## [Unreleased]

### Thêm mới & Cải thiện (Added & Improved)
- **Mở rộng danh mục giọng `v3-Turbo` dựng sẵn từ 25 lên 33 giọng tiếng Việt (`assets/voices_v3_turbo.json`):** Dùng chung tức thì cho cả `base`, `q8` (GGUF) và `enhanced` (không cần ONNX Runtime). Bổ sung 8 giọng mới phủ 2 miền Bắc · Nam (`21 Bắc · 2 Trung · 10 Nam`, `18 Nam · 15 Nữ`) kèm bí danh gõ tắt không dấu gạch dưới:
  - **Bảo Trang** (`bao_trang`, `baotrang`) — Nữ · Bắc · Tự nhiên
  - **Gia Huy** (`gia_huy`, `giahuy`) — Nam · Nam · Kể chuyện
  - **Hà My** (`ha_my`, `hamy`) — Nữ · Bắc · Tự nhiên
  - **Hữu Đức** (`huu_duc`, `huuduc`) — Nam · Bắc · Tin tức
  - **Kim Oanh** (`kim_oanh`, `kimoanh`) — Nữ · Nam · Đọc truyện
  - **Mai Chi** (`mai_chi`, `maichi`) — Nữ · Bắc · Tự nhiên
  - **Quang Minh** (`quang_minh`, `quangminh`) — Nam · Bắc · Tin tức
  - **Tiến Đạt** (`tien_dat`, `tiendat`) — Nam · Bắc · Tự nhiên
- **Chống che khuất khi nâng cấp danh mục giọng:** Ưu tiên nạp `assets/voices_v3_turbo.json` đi kèm bản dựng mới trước `models/voices_v3_turbo.json` (đồng thời gộp giữ lại mọi giọng bổ sung riêng trong `models/voices_v3_turbo.json`), tự động cập nhật `models/voices_v3_turbo.json` khi chạy `vieneu download` và trỏ `VOICES_JSON_FALLBACK_URL` về bản 33 giọng của dự án — đảm bảo người dùng Docker Compose gắn volume `./models` cũ vẫn nhận đủ 33 giọng ngay sau khi kéo image mới.

---

## [0.2.0] - 2026-12-19

### Thêm mới (Added)
- **Backend mặc định 100% Thuần Rust (`Candle 0.11.1`) — Không cần `ONNX Runtime` cho TTS & Streaming:**
  - Bộ đọc trọng số `audiocpp` GGUF v3 (`crates/vieneu-tts/src/audiocpp_gguf.rs`) hỗ trợ `F32`/`F16`/`BF16`/`Q8_0`, trích xuất embedded tokenizer/voices và `QMatMul` căn chỉnh 8-byte.
  - Cài đặt thuần Rust toàn bộ codec **MOSS-Audio-Tokenizer-Nano 48 kHz** (`crates/vieneu-tts/src/candle_moss.rs`): `decode_full`, streaming `decode_step` với KV cache, và `encode_wav_48k`.
  - Engine thuần Rust **VieNeu-TTS-v3-Turbo** (`crates/vieneu-tts/src/candle_v3_turbo.rs`): 12L Qwen3 GQA Semantic Backbone (QK-RMSNorm + RoPE + KV cache) và Acoustic Decoder 1L/2L động, nạp trực tiếp `.safetensors` hoặc single-file `.gguf` (`--model q8`, `179 MB`), tự động dò CUDA `BF16` → fallback `FP16`.
  - Hỗ trợ Cargo GPU features: `--features cuda` (đóng gói sẵn trong Docker `:0.2.0-cuda12`), `--features metal,accelerate` (đóng gói sẵn trong `vieneu-macos-arm64.tar.gz`), `--features accelerate` (đóng gói sẵn trong `vieneu-macos-x86_64.tar.gz`).
- **Engine `VieNeu-TTS-v3-Nano` (`--model nano`, `24 kHz` siêu nhẹ cho VPS):**
  - Cài đặt `crates/vieneu-tts/src/nano_ort.rs` cho mô hình Flow-Matching Euler ODE 48M tham số (`pnnbao-ump/VieNeu-TTS-v3-Nano`), kèm danh mục 11 giọng preset (`voices_v3_nano.json`) và các cờ tinh chỉnh `--steps`, `--cfg`, `--sway`, `--speed`.
- **Quản lý đa Model & đa Custom Checkpoint (`--model`, `--checkpoint`, `--hf-repo`, `--backend`, `VIENEU_MODEL`):**
  - Mặc định `./vieneu download` tải gói `base` (`.safetensors` + MOSS 48 kHz `.safetensors` + `sea_g2p.bin` + `voices_v3_turbo.json`, ~`343 MB`, **0 tải ORT**).
  - Hỗ trợ đổi model tải qua `--model base|q8|nano|enhanced|all`, `--with-clone` (tải thêm `speaker_encoder.onnx` + `denoiser.onnx` + ORT cho `clone`), `--backend onnx`.
  - Hỗ trợ tải đồng thời nhiều model custom trên HuggingFace qua `--hf-repo <owner>/<repo>` (tự động nhận diện `.safetensors`/`gguf`/`onnx_update`/`v3-Nano` và lưu tách biệt tại `models/<owner>--<repo>/`).
  - Gọi đúng model custom khi chạy qua `--model ./models/<owner>--<repo>`, `--model ./path/to/file.gguf`, `--checkpoint <path>`, hoặc biến môi trường `VIENEU_MODEL` (cả CLI lẫn Docker Compose `VIENEU_MODEL=/app/models/<owner>--<repo>`).
- **Dynamic Sample Rate (`48 kHz` / `24 kHz`)** xuyên suốt CLI (`speak`, `stream`), `worker`, và OpenAI HTTP API Server (`serve`, `GET /health`).
- **9 mẫu giọng đối chiếu phát trực tiếp** ngay trong `README.md` (waveform player inline) và Studio A/B WAV không nén trên GitHub Pages (`https://vuisme.github.io/VieNeu-TTS-Rust/`).

### Cải thiện & Hiệu năng thực đo (`Intel Core Gen 13 + RTX 3060 12 GB`)
- **Độ khớp số học thuần Rust (`Candle`) vs `PyTorch` / `ONNX`:** MOSS `.safetensors` `r = 1.000000`, MOSS GGUF `F16` `r = 0.999999`, stream vs full `max_diff = 1.79e-6`, RVQ encode `100.00% (320/320)`, Qwen3 Backbone `cos = 1.000000`, GGUF `Q8` `cos = 0.999826`. Không còn suy hao lượng tử động `INT8` ở Acoustic Decoder như đồ thị `onnx_update/` cũ.
- **`Candle CUDA BF16` (`48 kHz`, 0 ORT):** Cold start `0.42 s` (nhanh hơn Python `17×`), Streaming `TTFA = 234 ms`, Streaming `RTF = 0.351`, Batch `RTF = 0.337`, RAM `~0.99 GB`.
- **`Candle CPU Q8_0 GGUF` (`179 MB`, `48 kHz`, 0 ORT):** Cold start `0.21 s` (nhanh hơn Python `22×`), `TTFA = 264 ms`, Streaming `RTF = 0.334`, Batch `RTF = 0.338`, Peak RAM `~625 MB`.
- **`VieNeu-TTS-v3-Nano` (`24 kHz CPU`):** Cold start `0.68 s`, Batch `RTF = 0.109` (nhanh gấp `9.2×` thời gian thực trên CPU), Peak RAM `~357 MB`.

---

## [0.1.3] - 2026-12-19

### Thêm mới & Sửa lỗi (Added & Fixed)
- **Tương thích rộng Linux / Ubuntu VPS (`GLIBC 2.27/2.28`):** Biên dịch bản phát hành Linux (`x86_64` & mới bổ sung `arm64`) qua `cargo-zigbuild` kèm kiểm định `readelf -V` trên CI, chạy thẳng trên Ubuntu 18.04–26.04, Debian 10–13, Rocky/Alma/RHEL 8–10.
- **Tự nhận diện `glibc` & CUDA trên Linux:** `vieneu download` tự chọn ONNX Runtime `v1.31.1` (`glibc >= 2.28`) hoặc hạ về `v1.19.2` (`glibc < 2.28`), `--ort cuda` tự nhận diện CUDA 12 hay CUDA 13.
- **Sửa nhận diện `/usr/bin/ffmpeg` trên Ubuntu/Debian** (bỏ giới hạn kích thước binary `> 1 MB`) và hỗ trợ dừng êm ái bằng `SIGTERM` cho `systemd` / Docker PID 1.
- **Docker Compose & Tự động phát hành Docker Image đa kiến trúc lên GHCR:** `ghcr.io/vuisme/vieneu-tts-rust:latest` (`amd64`/`arm64`) và `:cuda12` (`amd64` GPU NVIDIA).

---

## [0.1.2] - 2026-12-18

### Thêm mới & Sửa lỗi (Added & Fixed)
- **Tự động giải phóng RAM/VRAM sau 20 giây nhàn rỗi (`--idle-timeout 20`, `VIENEU_IDLE_TIMEOUT`):** Áp dụng cho cả `vieneu serve` và `vieneu worker` (đặt `0` để giữ nóng liên tục); bổ sung `POST /v1/models/unload` và đảm bảo `GET /health` / `GET /v1/voices` không đánh thức model.
- **Khắc phục lỗi dyld CoreML trên macOS `< 14.4`:** Hạ nền đóng gói ORT mặc định trên macOS xuống `v1.19.2` (`minos 11.0`) và tự động nhận diện phiên bản macOS lúc chạy `vieneu download` để nâng lên `v1.31.1` (ARM64) / `v1.23.2` (Intel) trên macOS `>= 14.4`.

---

## [0.1.1] - 2026-12-18

### Thêm mới (Added)
- Bổ sung bản dựng phát hành chính thức cho **macOS Intel (`vieneu-macos-x86_64.tar.gz`)** vào GitHub Actions CI & Release workflow.

---

## [0.1.0] - 2026-12-18

### Phát hành đầu tiên (Initial Release)
- Thư viện Rust (`vieneu-tts`), chuẩn hoá & G2P tiếng Việt thuần Rust (`sea-g2p`), CLI (`vieneu`) và HTTP API Server chuẩn OpenAI (`vieneu serve`) cho tổng hợp tiếng nói tiếng Việt 48 kHz (`VieNeu-TTS-v3-Turbo`).
- Danh mục 25 giọng tiếng Việt 3 miền Bắc · Trung · Nam, thẻ cảm xúc nội tuyến (`[cười]`, `[thở dài]`, `[hắng giọng]`), Zero-Shot Voice Cloning (`vieneu clone`) với Adaptive Denoise & tách BGM tự động.
- Phát hành binary dựng sẵn cho Windows `x86_64`, Linux `x86_64` và macOS Apple Silicon `arm64`.
