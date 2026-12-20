# Changelog — VieNeu-TTS-Rust

Mọi thay đổi đáng chú ý của dự án **VieNeu-TTS-Rust** đều được ghi nhận tại đây.

---

## [Unreleased]

### Thêm mới (Added)
- **Điều chỉnh tốc độ đọc cho mọi model (`speed`, 0.5–2.0):**
  - **v3-Turbo / Enhanced / q8:** model tự đọc nhanh hoặc chậm hơn thay vì bị co kéo sau khi sinh. Engine dựng lại âm thanh giọng mẫu từ ref codes, co giãn bằng WSOLA, rồi dời speaker embedding theo hiệu `embed(bản co giãn) - embed(bản gốc)` (giữ âm sắc gốc) và mã hoá lại ref codes. Đo trên 4 giọng: model tự đạt khoảng 0.8–1.24×; phần vượt khoảng do WSOLA giữ cao độ đảm nhận. Mức đạt được lệch thường dưới 5%, tối đa khoảng 10% tuỳ giọng.
  - **Nano:** nhân thẳng vào bộ dự đoán độ dài sẵn có.
  - Khoảng nghỉ giữa các câu co giãn theo cùng tốc độ. Giọng đã chỉnh nhịp được cache (16 mục), chỉ tốn thêm khoảng 0.5–1.5 s ở request đầu tiên của mỗi cặp giọng–tốc độ.
- **Ép độ dài chính xác (`duration` / `--duration`):** kết quả dài đúng N giây (ví dụ khớp khung phụ đề khi lồng tiếng). Lệch dưới 8% thì chỉ co giãn bằng WSOLA; lệch nhiều hơn thì sinh lại ở tốc độ tương ứng rồi căn chính xác. Không dùng cùng chế độ stream.
- **Giao diện:**
  - CLI: `--speed` (trước đây chỉ có tác dụng với nano) và `--duration`.
  - HTTP `/v1/audio/speech`: trường `speed` theo chuẩn OpenAI (giá trị 0.25–4.0 được kẹp về 0.5–2.0) và trường mở rộng `duration`.
  - `/v1/audio/clone` (multipart và JSON): nhận `speed` và `duration`.
  - Worker JSON: tuỳ chọn `speed` và `duration`.
- Module mới `vieneu_tts::tempo`: `time_stretch` (WSOLA giữ cao độ), `fit_to_length`, `plan_speed`.

## [0.2.1] - 2026-12-19

### Thêm mới (Added)
- **Mở rộng danh mục giọng đọc tiếng Việt `v3-Turbo` dựng sẵn từ 25 lên 33 giọng (`assets/voices_v3_turbo.json`):**
  - Phủ đủ **3 miền (`21 Bắc · 2 Trung · 10 Nam`)** và **2 giới tính (`18 Nam · 15 Nữ`)**, dùng chung tức thì cho **`base`**, **`q8` (GGUF 179 MB)**, **`enhanced`** và mọi checkpoint fine-tune `v3-Turbo` trên cả **Pure-Rust `Candle`** (0 cần ORT) lẫn **`ONNX Runtime`**.
  - **Không cần tải lại trọng số model** (`.safetensors` / `.gguf` / `.onnx`) khi nâng cấp từ `v0.2.0` lên `v0.2.1`.
  - Chi tiết **8 giọng đọc mới** (hỗ trợ gọi bằng tên có dấu, slug chuẩn `-v`, hoặc bí danh gõ tắt liền không dấu gạch dưới):
    1. **Bảo Trang** (`bao_trang`, alias `baotrang`) — Nữ · Bắc · Tự nhiên (`55×16` frames)
    2. **Gia Huy** (`gia_huy`, alias `giahuy`) — Nam · Nam · Kể chuyện (`81×16` frames)
    3. **Hà My** (`ha_my`, alias `hamy`) — Nữ · Bắc · Tự nhiên (`54×16` frames)
    4. **Hữu Đức** (`huu_duc`, alias `huuduc`) — Nam · Bắc · Tin tức (`62×16` frames)
    5. **Kim Oanh** (`kim_oanh`, alias `kimoanh`) — Nữ · Nam · Đọc truyện (`93×16` frames)
    6. **Mai Chi** (`mai_chi`, alias `maichi`) — Nữ · Bắc · Tự nhiên (`80×16` frames)
    7. **Quang Minh** (`quang_minh`, alias `quangminh`) — Nam · Bắc · Tin tức (`50×16` frames)
    8. **Tiến Đạt** (`tien_dat`, alias `tiendat`) — Nam · Bắc · Tự nhiên (`61×16` frames)
- **Hướng dẫn Cập nhật / Nâng cấp cho mọi trường hợp triển khai trong `README.md`:** Bổ sung lệnh nâng cấp từng bước cho **Docker Compose (CPU & GPU)**, **`docker run`**, **Binary dựng sẵn trên Linux / Ubuntu VPS (`systemd`)**, **macOS (Apple Silicon & Intel)**, **Windows PowerShell**, **Build từ mã nguồn (`git pull`)**, **nâng cấp từ `v0.1.x` ONNX lên `v0.2.x` Pure-Rust Candle**, và **cập nhật nóng file `voices_v3_turbo.json`** (khi đang chạy `v0.2.0` và chưa muốn tải lại binary).

### Sửa lỗi & Cải thiện nâng cấp (Fixed & Improved)
- **Chống bóng đè (shadowing) danh mục giọng cũ khi nâng cấp:** Đảo thứ tự ưu tiên nạp `assets/voices_v3_turbo.json` đi kèm bản dựng mới trước `models/voices_v3_turbo.json` (sau biến môi trường `VIENEU_VOICES_JSON`), đồng thời tự động gộp giữ lại mọi giọng tùy chỉnh bổ sung mà người dùng từng thêm vào `models/voices_v3_turbo.json` hoặc thư mục checkpoint. Nhờ vậy, người dùng nâng cấp binary hoặc kéo Docker image mới trên volume `./models` cũ có ngay đủ **33 giọng** mà không cần xoá tệp `models/voices_v3_turbo.json` cũ.
- **Tự động nâng cấp `models/voices_v3_turbo.json` khi chạy `vieneu download`:** Tự động chép đè từ `assets/voices_v3_turbo.json` sang `models/voices_v3_turbo.json` khi bản đóng gói có nhiều giọng hơn tệp hiện tại.
- **Cập nhật `VOICES_JSON_FALLBACK_URL`:** Trỏ URL dự phòng (khi chạy binary đơn lẻ không kèm thư mục `assets/`) về `https://raw.githubusercontent.com/vuisme/VieNeu-TTS-Rust/main/assets/voices_v3_turbo.json` (đủ 33 giọng thay vì bản 25 giọng thượng nguồn).
- **Kiểm thử tự động trên CI:** Cập nhật `test_ci_25_preset_voices_metadata_and_unique_slugs` xác thực toàn bộ 33 giọng (slug, alias, vùng miền, giới tính, phong cách, RVQ frames) và bổ sung `test_bundled_assets_voices_not_shadowed_by_stale_models_voices`.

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
