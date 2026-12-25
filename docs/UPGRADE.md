# Hướng dẫn cập nhật / nâng cấp (mọi trường hợp)

Quay lại [README](../README.md).

> [!NOTE]
> **An toàn dữ liệu tuyệt đối khi nâng cấp:** Mọi trọng số model bạn đã tải trong thư mục **`models/`** (`base`, `q8`, `nano`, `enhanced`, custom `--hf-repo`) và toàn bộ hồ sơ giọng nhân bản trong **`voices/`** đều được **giữ nguyên 100%** — khi cập nhật lên `v0.2.8`, bạn **không cần tải lại model**.
>
> **Lưu ý từ `v0.2.3` (CPU-first mặc định):** CLI `vieneu` mặc định chạy trên **CPU** ở mọi nền tảng. Gói `vieneu-macos-arm64.tar.gz` đã biên dịch sẵn `--features metal,accelerate` — thêm `--gpu` (hoặc `VIENEU_DEVICE=gpu`) để bật Apple Metal GPU. Gói nén `linux-x86_64` / `windows-x86_64` là bản CPU phổ thông; để chạy **Candle CUDA `v3-Turbo`** (batching + CUDA Graphs) hãy dùng Docker `:cuda12` (đã đặt sẵn `VIENEU_DEVICE=gpu`) hoặc tự build `--features cuda`.

## Trường hợp 1 — Đang chạy bằng Docker Compose (CPU hoặc GPU NVIDIA trên VPS / Server)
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
> *Lưu ý nếu trước đó bạn ghim cứng tag cũ (ví dụ `:0.2.0` / `:0.2.0-cuda12`) hoặc dùng tệp `docker-compose.yml` từ thời `v0.1.x`:* hãy tải lại tệp `docker-compose.yml` mới nhất (`curl -fLO https://raw.githubusercontent.com/vuisme/VieNeu-TTS-Rust/main/docker-compose.yml`) — hoặc đổi tag thành `:0.2.8` / `:0.2.8-cuda12` / `:latest` — rồi chạy lại `docker compose pull && docker compose up -d`. Toàn bộ dữ liệu gắn volume `./models` và `./voices` vẫn giữ nguyên.

## Trường hợp 2 — Đang chạy lẻ bằng `docker run` (không dùng Docker Compose)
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

## Trường hợp 3 — Linux / Ubuntu VPS dùng Binary dựng sẵn (CLI hoặc dịch vụ nền `systemd`)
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

## Trường hợp 4 — macOS (Apple Silicon M1–M4 `arm64` & Intel `x86_64` — Binary dựng sẵn)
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

## Trường hợp 5 — Windows 10 / 11 (PowerShell — Binary dựng sẵn)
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

## Trường hợp 6 — Tự biên dịch từ mã nguồn (`git clone` / Cargo)
```bash
git pull origin main
# (Hoặc khoá đúng bản phát hành ổn định: git fetch --tags && git checkout v0.2.8)

# Biên dịch lại theo nền tảng:
cargo build --release --bin vieneu                                  # CPU mặc định (Win / Linux / macOS)
# cargo build --release --features metal,accelerate --bin vieneu    # macOS Apple Silicon (Metal GPU)
# cargo build --release --features cuda --bin vieneu                # Linux / Windows NVIDIA CUDA

# Kiểm tra:
./target/release/vieneu voices
```

## Trường hợp 7 — Nâng cấp từ `v0.1.x` (ONNX cũ) sang `v0.2.x` (Pure-Rust Candle) HOẶC chỉ cập nhật nóng 33 giọng
- **7A. Đang nâng cấp từ nhánh `v0.1.x` lên `v0.2.x`:** Thư mục `models/` cũ chứa `onnx_update/` vẫn tiếp tục chạy bình thường với `--backend onnx`. Tuy nhiên, để chuyển sang động cơ **Pure-Rust `Candle`** mới (không suy hao `INT8`, hỗ trợ `BF16` CUDA / `FP16` Metal hoặc bản 1 file `GGUF Q8_0` 179 MB nhẹ RAM), sau khi cập nhật binary theo Trường hợp 1–6 ở trên, chỉ cần tải thêm trọng số Candle:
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

## Động cơ GPU thông lượng cao & tương thích ngược

Nâng cấp hoàn toàn **tương thích ngược 100%**: giữ nguyên `models/`, `voices/`, hợp đồng HTTP API, đường CPU `host_fast` (`FP32` / `Q8_0` SIMD) và toàn bộ nhánh ONNX / `v3-Nano`. Người dùng CLI/Docker không cần đổi lệnh cũ.

**Dành cho lập trình viên nhúng thư viện `vieneu-tts`:** nếu mã nguồn của bạn khởi tạo trực tiếp struct `WorkerOptions`, hãy bổ sung 3 trường mới (có thể dùng giá trị mặc định bên dưới để giữ nguyên hành vi theo backend):
- `max_batch_size: Option<usize>` — mặc định `None` (`32` trên GPU, `1` trên CPU)
- `max_streams: Option<usize>` — mặc định `None` (`16` trên GPU, `1` trên CPU)
- `use_cuda_graphs: bool` — mặc định `true` (chỉ tác động trên Candle CUDA; tự lùi về *Device-Resident Eager* nếu không hỗ trợ)

**Tuỳ chọn mới trên động cơ Pure-Rust Candle `v3-Turbo` (CUDA `BF16` / GGUF `Q8_0` & Apple Metal `F16`):**

| Cờ CLI | Biến môi trường | Mặc định | Ghi chú |
| :--- | :--- | :---: | :--- |
| `--max-batch-size <1–64>` | `VIENEU_MAX_BATCH_SIZE` | `32` (GPU) / `1` (CPU) | Static batching (left-padded prefill, codec `MOSS` cửa sổ `16` frame, DSP 48 kHz song song CPU) |
| `--max-streams <1–64>` | `VIENEU_MAX_STREAMS` | `16` (GPU) / `1` (CPU) | Continuous batching streaming qua `TurboStreamScheduler` (`leadin = 2`, `K = 4`, `MossBatchedStreamPool`) |
| `--no-cuda-graphs` | `VIENEU_CUDA_GRAPHS=0` | Bật trên CUDA | Tắt chụp/phát lại CUDA Graph theo bucket `{1, 2, 4, 8, 16, 32, 64}` |

**Kiểm tra & tự đo thông lượng trên NVIDIA GPU / Apple Metal:**

```bash
# Docker :cuda12 (Linux / WSL2 — đã đặt sẵn VIENEU_DEVICE=gpu, batch=32, streams=16, CUDA Graphs):
docker run --rm --gpus all -p 8080:8080 -v ./models:/app/models -v ./voices:/app/voices \
  ghcr.io/vuisme/vieneu-tts-rust:cuda12
# Hoặc binary CLI (gói macos-arm64 tải sẵn, hoặc Linux/Windows tự build --features cuda):
# ./vieneu serve --gpu --max-batch-size 32 --max-streams 16

python3 scripts/bench_gpu_throughput.py --url http://127.0.0.1:8080 --ccu 16
```

Xem chi tiết kiến trúc ở [README § 2](../README.md#động-cơ-gpu-thông-lượng-cao-pure-rust-candle-v3-turbo).

---
