# Benchmark thực chiến VieNeu-TTS-Rust `v0.2.2` — Văn bản ngắn & Đoạn văn dài

> **Báo cáo độc lập** đo trực tiếp bản phát hành chính thức **`v0.2.2`** (`commit 6ff3ea0`) trên máy cá nhân, đối chiếu đầy đủ **9 chế độ Rust `v0.2.2`** (GPU & CPU, Candle & ONNX, Base FP32, Q8_0 GGUF, Enhanced, v3-Nano 24 kHz) và **2 chế độ Python gốc `vieneu 3.8.3`** (PyTorch CUDA BF16 & ONNX CPU FP32) kèm **22 tệp voice mẫu `.wav` không nén** cho cả văn bản ngắn và đoạn văn dài.
>
> 🎧 **Nghe so sánh trực tiếp A/B trên trình duyệt (GitHub Pages):** [**Studio A/B v0.2.2 — Văn bản ngắn**](https://vuisme.github.io/VieNeu-TTS-Rust/#short) · [**Đoạn văn dài**](https://vuisme.github.io/VieNeu-TTS-Rust/#long) · Quay lại [README](../README.md).

> [!TIP]
> **Cập nhật từ `v0.2.8`:** Động cơ `Candle CUDA` & `Apple Metal` đã được nâng cấp với **Device-Resident Zero-Sync Decode + Static/Ring KV Cache + CUDA Graphs**, **Static Batching (`--max-batch-size 32`)** và **Continuous Batching Streaming (`--max-streams 16`)**, khắc phục nút thắt tuần tự `batch = 1` và đồng bộ CPU↔GPU của `v0.2.2` trong báo cáo lịch sử bên dưới. Xem chi tiết và công cụ tự đo `scripts/bench_gpu_throughput.py` tại [README § 2](../README.md#động-cơ-gpu-thông-lượng-cao-pure-rust-candle-v3-turbo).

---

## 1. Cấu hình máy đo & Phương pháp kiểm thử

| Thành phần | Thông số thực tế |
| :--- | :--- |
| **CPU** | `Intel(R) Core(TM) i7-14700F` (20 nhân vật lý / 28 luồng, AVX2 + FMA) |
| **RAM** | `64 GB` (`63.8 GB` khả dụng) |
| **GPU** | `NVIDIA GeForce RTX 3060 12 GB VRAM` (Driver `610.88`, CUDA active) |
| **Hệ điều hành** | `Windows 11 x64` |
| **Bản Rust đo** | **`VieNeu-TTS-Rust v0.2.2`** (`6ff3ea0`) — bản phát hành Windows chính thức `vieneu-windows-x86_64.zip` (đã xác thực `SHA256`, giữ nguyên `runtime/` ORT CUDA) + container chính thức `ghcr.io/vuisme/vieneu-tts-rust:0.2.2-cuda12` cho 2 chế độ `Candle CUDA` |
| **Bản Python đối chiếu** | `vieneu 3.8.3` + `PyTorch 2.8.0+cu128` (`Python venv` chạy độc lập trên cùng máy) |
| **Giọng & Hạt giống** | Giọng **`Hải Đăng`** (`v3-Turbo 48 kHz`) / **`Minh Quân`** (`v3-Nano 24 kHz`, `--steps 8`) · `--seed 42` |
| **Cách lấy số liệu** | Mỗi lượt là **1 tiến trình mới hoàn toàn** (đo trung thực thời gian khởi động lạnh `Cold Load`, tổng hợp `Batch`, độ trễ âm đầu `Stream TTFA`, tổng thời gian `Stream` và `Peak RAM` từ nhân hệ điều hành `PeakWorkingSetSize` / `cgroup memory.peak` + `GPU VRAM delta` qua `nvidia-smi`). Lấy **trung vị 3 lượt** cho toàn bộ chế độ Rust và **2 lượt** cho Python. |

---

## 2. Điểm nhấn nổi bật từ số đo thực tế

1. **Pure-Rust `Candle CPU Q8_0 GGUF` (`v0.2.2`) là "ngôi sao toàn diện" trên máy này:**
   - **Không cần GPU, không cần ONNX Runtime, không cần Python** (chỉ 1 binary `~15 MB` + 1 file `.gguf` `179 MB`).
   - Khởi động lạnh chỉ **`176–178 ms`** (nhanh hơn Python **`50×–182×`**), tiêu thụ chỉ **`496–511 MB` RAM**.
   - Tốc độ sinh giọng đạt **`RTF = 0.170–0.173`** (**nhanh gấp 5.8×–5.9× thời gian thực trên thuần CPU**): đọc xong câu ngắn ~5.4s chỉ trong **`0.93 s`** và đoạn văn dài **~36 giây** chỉ trong **`6.10 s`** — nhanh hơn cả `ONNX CUDA` (`12.24 s`), `Candle CUDA` trong Docker WSL2 (`12.86 s`) lẫn `Python ONNX CPU` (`13.61 s`, nhanh hơn **2.23×**)!
   - Khi chạy **Streaming**, âm thanh đầu tiên phát ra chỉ sau **`245–253 ms`** bất kể văn bản ngắn 1 câu hay đoạn dài 36 giây.
2. **Pure-Rust `Candle CPU Base FP32` (chất lượng gốc không lượng tử hoá) nhanh hơn Python ONNX CPU tới 30% và nhẹ RAM gấp 2×–3.3×:**
   - Nạp model chỉ **`236–239 ms`**, đọc đoạn văn dài 35.5s trong **`10.52 s` (`RTF = 0.291`)** với chỉ **`725 MB` RAM** (so với Python ONNX CPU `13.61 s` và `2,365 MB` RAM khi đọc đoạn dài).
3. **`VieNeu-v3-Nano` (`24 kHz`, CPU) đạt tốc độ kỷ lục `RTF = 0.054–0.056` (~18× thời gian thực):**
   - Đọc xong đoạn văn dài **39 giây** chỉ trong **`2.12 s`**, tốn vỏn vẹn **`365–390 MB` RAM** — lý tưởng cho VPS cấu hình thấp hoặc sinh audio hàng loạt không cần dải siêu cao 48 kHz.
4. **Đối chiếu với `Python PyTorch CUDA BF16` trên GPU RTX 3060:**
   - Ở chế độ **Batch** đọc đoạn văn dài nhiều câu, PyTorch CUDA tận dụng static batching song song toàn bộ chunk trên GPU nên đạt **`2.03 s` (`RTF = 0.059`)** — rất mạnh khi render hàng loạt dài trên server GPU luôn bật.
   - Tuy nhiên khi chạy **Streaming realtime**, Python PyTorch CUDA bị chậm lại còn **`15.04 s` (`RTF = 0.428`, `TTFA = 341 ms`)** — chậm hơn `Rust Candle CPU Q8_0` (`6.36 s`, **2.36× nhanh hơn**) và `Rust Candle CPU Base` (`10.65 s`), đồng thời khởi động lạnh mất **`11.6–17.4 s`** và chiếm **`~2.39 GB` RAM + `~1.54 GB` VRAM**.
5. **Bản sửa VPS giới hạn CPU trên `v0.2.2` hoạt động cực ổn định:**
   - Ngay cả khi **ghim cứng vào đúng 1 nhân CPU duy nhất** (kịch bản Issue #2), `Candle Q8_0` vẫn đạt **`1.86 s` (`RTF = 0.346`, gần 3× nhanh hơn thời gian thực)** và `Candle Base FP32` đạt **`3.11 s` (`RTF = 0.555`)** — hoàn toàn không sập hiệu năng như v0.2.1.

---

## 3. Phần 1 — Benchmark Văn bản ngắn (~5.1–5.9 giây audio)

> **Văn bản mẫu (1 câu, 23 từ, có số & dấu câu):**
> *"Hôm nay trời Hà Nội mát mẻ khoảng 22 độ, rất thích hợp để dạo phố và thưởng thức một tách cà phê sáng."*

### Bảng 1A — Các chế độ GPU (`NVIDIA GeForce RTX 3060 12 GB`, `48 kHz`)

| # | Chế độ chạy | Cold Load | Batch Synth (`RTF`) | Stream `TTFA` | Stream Total (`RTF` · chunks) | Peak RAM / VRAM | Audio | Nghe mẫu (`.wav`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **Rust `v0.2.2` · Candle CUDA BF16** (`base`)\* | `6,082 ms` | `3,258 ms` (`0.590`) | `1,620 ms` | `3,354 ms` (`0.608` · 7) | `782 MB` / `453 MB` | `5.52 s` | <audio controls preload="none" src="bench-v0.2.2/short/01_candle_cuda_base.wav"></audio> [▶ WAV](bench-v0.2.2/short/01_candle_cuda_base.wav) |
| 2 | **Rust `v0.2.2` · Candle CUDA Q8_0** (`q8`)\* | `6,083 ms` | `3,098 ms` (`0.569`) | `1,232 ms` | `3,094 ms` (`0.569` · 7) | `834 MB` / `392 MB` | `5.44 s` | <audio controls preload="none" src="bench-v0.2.2/short/02_candle_cuda_q8.wav"></audio> [▶ WAV](bench-v0.2.2/short/02_candle_cuda_q8.wav) |
| 3 | **Rust `v0.2.2` · ONNX Runtime CUDA** (`base`) | **`1,921 ms`** | `2,113 ms` (`0.394`) | `444 ms` | `2,468 ms` (`0.460` · 8) | `997 MB` / `1,462 MB` | `5.36 s` | <audio controls preload="none" src="bench-v0.2.2/short/03_onnx_cuda_base.wav"></audio> [▶ WAV](bench-v0.2.2/short/03_onnx_cuda_base.wav) |
| 4 | **Rust `v0.2.2` · ONNX Runtime CUDA** (`enhanced`) | `1,937 ms` | `2,165 ms` (`0.392`) | `438 ms` | **`2,390 ms`** (`0.433` · 7) | `996 MB` / `1,336 MB` | `5.52 s` | <audio controls preload="none" src="bench-v0.2.2/short/04_onnx_cuda_enhanced.wav"></audio> [▶ WAV](bench-v0.2.2/short/04_onnx_cuda_enhanced.wav) |
| 10 | *Python `3.8.3` · PyTorch CUDA BF16 (đối chiếu)* | `17,416 ms` | **`1,245 ms`** (`0.243`) | **`340 ms`** | `2,419 ms` (`0.472` · 17) | `2,363 MB` / `1,575 MB` | `5.12 s` | <audio controls preload="none" src="bench-v0.2.2/short/10_python_pytorch_cuda.wav"></audio> [▶ WAV](bench-v0.2.2/short/10_python_pytorch_cuda.wav) |

<sub>\*Ghi chú `Candle CUDA` trong bảng GPU: Chạy qua container chính thức `ghcr.io/vuisme/vieneu-tts-rust:0.2.2-cuda12` trên Windows Docker Desktop (WSL2). Mỗi lần `docker run` tiến trình mới tốn thêm ~5.5s khởi tạo CUDA context WSL2 + JIT `sm_80 → sm_86` (nên `Cold Load` ~6.08s và `TTFA` ~1.2–1.6s ở lượt đầu). Khi chạy dài hạn dưới dạng HTTP server (`vieneu serve`), chi phí khởi tạo này chỉ xảy ra 1 lần duy nhất lúc bật server.</sub>

### Bảng 1B — Các chế độ thuần CPU (`Intel Core i7-14700F`, `--cpu`, không dùng GPU)

| # | Chế độ chạy | Cold Load | Batch Synth (`RTF`) | Stream `TTFA` | Stream Total (`RTF` · chunks) | Peak RAM | Audio | Nghe mẫu (`.wav`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 5 | **Rust `v0.2.2` · Candle CPU Q8_0 GGUF** (`48 kHz`) | **`178 ms`** | **`926 ms`** (**`0.173`**) | `253 ms` | **`992 ms`** (**`0.185`** · 6) | `496 MB` | `5.36 s` | <audio controls preload="none" src="bench-v0.2.2/short/05_candle_cpu_q8.wav"></audio> [▶ WAV](bench-v0.2.2/short/05_candle_cpu_q8.wav) |
| 6 | **Rust `v0.2.2` · Candle CPU Base FP32** (`48 kHz`) | `236 ms` | `1,644 ms` (`0.294`) | `296 ms` | `1,672 ms` (`0.299` · 6) | `719 MB` | `5.60 s` | <audio controls preload="none" src="bench-v0.2.2/short/06_candle_cpu_base.wav"></audio> [▶ WAV](bench-v0.2.2/short/06_candle_cpu_base.wav) |
| 7 | **Rust `v0.2.2` · ONNX Runtime CPU** (`base`, `48 kHz`) | `1,725 ms` | `1,672 ms` (`0.307`) | `220 ms` | `1,760 ms` (`0.324` · 7) | `1,265 MB` | `5.44 s` | <audio controls preload="none" src="bench-v0.2.2/short/07_onnx_cpu_base.wav"></audio> [▶ WAV](bench-v0.2.2/short/07_onnx_cpu_base.wav) |
| 8 | **Rust `v0.2.2` · ONNX Runtime CPU** (`enhanced`, `48 kHz`) | `1,732 ms` | `1,698 ms` (`0.308`) | `223 ms` | `1,791 ms` (`0.324` · 7) | `1,264 MB` | `5.52 s` | <audio controls preload="none" src="bench-v0.2.2/short/08_onnx_cpu_enhanced.wav"></audio> [▶ WAV](bench-v0.2.2/short/08_onnx_cpu_enhanced.wav) |
| 9 | **Rust `v0.2.2` · v3-Nano CPU** (`24 kHz`, *Minh Quân*) | `692 ms` | **`326 ms`** (**`0.056`**) | `321 ms` | **`321 ms`** (**`0.055`** · 1) | **`365 MB`** | `5.85 s` | <audio controls preload="none" src="bench-v0.2.2/short/09_nano_cpu_24k.wav"></audio> [▶ WAV](bench-v0.2.2/short/09_nano_cpu_24k.wav) |
| 11 | *Python `3.8.3` · ONNX CPU FP32 (đối chiếu)* | `32,416 ms` | `1,693 ms` (`0.326`) | **`169 ms`** | `1,660 ms` (`0.324` · 6) | `1,403 MB` | `5.20 s` | <audio controls preload="none" src="bench-v0.2.2/short/11_python_onnx_cpu.wav"></audio> [▶ WAV](bench-v0.2.2/short/11_python_onnx_cpu.wav) |

---

## 4. Phần 2 — Benchmark Đoạn văn dài đa câu (~34.4–39.0 giây audio)

> **Đoạn văn mẫu (3 câu dài, 134 từ, pha trộn số liệu, viết tắt tiếng Anh `SIMD`, `x86`, `ARM`, `CPU`, `48 kHz`, `HTTP`, `OpenAI`):**
> *"Hệ thống tổng hợp tiếng nói VieNeu phiên bản 0.2.2 được viết hoàn toàn bằng ngôn ngữ Rust, mang lại tốc độ khởi động chỉ hơn 200 mili giây và tiết kiệm gần một nửa bộ nhớ RAM so với trước đây. Nhờ bộ nhân tính toán SIMD tối ưu sâu cho cả kiến trúc x86 và ARM, ứng dụng có thể đọc mượt mà những đoạn văn bản dài hàng trăm từ ngay trên máy chủ CPU phổ thông mà không cần card đồ họa rời. Bên cạnh chất lượng âm thanh phòng thu 48 kHz sắc nét với 33 giọng đọc ba miền Bắc, Trung, Nam, hệ thống còn tích hợp sẵn máy chủ HTTP tương thích chuẩn OpenAI và tự động giải phóng bộ nhớ sau 20 giây nhàn rỗi."*

### Bảng 2A — Các chế độ GPU (`NVIDIA GeForce RTX 3060 12 GB`, `48 kHz`)

| # | Chế độ chạy | Cold Load | Batch Synth (`RTF`) | Stream `TTFA` | Stream Total (`RTF` · chunks) | Peak RAM / VRAM | Audio | Nghe mẫu (`.wav`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **Rust `v0.2.2` · Candle CUDA BF16** (`base`)\* | `6,075 ms` | `12,859 ms` (`0.366`) | `1,637 ms` | **`12,870 ms`** (**`0.366`** · 47) | **`798 MB`** / `717 MB` | `35.14 s` | <audio controls preload="none" src="bench-v0.2.2/long/01_candle_cuda_base.wav"></audio> [▶ WAV](bench-v0.2.2/long/01_candle_cuda_base.wav) |
| 2 | **Rust `v0.2.2` · Candle CUDA Q8_0** (`q8`)\* | `5,926 ms` | `13,620 ms` (`0.386`) | `1,183 ms` | `13,767 ms` (`0.390` · 48) | `836 MB` / **`648 MB`** | `35.30 s` | <audio controls preload="none" src="bench-v0.2.2/long/02_candle_cuda_q8.wav"></audio> [▶ WAV](bench-v0.2.2/long/02_candle_cuda_q8.wav) |
| 3 | **Rust `v0.2.2` · ONNX Runtime CUDA** (`base`) | `1,996 ms` | `12,239 ms` (`0.348`) | `428 ms` | `13,705 ms` (`0.389` · 50) | `1,081 MB` / `1,473 MB` | `35.16 s` | <audio controls preload="none" src="bench-v0.2.2/long/03_onnx_cuda_base.wav"></audio> [▶ WAV](bench-v0.2.2/long/03_onnx_cuda_base.wav) |
| 4 | **Rust `v0.2.2` · ONNX Runtime CUDA** (`enhanced`) | **`1,838 ms`** | `12,238 ms` (`0.351`) | `430 ms` | `13,630 ms` (`0.391` · 48) | `1,049 MB` / `1,467 MB` | `34.86 s` | <audio controls preload="none" src="bench-v0.2.2/long/04_onnx_cuda_enhanced.wav"></audio> [▶ WAV](bench-v0.2.2/long/04_onnx_cuda_enhanced.wav) |
| 10 | *Python `3.8.3` · PyTorch CUDA BF16 (đối chiếu)* | `11,557 ms` | **`2,035 ms`** (**`0.059`**) | **`341 ms`** | `15,038 ms` (`0.428` · 116) | `2,393 MB` / `1,541 MB` | `34.41 s` | <audio controls preload="none" src="bench-v0.2.2/long/10_python_pytorch_cuda.wav"></audio> [▶ WAV](bench-v0.2.2/long/10_python_pytorch_cuda.wav) |

### Bảng 2B — Các chế độ thuần CPU (`Intel Core i7-14700F`, `--cpu`, không dùng GPU)

| # | Chế độ chạy | Cold Load | Batch Synth (`RTF`) | Stream `TTFA` | Stream Total (`RTF` · chunks) | Peak RAM | Audio | Nghe mẫu (`.wav`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 5 | **Rust `v0.2.2` · Candle CPU Q8_0 GGUF** (`48 kHz`) | **`176 ms`** | **`6,103 ms`** (**`0.170`**) | **`245 ms`** | **`6,361 ms`** (**`0.177`** · 39) | `511 MB` | `35.98 s` | <audio controls preload="none" src="bench-v0.2.2/long/05_candle_cpu_q8.wav"></audio> [▶ WAV](bench-v0.2.2/long/05_candle_cpu_q8.wav) |
| 6 | **Rust `v0.2.2` · Candle CPU Base FP32** (`48 kHz`) | `239 ms` | `10,520 ms` (`0.291`) | `310 ms` | `10,650 ms` (`0.300` · 41) | `725 MB` | `35.53 s` | <audio controls preload="none" src="bench-v0.2.2/long/06_candle_cpu_base.wav"></audio> [▶ WAV](bench-v0.2.2/long/06_candle_cpu_base.wav) |
| 7 | **Rust `v0.2.2` · ONNX Runtime CPU** (`base`, `48 kHz`) | `1,766 ms` | `12,237 ms` (`0.336`) | `248 ms` | `12,821 ms` (`0.352` · 48) | `1,299 MB` | `36.40 s` | <audio controls preload="none" src="bench-v0.2.2/long/07_onnx_cpu_base.wav"></audio> [▶ WAV](bench-v0.2.2/long/07_onnx_cpu_base.wav) |
| 8 | **Rust `v0.2.2` · ONNX Runtime CPU** (`enhanced`, `48 kHz`) | `1,766 ms` | `12,161 ms` (`0.341`) | `248 ms` | `12,706 ms` (`0.355` · 48) | `1,301 MB` | `35.66 s` | <audio controls preload="none" src="bench-v0.2.2/long/08_onnx_cpu_enhanced.wav"></audio> [▶ WAV](bench-v0.2.2/long/08_onnx_cpu_enhanced.wav) |
| 9 | **Rust `v0.2.2` · v3-Nano CPU** (`24 kHz`, *Minh Quân*) | `684 ms` | **`2,119 ms`** (**`0.054`**) | `326 ms` | **`2,117 ms`** (**`0.054`** · 11) | **`390 MB`** | `39.04 s` | <audio controls preload="none" src="bench-v0.2.2/long/09_nano_cpu_24k.wav"></audio> [▶ WAV](bench-v0.2.2/long/09_nano_cpu_24k.wav) |
| 11 | *Python `3.8.3` · ONNX CPU FP32 (đối chiếu)* | `8,862 ms` | `13,612 ms` (`0.380`) | `255 ms` | `13,143 ms` (`0.366` · 37) | `2,365 MB` | `35.83 s` | <audio controls preload="none" src="bench-v0.2.2/long/11_python_onnx_cpu.wav"></audio> [▶ WAV](bench-v0.2.2/long/11_python_onnx_cpu.wav) |

### Phân tích độ ổn định khi mở rộng từ câu ngắn (~5.4s) sang đoạn văn dài (~35.5s)
- **RTF giữ phẳng gần như tuyệt đối trên Pure-Rust Candle:**
  - `Candle CPU Q8_0`: `RTF 0.173 → 0.170` (**không giảm tốc** khi đọc đoạn dài gấp 6.7×!), RAM chỉ nhích nhẹ **`+14.7 MB`** (`496 → 511 MB`).
  - `Candle CPU Base FP32`: `RTF 0.294 → 0.291`, RAM chỉ nhích **`+6.3 MB`** (`719 → 725 MB`).
  - Trong khi đó, `Python ONNX CPU` phình RAM từ `1,403 MB → 2,365 MB` (`+962 MB`) và `RTF` chậm đi từ `0.326 → 0.380`.
- **Độ trễ phản hồi Streaming (`TTFA`) bất biến theo độ dài văn bản:** Dù đoạn văn dài gần **36 giây**, `Candle CPU Q8_0` chỉ mất **`245 ms`** và `ONNX CPU` chỉ mất **`248 ms`** để trả về đoạn âm thanh đầu tiên — tạo cảm giác phát gần như tức thì cho chatbot thoại / trợ lý AI.

---

## 5. Phần 3 — Kiểm chứng tối ưu luồng CPU / Mô phỏng VPS (`v0.2.2`)

Đo `Batch speak` trên văn bản ngắn (~5.4–5.6s audio, trung vị 3 lượt) để kiểm tra hành vi của kernel SIMD mới trên `v0.2.2` khi giới hạn số luồng (`--threads 4`) hoặc bị hệ điều hành/hypervisor **ghim cứng vào 1 nhân vật lý** (`SetProcessAffinityMask = 0x1`, kịch bản Issue #2):

| Chế độ | Cấu hình CPU | Cold Load | Batch Synth | `RTF` | Peak RAM | So với Full CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Candle CPU `Q8_0`** | Full CPU (`i7-14700F`, mặc định) | `178 ms` | **`926 ms`** | **`0.173`** | `496 MB` | `1.00×` |
| **Candle CPU `Q8_0`** | `--threads 4` *(mô phỏng VPS 4 vCPU)* | `179 ms` | **`1,004 ms`** | **`0.187`** | `485 MB` | chậm hơn chỉ `8.4%` |
| **Candle CPU `Q8_0`** | **Ghim 1 core** *(Issue #2, affinity `0x1`)* | `188 ms` | **`1,855 ms`** | **`0.346`** | `483 MB` | **vẫn nhanh gấp 2.9× realtime!** |
| **Candle CPU `Base FP32`** | Full CPU (`i7-14700F`, mặc định) | `236 ms` | **`1,644 ms`** | **`0.294`** | `719 MB` | `1.00×` |
| **Candle CPU `Base FP32`** | `--threads 4` *(mô phỏng VPS 4 vCPU)* | `245 ms` | **`1,733 ms`** | **`0.309`** | `719 MB` | chậm hơn chỉ `5.4%` |
| **Candle CPU `Base FP32`** | **Ghim 1 core** *(Issue #2, affinity `0x1`)* | `242 ms` | **`3,109 ms`** | **`0.555`** | `719 MB` | **vẫn nhanh gấp 1.8× realtime!** |

---

## 6. Phần 4 — Đối chiếu toàn bộ 22 Voice Mẫu & Khuyến nghị chọn chế độ

> 🎧 Mở trang nghe đối chiếu trực tiếp (tự ngắt bài cũ khi chuyển mẫu): **[Studio A/B Trực Tuyến (`vuisme.github.io/VieNeu-TTS-Rust/`)](https://vuisme.github.io/VieNeu-TTS-Rust/)** ([Văn bản ngắn](https://vuisme.github.io/VieNeu-TTS-Rust/#short) · [Đoạn văn dài](https://vuisme.github.io/VieNeu-TTS-Rust/#long))

| Chế độ | Tần số | Độ chính xác | Mẫu Văn bản ngắn (`.wav`) | Mẫu Đoạn văn dài (`.wav`) |
| :--- | :---: | :--- | :--- | :--- |
| `01` Rust `v0.2.2` · Candle CUDA BF16 (`base`) | `48 kHz` | BF16 gốc (0 ORT) | [01_candle_cuda_base.wav](bench-v0.2.2/short/01_candle_cuda_base.wav) (`5.52 s`) | [01_candle_cuda_base.wav](bench-v0.2.2/long/01_candle_cuda_base.wav) (`35.14 s`) |
| `02` Rust `v0.2.2` · Candle CUDA Q8_0 (`q8`) | `48 kHz` | Q8_0 GGUF (0 ORT) | [02_candle_cuda_q8.wav](bench-v0.2.2/short/02_candle_cuda_q8.wav) (`5.44 s`) | [02_candle_cuda_q8.wav](bench-v0.2.2/long/02_candle_cuda_q8.wav) (`35.30 s`) |
| `03` Rust `v0.2.2` · ONNX CUDA (`base`) | `48 kHz` | FP32 + Acoustic INT8 | [03_onnx_cuda_base.wav](bench-v0.2.2/short/03_onnx_cuda_base.wav) (`5.36 s`) | [03_onnx_cuda_base.wav](bench-v0.2.2/long/03_onnx_cuda_base.wav) (`35.16 s`) |
| `04` Rust `v0.2.2` · ONNX CUDA (`enhanced`) | `48 kHz` | Fine-tune Enhanced | [04_onnx_cuda_enhanced.wav](bench-v0.2.2/short/04_onnx_cuda_enhanced.wav) (`5.52 s`) | [04_onnx_cuda_enhanced.wav](bench-v0.2.2/long/04_onnx_cuda_enhanced.wav) (`34.86 s`) |
| `05` **Rust `v0.2.2` · Candle CPU Q8_0 (`q8`)** | `48 kHz` | **Q8_0 GGUF 179 MB** | [05_candle_cpu_q8.wav](bench-v0.2.2/short/05_candle_cpu_q8.wav) (`5.36 s`) | [05_candle_cpu_q8.wav](bench-v0.2.2/long/05_candle_cpu_q8.wav) (`35.98 s`) |
| `06` **Rust `v0.2.2` · Candle CPU Base (`base`)** | `48 kHz` | **FP32 nguyên bản** | [06_candle_cpu_base.wav](bench-v0.2.2/short/06_candle_cpu_base.wav) (`5.60 s`) | [06_candle_cpu_base.wav](bench-v0.2.2/long/06_candle_cpu_base.wav) (`35.53 s`) |
| `07` Rust `v0.2.2` · ONNX CPU (`base`) | `48 kHz` | FP32 + Acoustic INT8 | [07_onnx_cpu_base.wav](bench-v0.2.2/short/07_onnx_cpu_base.wav) (`5.44 s`) | [07_onnx_cpu_base.wav](bench-v0.2.2/long/07_onnx_cpu_base.wav) (`36.40 s`) |
| `08` Rust `v0.2.2` · ONNX CPU (`enhanced`) | `48 kHz` | Fine-tune Enhanced | [08_onnx_cpu_enhanced.wav](bench-v0.2.2/short/08_onnx_cpu_enhanced.wav) (`5.52 s`) | [08_onnx_cpu_enhanced.wav](bench-v0.2.2/long/08_onnx_cpu_enhanced.wav) (`35.66 s`) |
| `09` **Rust `v0.2.2` · v3-Nano CPU (`nano`)** | `24 kHz` | Flow-Matching 48M | [09_nano_cpu_24k.wav](bench-v0.2.2/short/09_nano_cpu_24k.wav) (`5.85 s`) | [09_nano_cpu_24k.wav](bench-v0.2.2/long/09_nano_cpu_24k.wav) (`39.04 s`) |
| `10` Python `3.8.3` · PyTorch CUDA BF16 | `48 kHz` | BF16 PyTorch | [10_python_pytorch_cuda.wav](bench-v0.2.2/short/10_python_pytorch_cuda.wav) (`5.12 s`) | [10_python_pytorch_cuda.wav](bench-v0.2.2/long/10_python_pytorch_cuda.wav) (`34.41 s`) |
| `11` Python `3.8.3` · ONNX CPU FP32 | `48 kHz` | FP32 + Acoustic INT8 | [11_python_onnx_cpu.wav](bench-v0.2.2/short/11_python_onnx_cpu.wav) (`5.20 s`) | [11_python_onnx_cpu.wav](bench-v0.2.2/long/11_python_onnx_cpu.wav) (`35.83 s`) |

### Khuyến nghị chọn chế độ thực tế trên `v0.2.2`

| Nhu cầu triển khai | Chế độ khuyên dùng | Lý do từ số đo thực tế |
| :--- | :--- | :--- |
| **Đa dụng tốt nhất (Desktop / Server CPU / Chatbot Streaming)** | **`vieneu --model q8`** *(Candle CPU Q8_0)* | Nạp `0.18 s`, `RTF 0.17` (~5.9× realtime), `TTFA 245 ms`, chỉ `~500 MB` RAM, 1 file `179 MB`, 0 phụ thuộc ORT/GPU. |
| **Chất lượng 48 kHz nguyên bản tối đa (không lượng tử hoá)** | **`vieneu --model base`** *(Candle CPU FP32)* | Giữ nguyên 100% trọng số FP32 chuẩn PyTorch, nạp `0.24 s`, `RTF 0.29`, chỉ `~725 MB` RAM. |
| **Muốn ngữ điệu tinh chỉnh `enhanced` (repo gated)** | **`vieneu --model enhanced --backend onnx`** | Chạy tốt cả CPU (`1.70 s` / `12.16 s`) lẫn GPU CUDA (`2.17 s` / `12.24 s`). |
| **VPS giá rẻ `1–2 vCPU / 1 GB RAM` hoặc xuất audio hàng loạt cực nhanh** | **`vieneu --model nano`** *(v3-Nano 24 kHz)* | `RTF 0.054` (~18× realtime), chỉ `~380 MB` RAM, đọc 39s audio trong `2.1 s`. |
| **Server Linux có NVIDIA GPU chạy 24/7 (0 suy hao INT8)** | **`ghcr.io/vuisme/vieneu-tts-rust:0.2.2-cuda12`** | Chạy `Candle CUDA BF16` thuần Rust dạng daemon (`vieneu serve`), dùng ít VRAM (`~650–720 MB`) và tự giải phóng sau 20s nhàn rỗi. |

---

## 7. Phần 5 — Máy thứ hai: laptop AMD Ryzen 7 7445HS (chỉ CPU)

Đo ngày 2026-12-20 theo cùng cách với các phần trên: cùng hai văn bản, `--seed 42`, `nano --steps 8`, bản phát hành Windows `v0.2.2` (đã đối chiếu SHA256), mỗi lượt một tiến trình mới, lấy trung vị 3 lượt. Nghe trực tiếp: [Laptop · Văn bản ngắn](https://vuisme.github.io/VieNeu-TTS-Rust/#laptop-short) · [Laptop · Đoạn văn dài](https://vuisme.github.io/VieNeu-TTS-Rust/#laptop-long).

| Thành phần | Thông số |
| :--- | :--- |
| **CPU** | `AMD Ryzen 7 7445HS` (6 nhân / 12 luồng) |
| **RAM** | `16 GB` (`15.3 GB` khả dụng) |
| **Hệ điều hành** | `Windows 11 Pro 10.0.26200`, chế độ nguồn Balanced, cắm sạc |
| **GPU** | Chưa đo. Zip Windows không kèm Candle CUDA; bộ chạy container trên máy này (Kiri `0.3.3`) chưa hỗ trợ GPU. |

Mẫu `12` (Candle CPU với model `enhanced`) là chế độ bảng i7-14700F chưa có.

### Bảng 5A — Văn bản ngắn

| # | Chế độ chạy | Cold Load | Batch Synth (`RTF`) | Stream `TTFA` | Stream Total (`RTF` · chunks) | Peak RAM | Audio | Nghe mẫu (`.wav`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 05 | **Candle CPU Q8_0 GGUF** (`48 kHz`) | `178 ms` | `1,159 ms` (`0.213`) | `335 ms` | `1,283 ms` (`0.236` · 6) | `488 MB` | `5.44 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/short/05_candle_cpu_q8.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/short/05_candle_cpu_q8.wav) |
| 06 | **Candle CPU Base FP32** (`48 kHz`) | `204 ms` | `2,075 ms` (`0.371`) | `422 ms` | `2,092 ms` (`0.374` · 7) | `719 MB` | `5.60 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/short/06_candle_cpu_base.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/short/06_candle_cpu_base.wav) |
| 12 | **Candle CPU Enhanced FP32** (`48 kHz`) | `283 ms` | `2,127 ms` (`0.391`) | `433 ms` | `2,158 ms` (`0.397` · 7) | `955 MB` | `5.44 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/short/12_candle_cpu_enhanced.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/short/12_candle_cpu_enhanced.wav) |
| 09 | **v3-Nano CPU** (`24 kHz`, *Minh Quân*) | `969 ms` | `723 ms` (`0.124`) | `666 ms` | `667 ms` (`0.114` · 1) | `363 MB` | `5.85 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/short/09_nano_cpu_24k.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/short/09_nano_cpu_24k.wav) |
| 07 | **ONNX Runtime CPU** (`base`, `48 kHz`) | `2,279 ms` | `2,098 ms` (`0.386`) | `310 ms` | `2,137 ms` (`0.393` · 7) | `1,264 MB` | `5.44 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/short/07_onnx_cpu_base.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/short/07_onnx_cpu_base.wav) |
| 08 | **ONNX Runtime CPU** (`enhanced`, `48 kHz`) | `2,472 ms` | `2,088 ms` (`0.378`) | `342 ms` | `2,134 ms` (`0.387` · 7) | `1,264 MB` | `5.52 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/short/08_onnx_cpu_enhanced.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/short/08_onnx_cpu_enhanced.wav) |

### Bảng 5B — Đoạn văn dài

| # | Chế độ chạy | Cold Load | Batch Synth (`RTF`) | Stream `TTFA` | Stream Total (`RTF` · chunks) | Peak RAM | Audio | Nghe mẫu (`.wav`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 05 | **Candle CPU Q8_0 GGUF** (`48 kHz`) | `177 ms` | `6,065 ms` (`0.175`) | `317 ms` | `6,364 ms` (`0.183` · 38) | `500 MB` | `34.74 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/long/05_candle_cpu_q8.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/long/05_candle_cpu_q8.wav) |
| 06 | **Candle CPU Base FP32** (`48 kHz`) | `200 ms` | `11,659 ms` (`0.321`) | `377 ms` | `12,232 ms` (`0.337` · 43) | `719 MB` | `36.28 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/long/06_candle_cpu_base.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/long/06_candle_cpu_base.wav) |
| 12 | **Candle CPU Enhanced FP32** (`48 kHz`) | `270 ms` | `12,881 ms` (`0.362`) | `400 ms` | `13,740 ms` (`0.386` · 44) | `955 MB` | `35.60 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/long/12_candle_cpu_enhanced.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/long/12_candle_cpu_enhanced.wav) |
| 09 | **v3-Nano CPU** (`24 kHz`, *Minh Quân*) | `777 ms` | `3,753 ms` (`0.096`) | `581 ms` | `3,751 ms` (`0.096` · 11) | `388 MB` | `39.04 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/long/09_nano_cpu_24k.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/long/09_nano_cpu_24k.wav) |
| 07 | **ONNX Runtime CPU** (`base`, `48 kHz`) | `2,163 ms` | `13,051 ms` (`0.358`) | `292 ms` | `13,142 ms` (`0.360` · 46) | `1,298 MB` | `36.50 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/long/07_onnx_cpu_base.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/long/07_onnx_cpu_base.wav) |
| 08 | **ONNX Runtime CPU** (`enhanced`, `48 kHz`) | `2,293 ms` | `15,493 ms` (`0.434`) | `363 ms` | `16,898 ms` (`0.473` · 51) | `1,300 MB` | `35.70 s` | <audio controls preload="none" src="bench-v0.2.2-laptop/long/08_onnx_cpu_enhanced.wav"></audio> [▶ WAV](bench-v0.2.2-laptop/long/08_onnx_cpu_enhanced.wav) |

### Bảng 5C — Giới hạn luồng CPU (văn bản ngắn, `speak`)

| Chế độ | Cấu hình CPU | Cold Load | Batch Synth | `RTF` | Peak RAM | So với Full CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Candle CPU `Q8_0`** | Full CPU (mặc định) | `178 ms` | `1,159 ms` | `0.213` | `488 MB` | `1.00×` thời gian |
| **Candle CPU `Q8_0`** | `--threads 4` | `178 ms` | `1,131 ms` | `0.208` | `484 MB` | `0.98×` thời gian |
| **Candle CPU `Q8_0`** | Ghim 1 core (affinity `0x1`) | `181 ms` | `1,844 ms` | `0.339` | `484 MB` | `1.59×` thời gian |
| **Candle CPU `Base FP32`** | Full CPU (mặc định) | `204 ms` | `2,075 ms` | `0.371` | `719 MB` | `1.00×` thời gian |
| **Candle CPU `Base FP32`** | `--threads 4` | `203 ms` | `1,913 ms` | `0.342` | `719 MB` | `0.92×` thời gian |
| **Candle CPU `Base FP32`** | Ghim 1 core (affinity `0x1`) | `212 ms` | `2,750 ms` | `0.491` | `719 MB` | `1.33×` thời gian |

### So với i7-14700F (RTF đoạn dài, thấp hơn là tốt hơn)

| Chế độ | i7-14700F (20 nhân / 28 luồng) | Ryzen 7 7445HS (6 nhân / 12 luồng) |
| :--- | :---: | :---: |
| Candle CPU Q8_0 | `0.170` | `0.175` |
| Candle CPU Base FP32 | `0.291` | `0.321` |
| Candle CPU Enhanced FP32 | – | `0.362` |
| ONNX CPU base | `0.336` | `0.358` |
| ONNX CPU enhanced | `0.341` | `0.434` |
| v3-Nano 24 kHz | `0.054` | `0.096` |

- `q8` trên laptop 6 nhân gần bằng i7 20 nhân khi đọc đoạn dài; `nano` thì chậm hơn khoảng 1.8×.
- Với `enhanced`, Candle FP32 nạp nhanh hơn ONNX khoảng 8× (`0.27 s` so với `2.3 s`) và dùng ít RAM hơn (`955 MB` so với `1,300 MB`); tốc độ sinh câu ngắn tương đương.
- `enhanced` được đo ngay sau bốn chế độ kia chứ không chạy xen kẽ. Đoạn dài dao động nhiều giữa các lượt: ONNX `14.2–17.0 s`, Candle `12.4–14.2 s`.
- Laptop dùng hằng ngày nên có ứng dụng khác chạy nền.

Số liệu từng lượt: [raw.csv](bench-v0.2.2-laptop/raw.csv) · Script: [bench-studio.ps1](bench-local/bench-studio.ps1) · So `v0.2.1` với `v0.2.2` trên cùng laptop: [bench-local](bench-local/README.md).
