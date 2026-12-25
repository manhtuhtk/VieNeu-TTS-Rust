# Changelog — VieNeu-TTS-Rust

Mọi thay đổi đáng chú ý của dự án **VieNeu-TTS-Rust** đều được ghi nhận tại đây.

---

## [0.2.8] - 2026-12-25

### Động cơ GPU thông lượng cao (Pure-Rust Candle `v3-Turbo` — NVIDIA CUDA & Apple Metal)
- **Device-Resident Zero-Sync Decode & Static/Ring KV Cache (`batched_turbo.rs`, `candle_v3_turbo.rs`):** Giữ toàn bộ bảng embedding, tied LM heads, `GpuRepHistory` (`ch = 0`, `F32` counts), lấy mẫu RVQ phân tầng 3 mức và kiểm tra dừng (`slot0 @ text_head_t == eos_speech`, giữ nguyên frame EOS) ngay trên GPU, kết hợp GQA query-folding (5D prefill / 4D decode) và `scatter_set` / `slice_set` in-place thay cho 17 lần đồng bộ CPU↔GPU và 27 lần `Tensor::cat` mỗi frame. Hỗ trợ cả `--model base` (`.safetensors` BF16/F16) lẫn `--model q8` (`.gguf` Q8_0, bỏ cast `F32` thừa trên CUDA).
- **CUDA Graph Capture (`cuda_graph_runner.rs`):** Tự động capture trọn 1 frame decode theo bucket `{1, 2, 4, 8, 16, 32, 64}` trên NVIDIA CUDA (`Device::new_cuda_with_stream` + `disable_event_tracking()` + `enable_cuda_graph_htod_cache()` + pre-warm scratch workspace `fast_mmvq`/`fast_mmq` cho GGUF `Q8_0`), tự fallback an toàn về Device-Resident Batched Eager nếu driver không hỗ trợ hoặc khi đặt `--no-cuda-graphs` / `VIENEU_CUDA_GRAPHS=0`.
- **Static Batching (`--max-batch-size <1–64>`, `VIENEU_MAX_BATCH_SIZE`, mặc định `32` trên GPU / `1` trên CPU):** Left-padded batched prefill + cắt cửa sổ MOSS 48 kHz (`MOSS_BATCH_CHUNK_FRAMES = 16`, stage-shared on-GPU RoPE `rope_i` & mask trượt, stereo→mono trên GPU) + 4× prefill deduplication cho Voice Clone Best-of-N + selective babble retry + hậu kỳ DSP 48 kHz song song qua `std::thread::scope`. Tăng tốc đồng loạt `speak` văn bản dài, `clone`, `worker` đa `scenes[]` và HTTP batch coalescing.
- **Continuous Batching Streaming (`--max-streams <1–64>`, `VIENEU_MAX_STREAMS`, mặc định `16` trên GPU / `1` trên CPU):** `TurboStreamScheduler` + `MossBatchedStreamPool` căn phải (partial-cache-commit cho các luồng lệch pha `leadin = 2` vs `K = 4`, zero idle-slot codec tax), kênh `try_send` non-blocking (`4 MiB / 2 MiB` HWM/LWM, hard-cap `16 MiB`, stall `60 s`), thu hồi khe ngắt kết nối tức thì, quantum interleaving với batch request, và bảo toàn `--idle-timeout` / `POST /v1/models/unload`. `GET /health` trả thêm `max_batch_size`, `max_streams`, `cuda_graphs`.
- **Tái lập `--seed` & tương thích ngược:** `rand_ring [B, 64, 16]` nạp từ `StdRng` riêng theo từng hàng giữ output bất biến theo kích thước batch và số luồng. Đường CPU `host_fast` (FP32 / Q8_0 SIMD) và ONNX / `v3-Nano` giữ nguyên 100%.
- **Script benchmark GPU (`scripts/bench_gpu_throughput.py`):** Thuần Python 3 stdlib, đo `short`, `long35`, `long180`, `clone` Best-of-4 và streaming đồng thời `--ccu 16` (`TTFA` P50/P95 & aggregate `×RT`).
- **Tài liệu & cấu hình Docker:** Cập nhật `README.md`, `docs/UPGRADE.md`, `docs/BENCHMARK-v0.2.2.md` và `docker-compose.yml` (chuyển tiếp `VIENEU_MAX_BATCH_SIZE`, `VIENEU_MAX_STREAMS`, `VIENEU_CUDA_GRAPHS`); làm rõ gói nén CLI `linux-x86_64` / `windows-x86_64` là bản CPU phổ thông, `macos-arm64` đã tích hợp sẵn Metal (`--features metal,accelerate`), còn Docker `:cuda12` tích hợp sẵn Candle CUDA `v3-Turbo`; `vieneu info` hiển thị `CUDA Graphs=n/a` trên bản build không có `cuda`.

## [0.2.7] - 2026-12-24

### Sửa lỗi & Tuỳ chọn rerank SECS cho giọng nhân bản (`#5`)
- **Bỏ hẳn bước sinh thừa Best-of-4 khi thiếu `speaker_encoder.onnx` / ONNX Runtime:** trước đây khi đọc giọng clone đã lưu (`voices/<id>.json` hoặc `--voice-file`) trên máy không cài `--with-clone`, engine vẫn sinh và giải mã đủ 4 phương án rồi bỏ 3 (chậm ~3,5–4× mà output WAV giống từng byte). Nay chỉ chạy rerank khi nạp được `speaker_encoder.onnx` và chấm được bản đầu; thiếu encoder thì tốc độ khớp 1:1 với giọng preset (`~1,0×`).
- **Chấm điểm SECS đúng theo từng giọng đang đọc (khắc phục lỗi nhiễm chéo giữa các giọng):** `VoiceProfile` lưu thêm trường tuỳ chọn `raw_ref_emb` (tương thích ngược 100% với tệp `voices/*.json` cũ — tự dùng `speaker_emb` của chính giọng đó) và truyền tường minh theo từng yêu cầu tổng hợp (`VieNeuEngine::infer_text_with_voice_and_ref`) thay vì đọc trạng thái dùng chung `last_raw_ref_emb` của engine. Đăng ký giọng mới qua `POST /v1/voices/clone`, `POST /v1/audio/clone` hay `worker` `referenceAudio` không còn làm đổi kết quả hay tụt SECS của các giọng đã lưu khác.
- **Thêm tuỳ chọn `--clone-candidates <1–4>`** (`clone_candidates` trên HTTP API JSON/multipart, `cloneCandidates` trên `worker`; mặc định `4`): cho phép người dùng hạ xuống `1` (tắt rerank, nhanh hơn ~6× trên CPU khi có `speaker_encoder.onnx`) hoặc `2–3` để cân bằng độ trễ và độ ổn định âm sắc. Trên model `nano`, HTTP API trả header `X-VieNeu-Warning`.
- **Đồng nhất kiểm tra chạm trần frame khi dịch cảm xúc:** các ứng viên phụ trong vòng rerank dùng chung bộ đánh giá `assess` (chặn ứng viên chạm trần `cap - 1` khi `moved_emb` bật), và dọn sạch `rerank_target` sau mỗi chunk streaming.

## [0.2.6] - 2026-12-22

### Cảm xúc do model tự sinh (🧪 thử nghiệm, họ `v3-Turbo`)
- **`vui` / `buon` / `gap_gap` không còn là đổi tốc độ băng + EQ.** Engine dịch `speaker_emb` của giọng theo hướng cảm xúc (trung bình trên nhiều người nói của bộ ViSEC — Thanh và cs., ICASSP 2024, CC-BY-4.0; `crates/vieneu-tts/src/emotion_steer.rs`) và để model tự đổi ngữ điệu. Đo trên 3 giọng × 2 seed, cùng một câu trung tính: arousal `0.60` (không cảm xúc) → `0.77` (`gian`), `0.69` (`gap_gap`), `0.65` (`vui`), `0.48` (`buon`); bản hậu kỳ của `v0.2.5` không làm đổi arousal. WER giữ ở 0, độ giống giọng giảm 0.03–0.06 điểm cosine, tốc độ render không đổi.
- **Cảm xúc mới `gian`** (`--emotion gian`, tag `[giận]` / `[tức giận]` / `[giận dữ]`, alias `angry`). `gap_gap` dùng cùng hướng ở liều nhẹ hơn.
- **`--emotion-strength <0–2>`** (`emotion_strength` / `emotionStrength` trên HTTP API và `worker`): mức cảm xúc, mặc định `1`; `0` cho kết quả trùng từng bit với lúc không đặt cảm xúc, kể cả ở `--prosody auto` / `expressive` và với tag `[vui]`… trong văn bản.
- `ke_chuyen`, `thi_tham`, `kinh_di`, `trang_trong` và toàn bộ cảm xúc trên model `nano` giữ cách hậu kỳ của `v0.2.5` (trên `nano`, `gian` đọc như `gap_gap`; gửi `emotion_strength` / `emotion_ref_weight` cho `nano` thì CLI in ghi chú và HTTP trả `X-VieNeu-Warning`).
- Đoạn đọc bằng embedding đã dịch được kiểm thêm hai điều: không tự kết thúc (chạy hết trần frame) thì thử lại, và khoảng lặng đầu đoạn dài quá 0,3 giây thì cắt còn 0,1 giây (giọng Xuân Vĩnh với `buon`), ở cả `speak` lẫn `stream`.

### `--emotion-ref`
- **Trộn cả `speaker_emb` của mẫu**, không chỉ ghép mã âm thanh (ở `v0.2.5` mẫu gần như không tác động đến cảm xúc). Mẫu là bản ghi có cảm xúc của chính người đang đọc: trộn 100%, cảm xúc truyền sang rõ. Mẫu của người khác: trộn 35%, giữ màu giọng `-v` nhưng cảm xúc hầu như không truyền sang.
- **`--emotion-ref-weight <0–1|auto>`** (`emotion_ref_weight` / `emotionRefWeight`) để đặt tay tỷ lệ trộn; `auto` ghi rõ trong JSON / `worker` sẽ bỏ mức đặt ở lớp ngoài (mặc định server, `options` của request). Tệp `.wav` làm mẫu cần `download --with-clone`; thiếu thì engine cảnh báo và chỉ dùng mã âm thanh.
- **Hai giọng preset khác tên luôn trộn ở mức 35%** khi để `auto` (trước đó cặp có embedding gần nhau như Hà My / Mai Chi bị trộn 100%, tức thay hẳn giọng `-v`).

### Sửa lỗi nhận diện ngữ cảnh (`--prosody auto`)
- **Từ khoá khớp theo từ nguyên vẹn:** `của` không còn bị tính là thán từ `ủa` (trên 11.660 câu VIVOS, 1.545 câu bị gắn nhầm ngữ cảnh lời thoại vì lỗi này).
- **Tông kinh dị không tự bật ở `auto`:** các cụm như `sau gáy`, `bóng đen`, `máu chảy` chỉ làm tối giọng khi dùng `--prosody expressive`, `--emotion kinh_di`, hoặc khi văn bản đã có tag `[kinh dị]` phía trước (kể cả tag đứng riêng một dòng); `[/emotion]` / `[bình thường]` kết thúc đoạn kinh dị.
- **Lời thoại nhận theo cấu trúc câu:** cụm ngắn trong ngoặc kép giữa câu (`thị trường "đóng băng"`), chữ `này,` giữa câu và các cụm `quay lại`, `đừng đi` không còn bị tính là lời thoại; câu nói kéo dài nhiều câu trong một cặp `“…”` giữ nhãn lời thoại đến khi đóng ngoặc. Trên 2,9 triệu ký tự kiểm thử, phần văn bản bị gắn nhãn lời thoại giảm từ 18–21% xuống 6–8% với tin tức và từ 39% xuống 28% với truyện.
- **Dấu lửng cuối câu dài (trên 12 từ) là liệt kê**, không còn bị đọc chậm kiểu trầm tư; `bỗng nhiên` và `kể từ đó` không còn là từ khoá trầm tư.
- **`\[...]` đọc nguyên văn** một cụm trong ngoặc vuông trùng tên tag (`\[tin tức]`), thay vì bị nuốt thành tag.

### Khác
- `vieneu g2p` in thêm `steer=<liều>` cho từng đoạn; `POST /v1/g2p` trả thêm `steer_dose`.
- Studio cảm xúc: dựng lại 14 mẫu và thêm 4 mẫu `gian` (tổng 36 mẫu), kèm bảng số đo ở `docs/emotions/README.md`.

## [0.2.5] - 2026-12-21

### Cải thiện chất lượng âm thanh (Clean-Voice 48 kHz)
- **Lấy mẫu RVQ phân cấp & ổn định phát âm `v3-Turbo`:** giữ nhiệt độ biểu cảm ở tầng `semantic` nhưng siết ổn định ở các tầng `acoustic` kết hợp nền `<|style_0|>`, giúp giọng đọc tròn vành rõ chữ và sạch nhiễu hạt.
- **Chống nuốt chữ đầu câu:** kiểm tra số frame tối thiểu kỳ vọng theo âm tiết + phát hiện đứt phụ âm đầu câu (`onset_clipped`) để tự thử lại, kết hợp `micro_fade_in` `4 ms` và trần biên độ `-1.0 dBFS` (`0.891`).
- **Khử chói âm học pha an toàn (`AcousticShaper`):** tự động làm dịu dải gắt `2.5–5.5 kHz` và de-esser nhẹ dải `5.5–10 kHz` ở cả `speak` lẫn `stream`.
- **Giữ nguyên ngữ điệu câu hỏi & cảm thán ngắn (`sea-g2p`):** `apply_punc_norm` giữ lại dấu `?` và `!` cho câu ngắn (≤ 5 từ) thay vì ép về dấu chấm `.`.
- **Cắt điểm rơi khoảng lặng thông minh (`180 ms` silence-valley trimmer)** cho mẫu tham chiếu dài, tránh tràn ngữ cảnh và tránh mất âm đầu câu.

### Ngữ cảnh → Ngữ điệu tự động (Chính thức · Mặc định bật `auto`)
- **Điều phối ngữ điệu theo ngữ cảnh (`--prosody <auto|expressive|off>`, `--style <auto|tu_nhien|tin_tuc|doc_truyen>`, `crates/vieneu-tts/src/prosody.rs`):** mặc định bật **`auto`** trên toàn bộ CLI (`speak`, `stream`, `clone`, `g2p`), HTTP API (`/v1/audio/speech`, `/v1/audio/clone`, `/v1/g2p`) và `vieneu worker`. Tự nhận diện lời thoại (`— …`), câu hỏi (`?`), cảm thán (`!`), dấu lửng (`…`), dẫn truyện và câu tin tức/số liệu để phân bổ nhịp nghỉ đa tầng; chế độ `expressive` đẩy mạnh tương phản văn xuôi không tag, còn `--prosody off` tắt về đọc phẳng truyền thống.
- **Nâng cấp `vieneu g2p` và `POST /v1/g2p`:** hỗ trợ đọc tệp `-f/--file` trên CLI, nhận đầy đủ `prosody`/`style`/`emotion` trên cả CLI lẫn HTTP API và trả về kế hoạch chia đoạn kèm `context`, `emotion`, `varispeed`, `acoustic`, `gap_secs`. `vieneu worker` hỗ trợ ghi đè `prosody`/`style`/`emotion`/`emotionRef` theo từng cảnh trong `scenes[]`.

### Tính năng thử nghiệm (Experimental) — Cảm xúc mở rộng & Mượn nhịp `--emotion-ref`
> *Lưu ý: Riêng nhóm cảm xúc mở rộng (`--emotion`, tag cảm xúc mở rộng & `--emotion-ref`) hiện ở trạng thái **thử nghiệm (experimental)** và đang tiếp tục được tinh chỉnh.*
- **Mở rộng sắc thái cảm xúc & chế độ kể chuyện kinh dị (`--emotion`, tag nội tuyến):** hỗ trợ `neutral`, `vui`, `buon`, `thi_tham`, `ke_chuyen`, **`kinh_di`** (`[kinh dị]`, `[ma mị]`, `[truyện ma]` — tự tách nhịp hồi hộp theo vế câu, hạ trầm giọng & đuôi vang phòng tối nhẹ `HorrorDark`), `trang_trong`, `gap_gap`; kèm các cue nội tuyến (`[khúc khích]`, `[cười lạnh]`, `[thở dài]`, `[hắng giọng]`, `[nức nở]`, `[ừm]`, `[suỵt]`, `[nghỉ 0.8s]`…). Các cụm ngoặc vuông thông thường (`[1]`, `[TP.HCM]`) vẫn đọc bình thường.
- **Biến tốc nội suy sinc dải hạn (`VarispeedStream` 16-tap Blackman-Harris):** dịch đồng bộ cao độ `F0`, cộng hưởng thanh quản và nhịp đọc mượt mà giữa các cảm xúc, không gây double-voice và khớp tuyệt đối giữa batch (`speak`) và streaming (`stream`).
- **Mượn nhịp cảm xúc liên giọng `--emotion-ref <giọng|id|tệp>` (`emotion_ref` / `emotionRef`):** dùng chung cho CLI, HTTP API và `worker` — ghép mã tham chiếu nhịp đọc từ giọng khác hoặc tệp WAV `48 kHz` (mã hoá thuần Rust qua `MossAudioCodec`, 0 cần ONNX Runtime) nhưng giữ nguyên màu giọng `-v`. Trên HTTP API tự chặn đường dẫn tệp cục bộ từ request để đảm bảo an toàn.

## [0.2.4] - 2026-12-21

### Tính năng mới
- **Hỗ trợ `--speed <0.5–2.0>` giữ nguyên cao độ giọng trên mọi model (`base`, `q8`, `enhanced`, `nano`)** cho cả CLI (`speak`, `stream`, `clone`), HTTP API (`/v1/audio/speech`, `/v1/audio/clone`, `/v1/voices/clone`) và `vieneu worker`:
  - Các model họ `v3-Turbo` (Candle & ONNX) dùng bộ kéo giãn thời gian **TD-PICOLA có bảo vệ phụ âm/transient** (`crates/vieneu-tts/src/wsola.rs`) hỗ trợ cả batch lẫn streaming theo thời gian thực (`1.0×` đi thẳng bit-exact 0 overhead; giảm tốc giữ nguyên `1:1` phụ âm bật/xát không bị cà lăm hay méo thanh điệu tiếng Việt).
  - Model `nano` giữ cơ chế co giãn thời lượng trực tiếp tại `duration_predictor`.
  - Gỡ cảnh báo `X-VieNeu-Warning` cũ đối với `speed` trên model Turbo (nay chỉ cảnh báo khi gửi `steps`/`cfg`/`sway` cho model không phải `nano`).

## [0.2.3] - 2026-12-21

### Triết lý CPU-first mặc định & Cảnh báo phần cứng thông minh
- **Mặc định CPU-first trên mọi nền tảng (Windows, Linux, macOS Intel & Apple Silicon):** chạy không cờ (`vieneu speak`, `stream`, `serve`, `worker`, `clone`) luôn chạy trên **CPU** nhất quán, không chiếm VRAM. Tăng tốc GPU được bật tường minh qua cờ **`--gpu` / `--cuda` / `--device gpu`** hoặc biến môi trường **`VIENEU_DEVICE=gpu`**. Riêng Docker image **`:cuda12`** (và dịch vụ `vieneu-gpu` trong `docker-compose.yml`) đặt sẵn `VIENEU_DEVICE=gpu`.
- **Tự định tuyến `--backend auto --gpu` sang ONNX CUDA:** trên các gói binary tải sẵn Windows/Linux (Candle chỉ biên dịch CPU), nếu máy đã có sẵn đồ thị ONNX và ONNX Runtime CUDA (`vieneu download --ort cuda` + `vieneu download --backend onnx`), truyền `--gpu` sẽ tự động chuyển sang `ONNX / CUDA / FP32` thay vì kẹt trên Candle CPU.
- **Cảnh báo cụ thể ra `stderr` (không làm bẩn `stdout` / `--raw-stdout` / JSON `worker`):**
  - Cảnh báo chi tiết kèm lệnh khắc phục khi truyền `--gpu` / `VIENEU_DEVICE=gpu` nhưng thiết bị/runtime GPU chưa sẵn sàng và phải lùi về CPU (tách riêng hướng dẫn cho Windows/Linux, macOS ARM64, macOS Intel, ONNX và `nano`).
  - Cảnh báo khi tải hoặc nạp model mặc định **`base`** (FP32) trên máy RAM thấp (< 1.8 GB tổng hoặc < 800 MB trống; có đọc giới hạn cgroup Docker/K8s trên Linux) hoặc CPU `x86_64` thiếu `AVX2+FMA` (VPS KVM `kvm64` / `x86-64-v2`), gợi ý rõ cách chuyển sang `--model q8` (SIMD `SSSE3`, ~450 MB RAM) hoặc `--model nano` (~360 MB RAM).
  - Gợi ý trực tiếp khi thiếu `base` nhưng trên máy đã tải sẵn `nano` hoặc `enhanced`. Có thể tắt cảnh báo qua `VIENEU_SUPPRESS_WARNINGS=1`.
- **`vieneu info`** hiển thị thêm thiết bị mặc định (`CPU-first` / `GPU`), tập lệnh SIMD phát hiện được (`AVX-512` / `AVX2+FMA` / `SSSE3` / `ARM NEON + dotprod`), số luồng tự động và RAM trống/tổng.
- **Trần luồng CPU tự động (`<= 16`):** khi không đặt `--threads` hay `CANDLE_NUM_THREADS`, Candle và kernel decode tự kẹp tối đa **16 luồng** (tránh nghẽn E-core / đồng bộ NUMA trên PC 28–32 luồng và server 64–128 luồng, đồng thời giữ nguyên hiệu năng tối đa trên máy 1–16 luồng).

### Sửa lỗi & Đồng nhất CLI / HTTP API / worker
- **`vieneu download` nay tôn trọng `VIENEU_MODEL` và `VIENEU_BACKEND`** khi không truyền `--model` / `--backend` trên dòng lệnh (khớp hoàn toàn với `speak`, `serve`, `worker`).
- **`vieneu clone --auto-download`** tự bật `--with-clone` để tải kèm `speaker_encoder.onnx`, `denoiser.onnx` và ONNX Runtime khi còn thiếu.
- **Một bộ tham số tổng hợp dùng chung** cho CLI, HTTP API và `worker`, cùng tên, cùng khoảng giá trị; giá trị ngoài khoảng được kẹp về biên, giá trị sai kiểu bị từ chối (bảng đầy đủ trong README mục 5).
- **`vieneu serve` / `vieneu worker` nay dùng các cờ `--temp`, `--top-k`, `--seed`, `--no-denoise`, `--steps`…** làm giá trị mặc định (trước đây nhận rồi bỏ qua); request ghi đè được. `worker` dùng `--threads` khi request không đặt `options.threads`.
- **HTTP API:** thêm `speed` (chuẩn OpenAI) và `steps` / `cfg` / `sway` cho model `nano`, cùng `babble_retries`, `repetition_window`, `max_new_frames`. Header `X-VieNeu-Warning` khi `speed` không có tác dụng (model Turbo), `X-VieNeu-Stream: buffered` khi xin stream với `mp3`/`opus`/`flac`/`aac`.
- `/v1/audio/clone` và `/v1/voices/clone` nhận cùng một bộ trường ở cả JSON lẫn multipart; tệp mẫu ở trường `audio`, `file` hoặc `ref`.
- **worker:** nhận cả tên trường snake_case (như HTTP API) lẫn camelCase cũ; `maxChars` 60–400 như nơi khác; `seed` nhận mọi số nguyên ≥ 0; dùng được giọng clone đã lưu (`voices/<id>.json`) và tên giọng OpenAI.
- **CLI:** `-v alloy` / `nova`… như HTTP API; thêm `--device <cpu|gpu>`, `--rep-window`, `--max-new-frames`; `vieneu <lệnh> --help` in tuỳ chọn riêng từng lệnh; `--help` liệt kê đủ tham số; `--version` in `VieNeu-TTS-Rust v…`.
- Thư viện: thêm `vieneu_tts::synth_opts` (`SynthOverrides`, ánh xạ giọng OpenAI, đọc giọng đã lưu), `run_worker_stdio_with_config`, `parse_device_preference_str`, `resolve_default_want_gpu_from_env`, `detect_system_memory_mb`, `host_simd_label`, `candle_has_compiled_gpu`, và bộ hàm cảnh báo phần cứng.

## [0.2.2] - 2026-12-20

Gộp hai bản thử nghiệm `0.2.2-beta.1` và `0.2.2-beta.2` (chi tiết bên dưới).

### Cải thiện hiệu năng (Performance)
- **Đường Candle `FP32` trên CPU nhanh hơn ~3,6× (#3), vẫn giữ nguyên độ chính xác `FP32` (không lượng tử):** kernel `FP32` SIMD riêng (AVX-512 / AVX2+FMA, tự chọn lúc chạy) cho bước decode của backbone và acoustic decoder, KV cache chỉ ghi nối, LM head vector hoá, codec MOSS chỉ tính attention trên cửa sổ hợp lệ và xả số denormal. Đo trên Xeon 4 luồng, ~7,5 s audio: synth `9,5–10,7 s → 2,6–3,0 s` (Python `vieneu 3.8.7` `fp32` cùng máy: `4,85–5,77 s`), output lệch tối đa 1 LSB.
- **RAM `FP32` giảm ~½ và nạp model nhanh ~3×:** bỏ bản copy chuyển vị của mọi trọng số Linear (`1,28 GB → 0,71 GB`, load `1,5 s → 0,5 s`). Bản `q8` cũng được hưởng phần LM head + codec (synth `4,7 s → 3,2 s`).
- **Đường `--backend onnx` (#2):** giải mã MOSS theo cửa sổ 25 frame bằng `decode_step` (giống Python `vieneu 3.8.7`, #241) thay vì `decode_full` một lượt — output không đổi (±1 LSB), RAM giảm (`1,49 → 1,32 GB` câu 7 s; `1,58 → 1,34 GB` câu 22 s). Số luồng ORT mặc định = số core vật lý trong số CPU được cấp (tối đa 8) thay vì `min(CPU, 6)`. Đo trên Xeon 4 luồng: synth `5,5 s → 3,4 s`.
- **`q8` GGUF chạy trên kernel riêng (Q8_0 × Q8_0 tích nguyên AVX2 / ARM `sdot`, cùng cách tính với Candle/GGML):** bước decode của `q8` không còn đi qua thread pool của Candle (pool này spin không giới hạn khi chờ, sập hiệu năng khi bị ghim ít core — nặng nhất trên Windows). Xeon 4 luồng: synth `3,4 s → 2,3 s`, nay nhanh hơn `base` FP32 như kỳ vọng.
- **macOS:** bật kernel decode riêng cho cả bản build `accelerate` (trước đây chỉ dùng Accelerate cho mọi phép tính nên chạy `--cpu` chậm gần gấp đôi Python).
- **Windows:** số luồng tôn trọng CPU affinity của tiến trình (`start /affinity`, Task Manager). Ghim 1 core, `q8`: `111,8 s → 7,3 s`.
- **Máy có SMT (vd. 2 nhân / 4 luồng):** kernel decode mặc định dùng mọi CPU logic được cấp thay vì chỉ số nhân vật lý (Windows 2c/4t: `base` `4,6 s → 3,7 s`, `q8` `5,3 s → 3,6 s`).
- Biến môi trường mới: `VIENEU_HOST_KERNELS=0|1` (tắt/bật kernel mới; mặc định bật), `VIENEU_KERNEL_THREADS`, `VIENEU_KERNEL_SPIN_US`, `VIENEU_PROFILE=1` (in thời gian từng giai đoạn).
- **`--backend onnx` nạp model nhanh hơn (~0,3 s, ~15% trên máy thử 4 luồng):** session `decode_full` của codec MOSS chỉ được tạo khi thật sự cần (khi model thiếu `decode_step`); trước đây luôn được tạo dù không dùng. Thư mục codec chỉ có `decode_step` + `codec_browser_onnx_meta.json` (không có `decode_full`) nay cũng được coi là đủ.
- **`q8` trên CPU x86 cũ không có AVX2 (chỉ SSSE3):** thêm kernel Q8_0 SSSE3, nhanh ~2× so với đường generic.

### Tài liệu & kiểm thử
- README viết lại gọn hơn; số đo v0.2.0 và hướng dẫn nâng cấp chi tiết chuyển sang `docs/BENCHMARK-v0.2.0.md`, `docs/UPGRADE.md`.
- Workflow **Benchmark** đo Rust cũ/mới và Python trên Windows / Linux x64 / Linux ARM64 / macOS, xuất bảng kèm audio mẫu vào `docs/bench/`.

### Sửa lỗi (Fixed)
- **`q8` GGUF cực chậm trên VM / container bị giới hạn CPU (#2):** Candle chia luồng theo số core vật lý và spin-wait giữa các phép tính; khi tiến trình được cấp ít CPU hơn (`docker --cpus`, cgroup quota, VM bị steal) các luồng tranh nhau làm synth chậm hàng chục lần. Nay số luồng theo CPU thực được cấp (`taskset`/cgroup) và tắt spin; 1 core: `RTF 6,2 → 0,85`.
- **`vieneu download` gãy qua proxy (#2):** tin cả kho CA hệ thống / `SSL_CERT_FILE` (proxy chặn TLS), in rõ nguyên nhân lỗi kèm gợi ý, bỏ timeout tổng 15 phút, tự thử lại 5 lần và tải tiếp từ chỗ đứt (HTTP `Range`).
- **Tải model qua proxy SOCKS5 và proxy hệ thống (#2):** hỗ trợ `ALL_PROXY` / `HTTPS_PROXY=socks5h://host:port`; trên Windows/macOS tự dùng proxy cài trong hệ điều hành khi không đặt biến môi trường. Gợi ý lỗi mạng nhắc cả proxy SOCKS và `NO_PROXY`.
- **Tải nối tiếp an toàn hơn:** lần thử lại gửi `Range` kèm `If-Range` (ETag/Last-Modified của lần đầu) và kiểm tra `Content-Range`; nếu file trên server đã đổi thì tải lại từ đầu thay vì ghép sai.
- **`--threads N` nay luôn thắng `CANDLE_NUM_THREADS` / `RAYON_NUM_THREADS` có sẵn trong môi trường**, và chấp nhận cả cú pháp `--threads=N`. Khi không truyền `--threads`, biến môi trường vẫn được tôn trọng.
- **Thread pool của kernel decode:** nếu một lần chạy bị panic, pool không còn rơi vĩnh viễn về chế độ 1 luồng, và lần chạy sau không báo panic oan do cờ cũ còn sót.
- **Số luồng ONNX mặc định trên Linux** đếm số nhân vật lý *trong tập CPU được cấp* (cpuset/taskset) thay vì của cả máy chủ — vd. cpuset `0,1,16,17` (2 nhân × 2 luồng SMT) nay dùng 2 luồng.
- Workflow benchmark chỉ commit `docs/bench` khi chạy tay (`workflow_dispatch`), không còn commit tự động khi push.
- Dọn file `__pycache__` lỡ commit, sửa tên CPU ARM64 trong README (Neoverse-N2).

---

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
