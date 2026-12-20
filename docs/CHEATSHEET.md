# VieNeu-TTS — Cheatsheet tham số (v0.2.2)

Tra nhanh mọi lệnh, tham số, biến môi trường và HTTP API của `vieneu`.
Giá trị mặc định lấy từ mã nguồn (`SynthParams` trong `crates/vieneu-tts/src/engine.rs`).

```bash
# Build bản release cho Mac (Metal + Accelerate)
cargo build --release --bin vieneu --features metal,accelerate
alias vieneu="$PWD/target/release/vieneu"
```

> **Lưu ý trên Mac:** luôn dùng `--backend candle --cpu`. `--backend auto` chọn Candle trên
> Metal, mà Metal lại chậm nhất. Không có biến môi trường nào thay cho `--cpu`, nên phải ghi
> cờ này vào mỗi lệnh. Số đo trên M3 (v0.2.2, câu 10 giây):
>
> | Model | Candle CPU | ONNX | Candle Metal |
> | :--- | :--- | :--- | :--- |
> | `q8` | **RTF 0.107**, 0.7 GB | — | 0.303 |
> | `base` | 0.190, 1.0 GB | 0.193, 1.3 GB | 0.325 |
> | `enhanced` | **0.194**, 0.8 GB | 0.194, 1.3 GB | 0.326 |
>
> Candle CPU nhanh ngang ONNX, có tiếng sớm hơn (khoảng 125 ms so với 160 ms) và nạp model
> nhanh hơn (0.2 s so với 1.6 s). Bản Candle của `enhanced` cần tải riêng file safetensors:
> `vieneu download --model enhanced` (không kèm `--backend onnx`).

## 1. Các lệnh

| Lệnh | Việc |
| :--- | :--- |
| `speak` | Đọc văn bản, xuất ra một file WAV hoàn chỉnh |
| `stream` | Đọc cuốn chiếu, có tiếng sau khoảng 190 ms. Xuất ra WAV hoặc `--raw-stdout` |
| `clone` | Nhân bản giọng từ một đoạn ghi âm mẫu |
| `serve` | Chạy HTTP API kiểu OpenAI |
| `worker` | Tiến trình nền nhận lệnh JSON qua stdin/stdout |
| `voices` | Liệt kê, lọc hoặc xoá giọng |
| `g2p` | Xem văn bản được chuẩn hoá và phiên âm ra sao (số, viết tắt...) |
| `download` | Tải model |
| `info` | Kiểm tra model, backend, ffmpeg đang có |

## 2. Tham số chung

Dùng được cho `speak`, `stream`, `clone`, `serve`, `worker`.

### Model và backend

| Tham số | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `--model`, `-m` | `base` | `base` (gốc), `enhanced` (bản d3, ít lỗi hơn), `q8` (một file GGUF 179 MB), `nano` (24 kHz, rất nhẹ), hoặc đường dẫn tới thư mục hay file `.gguf` |
| `--backend`, `-b` | `auto` | `onnx`, `candle` hoặc `auto` (ưu tiên Candle nếu có safetensors) |
| `--checkpoint <path>` | | Trỏ thẳng tới thư mục checkpoint tuỳ chỉnh |
| `--cpu` | GPU nếu có | Ép Candle chạy CPU, không dùng Metal |
| `--threads <N>` | `0` (số nhân vật lý, tối đa 8) | Số luồng CPU cho Candle và ONNX. Đặt 4 để máy còn sức làm việc khác |
| `--home <dir>` | cạnh file chạy / thư mục hiện tại | Thư mục gốc chứa `models/`, `runtime/`, `voices/` |
| `--auto-download` | tắt | Tự tải model còn thiếu |
| `--idle-timeout <giây>` | `20` | Chỉ cho `serve`/`worker`: rảnh bao lâu thì giải phóng model. `0` = luôn giữ trong RAM |

### Lấy mẫu (ngữ điệu và độ ổn định)

| Tham số | Mặc định | Khoảng | Ý nghĩa và cách chỉnh |
| :--- | :--- | :--- | :--- |
| `--seed <số>` | ngẫu nhiên | | Cùng seed, văn bản và giọng thì ra cùng kết quả. Nên cố định khi làm phim |
| `--temp` | `0.8` | 0.0–1.5 | Độ ngẫu hứng. 0.6–0.7 thì đều, ít lỗi. 0.9–1.0 thì biểu cảm hơn nhưng dễ lỗi |
| `--top-k` | `25` | | Mỗi bước chỉ chọn trong K khả năng cao nhất. Nhỏ hơn thì an toàn hơn |
| `--top-p` | `0.95` | 0.1–1.0 | Chỉ chọn trong nhóm có tổng xác suất p. Nhỏ hơn thì an toàn hơn |
| `--rep-penalty` | `1.2` | 1.0–2.0 | Phạt lặp âm (cửa sổ 64 token), chống đọc lặp hoặc kẹt |
| `--max-chars` | `180` | | Câu dài hơn bị cắt thành nhiều đoạn rồi ghép lại |
| `--babble-retries` | `2` | 0–3 | Câu tối đa 3 âm tiết mà nghi đọc lung tung thì đọc lại tối đa N lần |

### Tốc độ và thời lượng (mọi model)

| Tham số | Mặc định | Khoảng | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `--speed` | `1.0` | 0.5–2.0 | Tốc độ so với nhịp tự nhiên của giọng. Trong khoảng 0.8–1.24× model tự đọc nhanh/chậm; ngoài khoảng đó phần còn lại co giãn bằng WSOLA (giữ cao độ). Gần đúng: lệch thường dưới 5%, tối đa khoảng 13% tuỳ giọng |
| `--duration <giây>` | | 0.3–120 | Ép kết quả dài **chính xác** N giây, ví dụ khớp khung phụ đề. Chỉ dùng với `speak` và `clone`, không dùng với `stream` |

Lần đầu dùng một cặp giọng và tốc độ mới, request chậm hơn khoảng 0.5–1.5 s để chỉnh nhịp giọng mẫu; các lần sau dùng cache.

### Clone

| Tham số | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `--no-denoise` | bật khử nhiễu | Không khử nhiễu file mẫu (dùng khi file mẫu đã sạch) |
| `--no-ref-codes` | dùng | Chỉ lấy âm sắc, không bắt chước nhịp đọc của đoạn mẫu |

### Chỉ cho `--model nano`

| Tham số | Mặc định | Khoảng | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `--steps` | `16` | 1–64 | Số bước sinh. Nhiều hơn thì kỹ hơn nhưng chậm hơn |
| `--cfg` | `3.0` | 0–10 | Mức bám theo văn bản và giọng |
| `--sway` | `0.0` | -2..2 | Hệ số lấy mẫu theo thời gian |

## 3. Tham số riêng của từng lệnh

### `speak` / `stream`

| Tham số | Ý nghĩa |
| :--- | :--- |
| `-t "văn bản"` / `-f file.txt` | Văn bản cần đọc, gõ trực tiếp hoặc lấy từ file |
| `-v <giọng>` | Slug (`hai_dang`), tên có dấu hoặc bí danh. Mặc định: Hải Đăng |
| `--voice-file profile.json` | Dùng hồ sơ giọng clone lưu ở chỗ khác |
| `-o out.wav` | File xuất ra |
| `--raw-stdout` | Chỉ `stream`: đẩy âm thanh thô ra stdout để nối sang chương trình khác |

### `clone`

| Tham số | Ý nghĩa |
| :--- | :--- |
| `--ref mau.wav` | Bắt buộc. File mẫu 3.5–5 s, một người nói (`.wav`, `.mp3`, `.m4a`...) |
| `--id giong_toi` | Lưu thành `voices/giong_toi.json`, sau đó dùng `-v giong_toi` |
| `--name "Tên hiển thị"` | Tên hiển thị của giọng |
| `--save-voice file.json` | Lưu hồ sơ giọng ra đường dẫn tuỳ chọn |
| `-t`, `-o` | Đọc thử luôn một câu |

Lệnh in ra điểm SECS: độ giống giọng mẫu (0–1). README đo được khoảng 0.83–0.88 với file mẫu tốt.
Điểm thấp hẳn hơn thì nên thử file mẫu khác.

### `serve`

| Tham số | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `--host`, `-H` | `127.0.0.1` | Địa chỉ lắng nghe. `0.0.0.0` để máy khác trong mạng gọi được |
| `--port`, `-p` | `8080` | Cổng |
| `--api-key <key>` | | Bắt client gửi `Authorization: Bearer <key>` |

Engine xử lý request **tuần tự** (một luồng); gửi song song không nhanh hơn.

### `voices`

| Tham số | Ý nghĩa |
| :--- | :--- |
| `--region bac\|trung\|nam` | Lọc theo miền (gõ có dấu cũng được) |
| `--gender nam\|nu` | Lọc theo giới tính |
| `--style tu_nhien\|tin_tuc\|doc_truyen` | Lọc theo phong cách |
| `--json` | Xuất danh sách dạng JSON |
| `--delete <id>` | Xoá giọng clone |

### `download`

| Tham số | Ý nghĩa |
| :--- | :--- |
| `--model base\|enhanced\|q8\|nano\|all` | Model cần tải |
| `--backend onnx` | Tải bản ONNX |
| `--with-clone` | Tải thêm model phụ cho clone |
| `--hf-token <token>` | Token cho repo gated (enhanced). Nên dùng biến `HF_TOKEN` thay vì gõ vào lệnh |
| `--hf-repo owner/repo`, `--hf-rev` | Tải checkpoint tuỳ chỉnh |
| `--hf-endpoint <url>` | Dùng mirror |
| `--ort auto\|cpu\|cuda12\|cuda13` | Bản ONNX Runtime cần tải |

## 4. HTTP API (`serve`)

Tóm tắt các trường hay dùng. Đặc tả đầy đủ (kiểu dữ liệu, giới hạn, response mẫu, mã lỗi): [API.md](API.md).

### `POST /v1/audio/speech` (JSON)

| Trường | Ý nghĩa |
| :--- | :--- |
| `input` | Bắt buộc. Văn bản cần đọc |
| `voice` | Tên giọng. Nhận cả tên giọng OpenAI (`alloy`, `nova`...), server tự ánh xạ sang giọng Việt |
| `response_format` | `wav` (mặc định), `pcm`, hoặc `mp3`/`opus`/`flac`/`aac` (cần ffmpeg) |
| `stream` | `true` để nhận âm thanh cuốn chiếu |
| `speed` | Tốc độ đọc, chuẩn OpenAI. Giá trị 0.25–4.0 được kẹp về 0.5–2.0 |
| `duration` | Mở rộng: ép âm thanh dài đúng N giây (0.3–120). Không dùng cùng `stream` |
| `seed`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_chars` | Giống tham số CLI cùng tên |

Header trả về: `X-Synthesis-Ms`, `X-Audio-Seconds`, `X-RTF`, `X-Backend`.

### Các route khác

| Route | Việc |
| :--- | :--- |
| `GET /health` | Kiểm tra server còn chạy |
| `GET /v1/models` | Danh sách model |
| `POST /v1/models/unload` | Giải phóng model khỏi RAM |
| `GET /v1/voices` | Danh sách giọng |
| `POST /v1/voices/clone` | Đăng ký giọng clone. Multipart: `audio`, `id`, `name`, `denoise`, `use_ref_codes` |
| `DELETE /v1/voices/{id}` | Xoá giọng clone |
| `POST /v1/audio/clone` | Clone rồi đọc ngay, không lưu. Multipart: `audio`, `input`, `response_format`, `stream`, `seed`, `speed`, `duration`... |
| `POST /v1/g2p` | Chuẩn hoá và phiên âm văn bản |

## 5. Biến môi trường

| Biến | Tương đương / Ý nghĩa |
| :--- | :--- |
| `VIENEU_BACKEND` | `--backend` |
| `VIENEU_MODEL` | `--model` |
| `VIENEU_IDLE_TIMEOUT` | `--idle-timeout` |
| `VIENEU_API_KEY` | `--api-key` |
| `VIENEU_HOME` | `--home` |
| `HF_TOKEN`, `HF_ENDPOINT` | `--hf-token`, `--hf-endpoint` |
| `VIENEU_FFMPEG_PATH` | Đường dẫn ffmpeg |
| `ORT_DYLIB_PATH` | Đường dẫn thư viện ONNX Runtime |
| `VIENEU_PROFILE` | `1` = in thời gian từng giai đoạn (prefill, decode, codec...) |
| `VIENEU_KERNEL_THREADS` | Số luồng của kernel decode trên CPU (mặc định: số CPU được cấp) |
| `VIENEU_HOST_KERNELS` | `0` = tắt kernel CPU tối ưu, quay về Candle gốc (để đối chiếu hoặc gỡ lỗi) |
| `VIENEU_VOICES_JSON` | File danh mục giọng tuỳ chỉnh |

## 6. Thẻ cảm xúc trong văn bản

| Viết trong văn bản | Hiệu ứng |
| :--- | :--- |
| `[cười]` | Tiếng cười |
| `[thở dài]` | Tiếng thở dài |
| `[hắng giọng]` | Tiếng hắng giọng |

Ngoài ba thẻ này, sắc thái (vui, buồn, giận, ngạc nhiên...) do câu chữ và dấu câu quyết định.
Nghe thử từng giọng với từng sắc thái ở trang mẫu nghe `samples/voice-preview/index.html`.

## 7. Danh sách 33 giọng dựng sẵn

★ = giọng nổi bật (featured).

| Slug | Tên | Giới | Miền | Phong cách | |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `adam_bua` | Adam bựa | Nam | Bắc | Tự nhiên | ★ |
| `truc_ly` | Trúc Ly | Nữ | Bắc | Tự nhiên | ★ |
| `thien_minh` | Thiện Minh | Nam | Bắc | Kể chuyện | ★ |
| `mai_anh` | Mai Anh | Nữ | Bắc | Tin tức | ★ |
| `hai_dang` | Hải Đăng | Nam | Bắc | Tự nhiên | ★ |
| `thuy_dung` | Thùy Dung | Nữ | Nam | Tin tức | ★ |
| `thien_tam_duc` | Thiền Tâm Đức | Nam | Bắc | Kể chuyện | ★ |
| `ngoc_huyen` | Ngọc Huyền | Nữ | Bắc | Tự nhiên | ★ |
| `quang_son` | Quang Sơn | Nam | Trung | Tự nhiên | ★ |
| `ngoc_tran` | Ngọc Trân | Nữ | Trung | Tự nhiên | ★ |
| `adam` | Adam | Nam | Nam | Tự nhiên | |
| `bao_trang` | Bảo Trang | Nữ | Bắc | Tự nhiên | |
| `gia_huy` | Gia Huy | Nam | Nam | Kể chuyện | |
| `ha_my` | Hà My | Nữ | Bắc | Tự nhiên | |
| `huu_duc` | Hữu Đức | Nam | Bắc | Tin tức | |
| `kim_oanh` | Kim Oanh | Nữ | Nam | Kể chuyện | |
| `kim_thanh` | Kim Thanh | Nữ | Nam | Kể chuyện | |
| `mai_chi` | Mai Chi | Nữ | Bắc | Tự nhiên | |
| `minh_triet` | Minh Triết | Nam | Nam | Tin tức | |
| `minh_duc` | Minh Đức | Nam | Bắc | Tin tức | |
| `my_duyen` | Mỹ Duyên | Nữ | Nam | Kể chuyện | |
| `ngoc_linh` | Ngọc Linh | Nữ | Bắc | Kể chuyện | |
| `pham_tuyen` | Phạm Tuyên | Nam | Bắc | Tự nhiên | |
| `quang_minh` | Quang Minh | Nam | Bắc | Tin tức | |
| `quoc_tuan` | Quốc Tuấn | Nam | Bắc | Tự nhiên | |
| `quynh_anh` | Quỳnh Anh | Nữ | Bắc | Kể chuyện | |
| `thanh_binh` | Thanh Bình | Nam | Bắc | Kể chuyện | |
| `thai_son` | Thái Sơn | Nam | Nam | Kể chuyện | |
| `thuc_doan` | Thục Đoan | Nữ | Nam | Kể chuyện | |
| `tien_dat` | Tiến Đạt | Nam | Bắc | Tự nhiên | |
| `xuan_vinh` | Xuân Vĩnh | Nam | Bắc | Tự nhiên | |
| `doan_trang` | Đoan Trang | Nữ | Bắc | Tự nhiên | |
| `duc_tri` | Đức Trí | Nam | Nam | Kể chuyện | |

## 8. Công thức hay dùng

```bash
# Đọc một câu với model enhanced
vieneu speak -b candle --cpu -m enhanced -v thien_minh -t "Xin chào các bạn." -o out.wav

# Đọc cả file văn bản, giọng ổn định và lặp lại được
vieneu speak -b candle --cpu -m enhanced -v mai_anh -f kich_ban.txt --seed 7 --temp 0.65 -o kich_ban.wav

# Nghe ngay trong lúc sinh
vieneu stream -b candle --cpu -v ngoc_huyen -t "Thử nghe trực tiếp." --raw-stdout | ffplay -f s16le -ar 48000 -ch_layout mono -nodisp -autoexit -

# Clone giọng rồi dùng lại
vieneu clone --ref mau.wav --id giong_toi --name "Giọng tôi" -t "Câu đọc thử." -o thu.wav
vieneu speak -v giong_toi -t "Từ giờ dùng giọng này." -o a.wav

# Đọc nhanh hơn 20%, hoặc ép một câu dài đúng 3.2 giây
vieneu speak -b candle --cpu -v thien_minh --speed 1.2 -t "Nhanh lên nào!" -o nhanh.wav
vieneu speak -b candle --cpu -v thien_minh --duration 3.2 -t "Câu thoại phải vừa khung phụ đề." -o vua_khung.wav

# Nhanh và nhẹ nhất: q8 (bản nén 8 bit của base, 1 file 188 MB)
vieneu speak -m q8 -b candle --cpu -v hai_dang -t "Bản GGUF gọn nhẹ." -o q8.wav

# Lọc giọng nữ miền Nam
vieneu voices --gender nu --region nam
```

### Lồng tiếng phim (server giữ model trong RAM)

```bash
vieneu serve --model enhanced --backend candle --cpu --idle-timeout 0 --port 8080

curl -s http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input":"Câu thoại...","voice":"thien_minh","seed":7,"temperature":0.65,"duration":2.8}' -o line_001.wav
```
