# VieNeu-TTS — HTTP API contract (v0.2.2)

Tài liệu tra cứu cho `vieneu serve`. Mọi hành vi dưới đây lấy từ `crates/vieneu-cli/src/server.rs`
và đã được gọi thử trên server thật. Tham số dòng lệnh xem ở [CHEATSHEET.md](CHEATSHEET.md).

## Mục lục

- [1. Khởi động và quy ước chung](#1-khởi-động-và-quy-ước-chung)
- [2. Bảng route](#2-bảng-route)
- [3. `POST /v1/audio/speech`](#3-post-v1audiospeech)
- [4. `POST /v1/audio/clone`](#4-post-v1audioclone)
- [5. Quản lý giọng](#5-quản-lý-giọng)
- [6. Model và trạng thái](#6-model-và-trạng-thái)
- [7. `POST /v1/g2p`](#7-post-v1g2p)
- [8. Lỗi](#8-lỗi)
- [9. Những điểm dễ vấp](#9-những-điểm-dễ-vấp)
- [10. Ví dụ client](#10-ví-dụ-client)

## 1. Khởi động và quy ước chung

```bash
vieneu serve --model enhanced --backend candle --cpu --idle-timeout 0 \
  --host 127.0.0.1 --port 8080 [--api-key <khoá>]
```

| Mục | Giá trị |
| :--- | :--- |
| Địa chỉ mặc định | `http://127.0.0.1:8080` (`--host`/`-H`, `--port`/`-p`) |
| Xác thực | Tắt mặc định. Bật bằng `--api-key` hoặc `VIENEU_API_KEY`; khi đó mọi route trừ `/health` cần header `Authorization: Bearer <khoá>` |
| CORS | `Access-Control-Allow-Origin: *`; cho phép `GET, POST, DELETE, OPTIONS` và header `Authorization, Content-Type`. Mọi `OPTIONS` trả `204` |
| Header đọc được từ trình duyệt | `X-Synthesis-Ms, X-Audio-Seconds, X-RTF, X-Backend, X-SECS` |
| Giới hạn body | 25 MiB (26 214 400 byte), cả JSON lẫn multipart |
| Xử lý | Một luồng engine, request được xếp hàng chạy **tuần tự**. Gửi song song không nhanh hơn |
| Model | Cố định theo lệnh `serve`. Trường `model` trong request bị bỏ qua |
| Âm thanh trả về | Mono, PCM 16 bit, 48 000 Hz (model `nano`: 24 000 Hz; xem `sample_rate` ở `/health`). Đỉnh được chuẩn hoá về tối đa 0.98 |
| Tự giải phóng RAM | Sau `--idle-timeout` giây không có request (mặc định 20, `0` = tắt). Request kế tiếp tự nạp lại model, phải chờ thêm thời gian nạp (khoảng 0.1–1.6 s tuỳ backend) |

**Cách server tìm giọng** (trường `voice`), theo thứ tự:
1. Giọng clone đã lưu có `id` trùng khớp (file `<home>/voices/<id>.json`).
2. Tên giọng OpenAI: `alloy` → Hải Đăng, `echo` → Minh Đức, `fable` → Thanh Bình, `onyx` → Đức Trí,
   `nova` → Ngọc Huyền, `shimmer` → Mai Anh (không phân biệt hoa thường).
3. Giọng dựng sẵn theo tên có dấu (`"Hải Đăng"`), slug (`hai_dang`) hoặc bí danh.
4. Bỏ trống `voice` → giọng mặc định (`default_voice` trong `GET /v1/voices`, thường là Hải Đăng).

## 2. Bảng route

| Method | Route | Body | Trả về |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | JSON trạng thái. Không cần API key |
| `GET` | `/v1/models` | — | JSON danh sách model |
| `POST` | `/v1/models/unload` | — | JSON; giải phóng model khỏi RAM |
| `GET` | `/v1/voices` | — | JSON giọng dựng sẵn, tên OpenAI và giọng clone |
| `GET` | `/v1/voices/{id}` | — | JSON một giọng |
| `POST` | `/v1/voices/clone` | multipart hoặc JSON | `201` + JSON giọng mới |
| `DELETE` | `/v1/voices/{id}` | — | JSON; xoá giọng clone |
| `POST` | `/v1/audio/speech` | JSON | Âm thanh |
| `POST` | `/v1/audio/clone` | multipart hoặc JSON | Âm thanh |
| `POST` | `/v1/g2p` | JSON | JSON phiên âm |

## 3. `POST /v1/audio/speech`

Tương thích OpenAI `audio.speech`. Body bắt buộc là JSON với `Content-Type: application/json`.

### Request

| Trường | Kiểu | Mặc định | Hợp lệ | Ghi chú |
| :--- | :--- | :--- | :--- | :--- |
| `input` | string | — | không rỗng | **Bắt buộc.** Có thể chứa thẻ `[cười]`, `[thở dài]`, `[hắng giọng]` |
| `voice` | string | giọng mặc định | xem mục 1 | |
| `response_format` | string | `wav` | `wav`, `pcm`, `mp3`, `opus`, `flac`, `aac` | 4 định dạng sau cần ffmpeg. `pcm` luôn trả kiểu stream |
| `stream` | bool | `false` | | Chỉ có tác dụng với `wav`/`pcm` (xem bên dưới) |
| `speed` | number | `1.0` | > 0; kẹp về 0.5–2.0 | Tốc độ so với nhịp tự nhiên của giọng. `0` hoặc âm → `400` |
| `duration` | number | — | 0.3–120 | Ép âm thanh dài đúng N giây. Không dùng cùng `stream` hay `pcm` |
| `seed` | integer ≥ 0 | ngẫu nhiên | | Cùng seed + cùng tham số → cùng kết quả |
| `temperature` | number | `0.8` | kẹp 0–1.5 | Thấp hơn thì ổn định hơn, ít biểu cảm hơn |
| `top_k` | integer | `25` | tối đa 100 | |
| `top_p` | number | `0.95` | kẹp 0.1–1.0 | |
| `repetition_penalty` | number | `1.2` | kẹp 1.0–2.0 | |
| `max_chars` | integer | `180` | kẹp 60–400 | Độ dài tối đa mỗi đoạn khi tách câu |
| `model` | string | — | bất kỳ | Bị bỏ qua |

Trường lạ bị bỏ qua. Giá trị ngoài khoảng bị **kẹp lại**, không báo lỗi; riêng `speed` ≤ 0 và `duration` ngoài khoảng thì báo lỗi.

### Chế độ trả về

| Điều kiện | Chế độ | `Content-Type` |
| :--- | :--- | :--- |
| `response_format` = `wav`, `stream` = `false` | Trả nguyên file | `audio/wav` |
| `response_format` = `wav`, `stream` = `true` | Stream | `audio/wav` |
| `response_format` = `pcm` (bất kể `stream`) | Stream | `audio/pcm; rate=48000; encoding=signed-int; bits=16; channels=1` |
| `mp3` / `opus` / `flac` / `aac` (bất kể `stream`) | Trả nguyên file | `audio/mpeg` / `audio/ogg` / `audio/flac` / `audio/mp4` |

**Trả nguyên file:** status `200`, kèm header

| Header | Ví dụ | Ý nghĩa |
| :--- | :--- | :--- |
| `X-Synthesis-Ms` | `1080` | Thời gian sinh (ms), không tính mã hoá ffmpeg |
| `X-Audio-Seconds` | `10.060` | Độ dài âm thanh |
| `X-RTF` | `0.107` | `X-Synthesis-Ms / 1000 / X-Audio-Seconds` |
| `X-Backend` | `Candle / CPU (Accelerate) / FP32` | Backend đang chạy |

**Stream:** `Transfer-Encoding: chunked`, chỉ có header `X-Backend`.
- Với `wav`: 44 byte đầu là WAV header có trường kích thước đặt `0xFFFFFFFF` (độ dài chưa biết), sau đó là PCM.
  Một số trình đọc sẽ báo độ dài sai; đọc theo luồng hoặc tự sửa header nếu cần lưu file.
- Với `pcm`: chỉ có dữ liệu thô, int16 little-endian, mono.
- Byte âm thanh đầu tiên đến sau khoảng 110–170 ms. Nếu lỗi xảy ra giữa chừng, server ngắt kết nối,
  không có JSON lỗi. Client cần coi việc mất kết nối trước khi hết dữ liệu là lỗi.
- `speed` dùng được khi stream. Nếu tốc độ nằm ngoài khoảng model tự đạt được (khoảng 0.8–1.24×),
  server sinh từng đoạn rồi mới co giãn, nên mỗi đoạn đến muộn hơn.

### Ví dụ

```bash
curl -s http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input":"Câu thoại số một.","voice":"thien_minh","seed":7,"temperature":0.65,"duration":2.8}' \
  -o line_001.wav
```

## 4. `POST /v1/audio/clone`

Clone giọng từ file mẫu rồi đọc ngay, **không lưu** giọng. Mỗi request phải xử lý lại file mẫu, nên chậm
hơn dùng giọng đã lưu. Đọc nhiều câu cùng một giọng thì dùng `POST /v1/voices/clone` một lần.

### Multipart (`multipart/form-data`)

| Trường | Ghi chú |
| :--- | :--- |
| `audio` (hoặc `file`, `ref`) | **Bắt buộc.** File mẫu; đuôi file cho biết định dạng (wav, mp3...) |
| `input` (hoặc `text`) | **Bắt buộc.** Văn bản cần đọc |
| `response_format` | Như mục 3 |
| `stream` | `true`, `1`, `yes` → bật; giá trị khác → tắt |
| `seed` | Số nguyên; giá trị không hợp lệ bị bỏ qua (thành ngẫu nhiên) |
| `speed`, `duration` | Như mục 3; không phải số → `400` |
| `denoise` | Lọc nhiễu file mẫu. Mặc định bật; `false` hoặc `0` → tắt |
| `use_ref_codes` | Dùng mã âm thanh của mẫu ngoài speaker embedding. Mặc định bật; `false` hoặc `0` → tắt |

Multipart **không** nhận `temperature`, `top_k`, `top_p`, `repetition_penalty`. Cần các tham số này thì gửi JSON.

### JSON (`Content-Type` khác multipart)

| Trường | Kiểu | Ghi chú |
| :--- | :--- | :--- |
| `input` | string | **Bắt buộc** |
| `audio_base64` | string | **Bắt buộc.** File mẫu mã hoá base64 chuẩn, được hiểu là WAV |
| `response_format`, `stream`, `seed`, `speed`, `duration` | | Như mục 3 |
| `temperature`, `top_k`, `top_p`, `repetition_penalty` | | Như mục 3 |
| `denoise`, `use_ref_codes` | bool | Mặc định `true` |

Không có `voice` và `max_chars` (`max_chars` cố định 180).

### Response

Giống mục 3, với hai khác biệt:
- Khi trả nguyên file, có thêm `X-SECS`: độ giống giọng giữa kết quả và file mẫu (cosine, 0–1; thường
  khoảng 0.8–0.9 với mẫu sạch). Header này vắng mặt nếu không đo được.
- Không có header `X-Backend`, kể cả khi stream.

```bash
curl -s http://127.0.0.1:8080/v1/audio/clone \
  -F audio=@mau.wav -F input="Đọc thử một lần." -F speed=1.1 -o thu.wav -D -
```

## 5. Quản lý giọng

### `GET /v1/voices`

```json
{
  "default_voice": "Hải Đăng",
  "preset_count": 33,
  "presets": [
    {
      "id": "ngoc_huyen", "name": "Ngọc Huyền",
      "description": "Nữ · Bắc · Giọng đọc tự nhiên",
      "gender": "female", "region": "Bắc", "style": "tu_nhien",
      "featured": 8, "aliases": [], "code_frames": 63, "is_default": false
    }
  ],
  "openai_aliases": { "alloy": "Hải Đăng", "nova": "Ngọc Huyền" },
  "custom": [
    {
      "id": "giong_toi", "name": "Giọng tôi", "model": "pnnbao-ump/VieNeu-TTS-v3-Turbo",
      "created_at": "2026-12-20T17:46:01.695809+00:00",
      "embedding_dim": 192, "code_frames": 63
    }
  ]
}
```

- `gender`: `male` hoặc `female`. `region`: `Bắc`, `Trung`, `Nam`.
- `featured`: số thứ tự giọng nổi bật, hoặc `null`.
- `custom` được sắp theo `id`. `code_frames` = 0 nếu giọng clone không lưu mã âm thanh.

### `GET /v1/voices/{id}`

Tìm giọng clone theo `id` trước, rồi đến giọng dựng sẵn (nhận slug, tên có dấu, bí danh, tên OpenAI).

```json
{"kind":"custom","id":"giong_toi","name":"Giọng tôi","model":"...","created_at":"...","embedding_dim":192,"code_frames":63}
{"kind":"preset","voice":{"id":"ngoc_huyen","name":"Ngọc Huyền", "...": "như phần tử của presets"}}
```

Không tìm thấy → `404`.

### `POST /v1/voices/clone`

Lưu giọng clone vào `<home>/voices/<id>.json`, dùng lại bằng `"voice": "<id>"`.

| Trường | Multipart | JSON | Ghi chú |
| :--- | :--- | :--- | :--- |
| `name` | ✓ | ✓ | **Bắt buộc.** Tên hiển thị, có dấu được |
| `id` | ✓ | ✓ | Tuỳ chọn. 1–64 ký tự, chỉ gồm `A–Z a–z 0–9 - _` |
| `audio` / `file` | ✓ | — | **Bắt buộc** với multipart |
| `audio_base64` | — | ✓ | **Bắt buộc** với JSON (được hiểu là WAV) |
| `denoise` | ✓ | ✓ | Mặc định `true` |
| `use_ref_codes` | ✓ | ✓ | Mặc định `true` |

Response `201 Created`:

```json
{"id":"giong_toi","name":"Giọng tôi","model":"pnnbao-ump/VieNeu-TTS-v3-Turbo","created_at":"2026-12-20T17:46:01.695809+00:00","embedding_dim":192,"code_frames":63}
```

- Trùng `id` với giọng đã có → **ghi đè**, không báo lỗi.
- Giọng clone gắn với model lúc tạo (trường `model`); nên clone lại khi đổi model.

```bash
curl -s http://127.0.0.1:8080/v1/voices/clone -F name="Giọng tôi" -F id=giong_toi -F audio=@mau.wav
```

### `DELETE /v1/voices/{id}`

Chỉ xoá được giọng clone. Thành công: `{"deleted":true,"id":"giong_toi"}`. Không có → `404`;
`id` sai định dạng → `400`.

## 6. Model và trạng thái

### `GET /health`

```json
{
  "status": "ok", "version": "0.2.2",
  "model": "pnnbao-ump/VieNeu-TTS-v3-Turbo",
  "backend": "Candle / CPU (Accelerate) / Q8_0 (GGUF)",
  "model_loaded": true, "idle_timeout_secs": 0, "sample_rate": 48000,
  "preset_voices": 33, "custom_voices": 0
}
```

`model_loaded` = `false` sau khi model tự giải phóng hoặc bị unload; request tổng hợp kế tiếp sẽ nạp lại.

### `GET /v1/models`

Danh sách cố định, `active: true` đánh dấu model đang chạy.

```json
{"object":"list","data":[
  {"id":"pnnbao-ump/VieNeu-TTS-v3-Turbo","object":"model","owned_by":"pnnbao-ump","default":true,"gated":false,"active":true},
  {"id":"pnnbao-ump/VieNeu-TTS-v3-Nano","object":"model","owned_by":"pnnbao-ump","default":false,"gated":false,"active":false},
  {"id":"blaze-voice-ai/vienue-v3-turbo-enhanced","object":"model","owned_by":"blaze-voice-ai","default":false,"gated":true,
   "gated_url":"https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced","active":false},
  {"id":"tts-1","object":"model","owned_by":"openai-compat-alias","active":false},
  {"id":"tts-1-hd","object":"model","owned_by":"openai-compat-alias","active":false}
]}
```

Model `base` và `q8` cùng báo id `pnnbao-ump/VieNeu-TTS-v3-Turbo`; phân biệt bằng `backend` ở `/health`.

### `POST /v1/models/unload`

```json
{"status":"ok","unloaded":true,"model_loaded":false}
```

`unloaded` = `false` nếu model vốn chưa nạp.

## 7. `POST /v1/g2p`

Xem văn bản được chuẩn hoá, tách đoạn và phiên âm thế nào trước khi đọc. Hữu ích để kiểm tra số, ngày tháng, từ viết tắt.

| Trường | Kiểu | Mặc định | Ghi chú |
| :--- | :--- | :--- | :--- |
| `text` | string | — | **Bắt buộc** |
| `max_chars` | integer | `180` | Kẹp 60–400 |

```json
{"chunks":[{
  "normalized": "xin chào hai nghìn không trăm hai mươi sáu.",
  "phonemes": "sˈin tʃˈaː2w hˈaːj ŋˈi2n ...",
  "syllables": 9,
  "frame_cap": 132,
  "token_ids": [159, 325, 149, "..."]
}]}
```

`frame_cap` là số frame tối đa cho phép sinh (12.5 frame/giây), dùng để chặn model đọc lan man.

## 8. Lỗi

Lỗi do server kiểm tra trả JSON dạng OpenAI:

```json
{"error":{"message":"Không tìm thấy giọng `xyz`. Gọi GET /v1/voices để xem danh sách.","type":"invalid_request_error"}}
```

| Status | Khi nào |
| :--- | :--- |
| `400` | `input`/`text` rỗng; không tìm thấy giọng; `response_format` lạ; `speed` ≤ 0; `duration` ngoài 0.3–120 hoặc đi cùng stream/`pcm`; thiếu file mẫu hoặc `name`; `id` sai định dạng; base64 hoặc multipart hỏng; ffmpeg thiếu hoặc lỗi; lỗi trong lúc sinh |
| `401` | Bật API key mà thiếu hoặc sai `Authorization: Bearer` |
| `404` | `GET`/`DELETE /v1/voices/{id}` không tìm thấy |
| `413` | Body JSON vượt 25 MiB ở `/v1/audio/speech`, `/v1/g2p` (**text thường**). Ở hai route clone, file vượt giới hạn trả `400` (`Lỗi đọc tệp mẫu...` hoặc `Tệp âm thanh mẫu bị rỗng.`) |
| `415` | `/v1/audio/speech` hoặc `/v1/g2p` thiếu `Content-Type: application/json` (**text thường**, không phải JSON) |
| `422` | JSON thiếu trường bắt buộc hoặc sai kiểu ở `/v1/audio/speech`, `/v1/g2p` (**text thường**, ví dụ `missing field 'input'`) |
| `500` | Không ghi được file giọng, worker bị gián đoạn, lỗi mã hoá |
| `503` | Engine worker đã dừng (server đang tắt) |

Client nên đọc `error.message` khi body là JSON, và lấy nguyên văn body khi không phải.

## 9. Những điểm dễ vấp

> **Lỗi sập engine với văn bản dài không có dấu câu: đã sửa trên nhánh `feat/speed-control`.**
> Trước đây, một đoạn liền mạch không có dấu câu dài vài chục nghìn ký tự làm `fancy-regex` trong
> `sea-g2p` vượt giới hạn quay lui và panic: request đó trả `500`, mọi request sau trả `503` cho tới khi
> khởi động lại server. Nay đoạn quá 1 000 ký tự được cắt nhỏ trước khi chuẩn hoá (ưu tiên cắt sau dấu
> câu, không cắt giữa thẻ `<en>`/`<math>`). Nếu engine vẫn panic vì lỗi khác, chỉ request đó trả
> `500` "Worker bị gián đoạn.", model được nạp lại ở request sau và server tiếp tục phục vụ.

- **Tạo giọng clone nên luôn gửi `id`.** Nếu bỏ trống, `id` được tạo từ `name` bằng cách **bỏ mọi ký tự
  không phải ASCII**: `"Giọng Thử"` thành `ging-th`. Tên không còn ký tự nào thì thành `voice-xxxxxxxx` ngẫu nhiên.
- **`stream: true` với `mp3`/`opus`/`flac`/`aac` không stream**; server âm thầm trả nguyên file.
- **`response_format: "pcm"` luôn là stream**, nên không dùng được với `duration`.
- **Lỗi giữa lúc stream chỉ thể hiện bằng việc mất kết nối**, status vẫn là `200`.
- **`X-SECS` chỉ có ở `/v1/audio/clone` khi trả nguyên file**; `/v1/audio/speech` không có, kể cả với giọng clone.
- **Request đầu tiên sau khi model được giải phóng sẽ chậm hơn.** Với dịch vụ chạy liên tục, đặt `--idle-timeout 0`.
- **Lần đầu dùng một `speed` mới cho một giọng** tốn thêm khoảng 0.5–1.5 s để chuẩn bị; các lần sau được cache
  (tối đa 16 tổ hợp giọng × tốc độ).
- **`duration` có thể làm request chậm gần gấp đôi**: nếu độ dài lần sinh đầu lệch quá 8% so với yêu cầu,
  server sinh lại ở tốc độ phù hợp rồi mới căn chính xác.

## 10. Ví dụ client

### OpenAI SDK (Python)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="khong-can-neu-tat-auth")
resp = client.audio.speech.create(
    model="tts-1",            # bị bỏ qua
    voice="nova",             # → Ngọc Huyền; hoặc "thien_minh", "Hải Đăng", id giọng clone
    input="Xin chào các bạn.",
    response_format="wav",
    speed=1.1,
    extra_body={"seed": 7, "temperature": 0.65},
)
resp.write_to_file("out.wav")
```

`duration` không có trong SDK; truyền qua `extra_body={"duration": 2.8}`.

### `requests` (Python), kèm đọc header

```python
import requests

r = requests.post(
    "http://127.0.0.1:8080/v1/audio/speech",
    json={"input": "Câu thoại.", "voice": "thien_minh", "seed": 7, "duration": 2.8},
    timeout=120,
)
if r.ok:
    open("line.wav", "wb").write(r.content)
    print(r.headers["X-Audio-Seconds"], r.headers["X-RTF"])
else:
    try:
        print(r.status_code, r.json()["error"]["message"])
    except ValueError:
        print(r.status_code, r.text)
```

### Nghe trực tiếp bằng stream PCM

```bash
curl -sN http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input":"Thử nghe trực tiếp.","voice":"ngoc_huyen","response_format":"pcm"}' \
  | ffplay -f s16le -ar 48000 -ch_layout mono -nodisp -autoexit -
```
