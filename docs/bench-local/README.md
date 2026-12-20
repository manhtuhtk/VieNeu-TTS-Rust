# Benchmark CPU trên laptop Windows: v0.2.1 và v0.2.2

Đo ngày 2026-12-20 bằng hai bản phát hành `vieneu-windows-x86_64.zip` (đã đối chiếu SHA256), không tự build lại.

## Kết luận

- **`q8` nhanh nhất trong các chế độ 48 kHz:** đoạn dài 52 giây audio sinh trong 8,7 giây (RTF 0,165), nhanh hơn v0.2.1 **3,2 lần**.
- **`base` FP32 nhanh hơn 2,5–2,6 lần** khi sinh trọn bài, RAM đỉnh giảm từ khoảng 1,28 GB xuống 0,72 GB. Audio giống v0.2.1 (lệch tối đa 1 LSB).
- **`onnx` nhanh hơn 1,2–1,3 lần.** Đây là chế độ nạp model lâu nhất (khoảng 2 giây) và tốn RAM nhất (khoảng 1,3 GB).
- **`nano` gần như không đổi** giữa hai bản; chênh lệch ở đoạn dài nằm trong độ dao động giữa các lượt. Tốn ít RAM nhất (khoảng 0,4 GB) nhưng chỉ 24 kHz.
- **Stream:** `q8` ra tiếng đầu tiên sau 0,24–0,35 giây, nhanh hoặc gần nhanh nhất ở cả hai văn bản.

## Nghe thử

Giọng *Hải Đăng* cho `base`, `q8`, `onnx`; *Minh Quân* cho `nano` (model này có bộ giọng riêng). Tất cả dùng `--seed 7`.

| Chế độ | Bản | Văn bản ngắn | Đoạn văn dài |
|---|---|---|---|
| base FP32 (Candle) | v0.2.2 | [▶ mp3](audio/ngan_new_base.mp3) | [▶ mp3](audio/dai_new_base.mp3) |
| q8 GGUF (Candle) | v0.2.2 | [▶ mp3](audio/ngan_new_q8.mp3) | [▶ mp3](audio/dai_new_q8.mp3) |
| q8 GGUF (Candle) | v0.2.1 | [▶ mp3](audio/ngan_old_q8.mp3) | [▶ mp3](audio/dai_old_q8.mp3) |
| base FP32 (ONNX) | v0.2.2 | [▶ mp3](audio/ngan_new_onnx.mp3) | [▶ mp3](audio/dai_new_onnx.mp3) |
| nano 24 kHz (ONNX) | v0.2.2 | [▶ mp3](audio/ngan_new_nano.mp3) | [▶ mp3](audio/dai_new_nano.mp3) |

Chỉ `q8` có thêm mẫu v0.2.1, vì các chế độ còn lại cho audio giống nhau giữa hai bản (xem [So audio](#so-audio-giữa-hai-bản)).

## Sinh trọn bài (`speak`)

Trung vị 3 lượt. RTF = thời gian sinh / độ dài audio, thấp hơn là tốt hơn.

### Văn bản ngắn (khoảng 7 giây audio)

| Chế độ | v0.2.1 (ms) | v0.2.2 (ms) | Nhanh hơn | RTF v0.2.2 | Nạp model cũ → mới (ms) | RAM đỉnh cũ → mới (MB) |
|---|---|---|---|---|---|---|
| base | 5.683 | **2.318** | 2,45× | 0,308 | 596 → 195 | 1.276 → 719 |
| q8 | 3.526 | **1.270** | 2,78× | 0,176 | 220 → 165 | 647 → 492 |
| onnx | 3.036 | **2.463** | 1,23× | 0,346 | 2.666 → 2.006 | 1.492 → 1.267 |
| nano | 1.239 | **1.253** | 0,99× | 0,165 | 761 → 735 | 374 → 374 |

### Đoạn văn dài (52–57 giây audio)

| Chế độ | v0.2.1 (ms) | v0.2.2 (ms) | Nhanh hơn | RTF v0.2.2 | Nạp model cũ → mới (ms) | RAM đỉnh cũ → mới (MB) |
|---|---|---|---|---|---|---|
| base | 45.438 | **17.637** | 2,58× | 0,327 | 577 → 199 | 1.292 → 719 |
| q8 | 27.921 | **8.654** | 3,23× | 0,165 | 224 → 168 | 675 → 503 |
| onnx | 31.305 | **23.698** | 1,32× | 0,439 | 2.784 → 2.062 | 1.771 → 1.306 |
| nano | 12.456 | **10.617** | 1,17× (trong mức nhiễu) | 0,187 | 769 → 746 | 400 → 399 |

Khoảng dao động (nhỏ nhất – lớn nhất) của đoạn dài:

| Chế độ | v0.2.1 (ms) | v0.2.2 (ms) |
|---|---|---|
| base | 38.051 – 46.514 | 16.743 – 19.462 |
| q8 | 27.356 – 29.116 | 8.583 – 8.671 |
| onnx | 30.961 – 31.982 | 22.860 – 24.744 |
| nano | 10.619 – 13.096 | 10.535 – 12.441 |

## Phát cuốn chiếu (`stream`)

"Tiếng đầu tiên" tính từ lúc model đã nạp xong, chưa gồm thời gian nạp.

| Văn bản | Chế độ | Tiếng đầu tiên cũ → mới (ms) | Tổng cũ → mới (ms) | Nhanh hơn | RTF v0.2.2 |
|---|---|---|---|---|---|
| Ngắn | base | 595 → **433** | 5.955 → 2.530 | 2,35× | 0,336 |
| Ngắn | q8 | 436 → **353** | 3.702 → 1.560 | 2,37× | 0,217 |
| Ngắn | onnx | 364 → **335** | 3.133 → 2.513 | 1,25× | 0,353 |
| Ngắn | nano | 1.359 → **1.396** | 1.360 → 1.396 | 0,97× | 0,184 |
| Dài | base | 415 → **313** | 49.599 → 17.705 | 2,80× | 0,329 |
| Dài | q8 | 275 → **238** | 29.524 → 9.318 | 3,17× | 0,178 |
| Dài | onnx | 270 → **240** | 32.289 → 23.091 | 1,40× | 0,427 |
| Dài | nano | 656 → **655** | 11.572 → 10.882 | 1,06× (trong mức nhiễu) | 0,191 |

Với văn bản ngắn, `nano` trả cả bài trong một khối, nên tiếng đầu tiên chỉ ra khi đã sinh xong.

## So audio giữa hai bản

So WAV gốc của lượt cuối, cùng `--seed 7`:

| Chế độ | `speak` ngắn và dài | `stream` ngắn | `stream` dài |
|---|---|---|---|
| base | Lệch tối đa 1 LSB | Lệch tối đa 1 LSB | Khác độ dài (53,89 s và 53,96 s) |
| onnx | Lệch tối đa 1 LSB | Lệch tối đa 1 LSB | Lệch tối đa 1 LSB |
| nano | Giống hệt | Giống hệt | Giống hệt |
| q8 | Khác độ dài | Khác độ dài | Khác độ dài |

- `q8` khác độ dài là do v0.2.2 đổi kernel tính Q8, nên cùng seed vẫn ra bài đọc hơi khác. Nên nghe lại hai mẫu `q8` để tự đánh giá.
- `base` chạy `stream` đoạn dài cho độ dài khác nhau **ngay giữa các lượt của cùng một bản**: 53,89 / 54,00 / 54,04 s ở v0.2.1 và 53,89 / 53,96 s ở v0.2.2. `onnx` v0.2.1 cũng gặp (54,02 / 54,13 s). Chưa tìm nguyên nhân.

## Cách đo

| Mục | Giá trị |
|---|---|
| CPU | AMD Ryzen 7 7445HS, 6 nhân / 12 luồng |
| RAM | 15,3 GB |
| Hệ điều hành | Windows 11 Pro 10.0.26200, chế độ nguồn Balanced, cắm sạc lúc bắt đầu đo |
| Thiết bị | Chỉ CPU (`--cpu`), số luồng mặc định |
| Số lượt | 3 lượt mỗi cấu hình, tổng 96 lượt, không lượt nào lỗi |
| Thứ tự | Mỗi lượt là một tiến trình mới, chạy xen kẽ v0.2.1 và v0.2.2, nghỉ 2 giây giữa các lượt |

- Văn bản: [ngan.txt](ngan.txt) (câu mẫu của benchmark CI) và [dai.txt](dai.txt) (4 đoạn).
- Số liệu từng lượt: [raw.csv](raw.csv). Script: [bench.ps1](bench.ps1).
- Mẫu nghe là mp3 96 kbps, chuyển từ WAV của `speak`.

**Giới hạn:** máy dùng hằng ngày nên có ứng dụng khác chạy nền. Báo cáo chưa chấm chất lượng giọng, chưa đo GPU (zip Windows không kèm Candle CUDA). Model `enhanced` và các mẫu WAV theo chuẩn Studio nằm ở [báo cáo v0.2.2, phần 5](../BENCHMARK-v0.2.2.md).
