# Benchmark & audio mẫu

Tự sinh bởi workflow **Benchmark** (commit `e7cb72a` · [log chạy](https://github.com/vuisme/VieNeu-TTS-Rust/actions/runs/50603583532)). Nghe trực tiếp trên trang: https://vuisme.github.io/VieNeu-TTS-Rust/bench/

Câu đọc (giọng *Hải Đăng*, `--seed 7`): “Hôm nay trời Hà Nội se lạnh, nhiệt độ khoảng mười tám độ. Người dân đổ ra đường đi làm từ sáng sớm, các quán phở ven đường đông khách hơn mọi ngày.”

## Tóm tắt: thời gian sinh giọng (ms, trung vị, thấp hơn là tốt hơn)

| Nền tảng | Python FP32 | base FP32 cũ → **mới** | q8 cũ → **mới** | ONNX cũ → **mới** |
|---|---|---|---|---|
| linux-x64 | 5,456 | 9,740 → **3,775** | 4,838 → **2,519** | 4,341 → **3,688** |
| windows-x64 | 3,915 | 8,772 → **4,640** | 9,577 → **5,320** | 5,075 → **3,679** |
| linux-arm64 | 3,935 | 6,359 → **2,418** | 3,645 → **2,080** | 2,837 → **2,169** |
| macos-arm64 | 4,557 | 9,982 → **6,222** | 6,535 → **3,095** | 5,061 → **3,530** |

## linux-x64

`INTEL(R) XEON(R) PLATINUM 8573C` · 4 luồng / 2 nhân · RAM 15.6 GB

| Bản | Sinh giọng (ms) | RTF | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 5,456 | 0.766 | 1,568 | [▶ mp3](linux-x64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 9,740 | 1.295 | 1,294 | [▶ mp3](linux-x64/old_base.mp3) |
| **mới** · base FP32 | 3,775 | 0.502 | 708 | [▶ mp3](linux-x64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 4,838 | 0.665 | 666 | [▶ mp3](linux-x64/old_q8.mp3) |
| **mới** · q8 GGUF | 2,519 | 0.350 | 505 | [▶ mp3](linux-x64/new_q8.mp3) |
| v0.2.1 · base ONNX | 4,341 | 0.610 | 1,489 | [▶ mp3](linux-x64/old_onnx.mp3) |
| **mới** · base ONNX | 3,688 | 0.518 | 1,316 | [▶ mp3](linux-x64/new_onnx.mp3) |
| mới · base · 4 luồng (SMT) | 3,733 | 0.496 | 708 |  |
| mới · q8 · 4 luồng (SMT) | 2,281 | 0.317 | 505 |  |

Ghim 1 core (kịch bản issue #2): q8 26,557 → **4,136** ms · base 11,446 → **6,725** ms · onnx 6,000 → **5,286** ms

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (349440 vs 345600) · onnx: cùng độ dài, lệch tối đa 1 LSB

## windows-x64

`AMD EPYC 7763 64-Core Processor` · 4 luồng / 2 nhân · RAM 16.0 GB

| Bản | Sinh giọng (ms) | RTF | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 3,915 | 0.532 | 1,462 | [▶ mp3](windows-x64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 8,772 | 1.166 | 1,269 | [▶ mp3](windows-x64/old_base.mp3) |
| **mới** · base FP32 | 4,640 | 0.617 | 689 | [▶ mp3](windows-x64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 9,577 | 1.345 | 520 | [▶ mp3](windows-x64/old_q8.mp3) |
| **mới** · q8 GGUF | 5,320 | 0.739 | 396 | [▶ mp3](windows-x64/new_q8.mp3) |
| v0.2.1 · base ONNX | 5,075 | 0.705 | 1,495 | [▶ mp3](windows-x64/old_onnx.mp3) |
| **mới** · base ONNX | 3,679 | 0.511 | 1,316 | [▶ mp3](windows-x64/new_onnx.mp3) |
| mới · base · 4 luồng (SMT) | 3,691 | 0.491 | 689 |  |
| mới · q8 · 4 luồng (SMT) | 3,649 | 0.507 | 410 |  |

Ghim 1 core (kịch bản issue #2): q8 111,814 → **7,281** ms · base 16,318 → **6,620** ms · onnx 7,821 → **4,756** ms

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (341760 vs 345600) · onnx: cùng độ dài, lệch tối đa 1 LSB

## linux-arm64

`Neoverse-V3` · 4 luồng / 4 nhân · RAM 15.6 GB

| Bản | Sinh giọng (ms) | RTF | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 3,935 | 0.546 | 1,534 | [▶ mp3](linux-arm64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 6,359 | 0.846 | 1,293 | [▶ mp3](linux-arm64/old_base.mp3) |
| **mới** · base FP32 | 2,418 | 0.322 | 714 | [▶ mp3](linux-arm64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 3,645 | 0.490 | 674 | [▶ mp3](linux-arm64/old_q8.mp3) |
| **mới** · q8 GGUF | 2,080 | 0.299 | 508 | [▶ mp3](linux-arm64/new_q8.mp3) |
| v0.2.1 · base ONNX | 2,837 | 0.398 | 1,487 | [▶ mp3](linux-arm64/old_onnx.mp3) |
| **mới** · base ONNX | 2,169 | 0.305 | 1,314 | [▶ mp3](linux-arm64/new_onnx.mp3) |

Ghim 1 core (kịch bản issue #2): q8 5,563 → **5,740** ms · base 8,903 → **7,460** ms · onnx 5,922 → **5,222** ms

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (357120 vs 334080) · onnx: cùng độ dài, lệch tối đa 1 LSB

## macos-arm64 (release features metal,accelerate)

`Apple M1 (Virtual)` · 3 luồng / 3 nhân · RAM 7.0 GB · Rust chạy `--cpu`

| Bản | Sinh giọng (ms) | RTF | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 4,557 | 0.640 | 1,543 | [▶ mp3](macos-arm64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 9,982 | 1.327 | 1,688 | [▶ mp3](macos-arm64/old_base.mp3) |
| **mới** · base FP32 | 6,222 | 0.827 | 997 | [▶ mp3](macos-arm64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 6,535 | 0.888 | 987 | [▶ mp3](macos-arm64/old_q8.mp3) |
| **mới** · q8 GGUF | 3,095 | 0.440 | 716 | [▶ mp3](macos-arm64/new_q8.mp3) |
| v0.2.1 · base ONNX | 5,061 | 0.703 | 1,517 | [▶ mp3](macos-arm64/old_onnx.mp3) |
| **mới** · base ONNX | 3,530 | 0.490 | 1,356 | [▶ mp3](macos-arm64/new_onnx.mp3) |

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (353280 vs 337920) · onnx: cùng độ dài, lệch tối đa 1 LSB

> Cũ/mới khác nhau vài mẫu là bình thường: kernel mới cộng FP32 theo thứ tự khác, với q8 có thể làm lệch một lần lấy mẫu token nên độ dài audio khác chút.
