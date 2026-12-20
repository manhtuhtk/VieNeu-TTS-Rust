# Benchmark & audio mẫu

Tự sinh bởi workflow **Benchmark** (commit `a8df947` · [log chạy](https://github.com/vuisme/VieNeu-TTS-Rust/actions/runs/50605225101)). Nghe trực tiếp trên trang: https://vuisme.github.io/VieNeu-TTS-Rust/bench/

Câu đọc (giọng *Hải Đăng*, `--seed 7`): “Hôm nay trời Hà Nội se lạnh, nhiệt độ khoảng mười tám độ. Người dân đổ ra đường đi làm từ sáng sớm, các quán phở ven đường đông khách hơn mọi ngày.”

## Tóm tắt: thời gian sinh giọng (ms, trung vị, thấp hơn là tốt hơn)

| Nền tảng | Python FP32 | base FP32 cũ → **mới** | q8 cũ → **mới** | ONNX cũ → **mới** |
|---|---|---|---|---|
| linux-x64 | 4,362 | 9,311 → **3,524** | 7,931 → **3,520** | 4,370 → **3,317** |
| windows-x64 | 3,370 | 6,476 → **3,122** | 4,312 → **1,979** | 4,148 → **3,169** |
| linux-arm64 | 4,886 | 7,217 → **2,674** | 3,978 → **2,270** | 3,285 → **2,756** |
| macos-arm64 | 4,306 | 6,882 → **3,162** | 4,693 → **2,752** | 4,300 → **2,596** |

## Thời gian nạp model (ms, trung vị)

Python tính cả `import vieneu` và lần nạp đầu tiên trong một tiến trình (1 mẫu); Rust là thời gian nạp model do CLI in ra (`load=`), trung vị 3 lượt.

| Nền tảng | Python FP32 | base FP32 cũ → **mới** | q8 cũ → **mới** | ONNX cũ → **mới** |
|---|---|---|---|---|
| linux-x64 | 9,074 | 1,273 → **638** | 528 → **433** | 2,488 → **2,476** |
| windows-x64 | 20,415 | 611 → **228** | 284 → **230** | 3,291 → **3,273** |
| linux-arm64 | 12,776 | 805 → **378** | 313 → **248** | 2,585 → **2,531** |
| macos-arm64 | 14,059 | 820 → **280** | 442 → **400** | 2,016 → **2,013** |

## linux-x64

`AMD EPYC 7763 64-Core Processor` · 4 luồng / 2 nhân · RAM 15.6 GB

| Bản | Sinh giọng (ms) | RTF | Nạp model (ms) | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 4,362 | 0.613 | 9,074 | 1,571 | [▶ mp3](linux-x64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 9,311 | 1.238 | 1,273 | 1,294 | [▶ mp3](linux-x64/old_base.mp3) |
| **mới** · base FP32 | 3,524 | 0.469 | 638 | 707 | [▶ mp3](linux-x64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 7,931 | 1.114 | 528 | 542 | [▶ mp3](linux-x64/old_q8.mp3) |
| **mới** · q8 GGUF | 3,520 | 0.489 | 433 | 396 | [▶ mp3](linux-x64/new_q8.mp3) |
| v0.2.1 · base ONNX | 4,370 | 0.607 | 2,488 | 1,497 | [▶ mp3](linux-x64/old_onnx.mp3) |
| **mới** · base ONNX | 3,317 | 0.461 | 2,476 | 1,316 | [▶ mp3](linux-x64/new_onnx.mp3) |
| mới · base · 4 luồng (SMT) | 3,507 | 0.466 | 646 | 708 |  |
| mới · q8 · 4 luồng (SMT) | 3,484 | 0.484 | 442 | 395 |  |

Ghim 1 core (kịch bản issue #2): q8 42,960 → **7,375** ms · base 11,016 → **6,132** ms · onnx 5,457 → **4,491** ms

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (341760 vs 345600) · onnx: cùng độ dài, lệch tối đa 1 LSB

## windows-x64

`AMD EPYC 9V74 80-Core Processor` · 4 luồng / 2 nhân · RAM 16.0 GB

| Bản | Sinh giọng (ms) | RTF | Nạp model (ms) | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 3,370 | 0.468 | 20,415 | 1,468 | [▶ mp3](windows-x64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 6,476 | 0.861 | 611 | 1,262 | [▶ mp3](windows-x64/old_base.mp3) |
| **mới** · base FP32 | 3,122 | 0.415 | 228 | 687 | [▶ mp3](windows-x64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 4,312 | 0.592 | 284 | 632 | [▶ mp3](windows-x64/old_q8.mp3) |
| **mới** · q8 GGUF | 1,979 | 0.275 | 230 | 481 | [▶ mp3](windows-x64/new_q8.mp3) |
| v0.2.1 · base ONNX | 4,148 | 0.583 | 3,291 | 1,487 | [▶ mp3](windows-x64/old_onnx.mp3) |
| **mới** · base ONNX | 3,169 | 0.445 | 3,273 | 1,315 | [▶ mp3](windows-x64/new_onnx.mp3) |
| mới · base · 4 luồng (SMT) | 3,131 | 0.416 | 230 | 689 |  |
| mới · q8 · 4 luồng (SMT) | 1,987 | 0.276 | 219 | 483 |  |

Ghim 1 core (kịch bản issue #2): q8 110,459 → **2,861** ms · base 14,493 → **4,547** ms · onnx 6,635 → **4,126** ms

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (349440 vs 345600) · onnx: cùng độ dài, lệch tối đa 1 LSB

## linux-arm64

`Neoverse-N2` · 4 luồng / 4 nhân · RAM 15.6 GB

| Bản | Sinh giọng (ms) | RTF | Nạp model (ms) | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 4,886 | 0.662 | 12,776 | 1,532 | [▶ mp3](linux-arm64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 7,217 | 0.960 | 805 | 1,297 | [▶ mp3](linux-arm64/old_base.mp3) |
| **mới** · base FP32 | 2,674 | 0.356 | 378 | 711 | [▶ mp3](linux-arm64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 3,978 | 0.535 | 313 | 676 | [▶ mp3](linux-arm64/old_q8.mp3) |
| **mới** · q8 GGUF | 2,270 | 0.326 | 248 | 503 | [▶ mp3](linux-arm64/new_q8.mp3) |
| v0.2.1 · base ONNX | 3,285 | 0.461 | 2,585 | 1,487 | [▶ mp3](linux-arm64/old_onnx.mp3) |
| **mới** · base ONNX | 2,756 | 0.387 | 2,531 | 1,314 | [▶ mp3](linux-arm64/new_onnx.mp3) |

Ghim 1 core (kịch bản issue #2): q8 5,806 → **5,847** ms · base 9,360 → **7,483** ms · onnx 6,408 → **5,747** ms

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (357120 vs 334080) · onnx: cùng độ dài, lệch tối đa 1 LSB

## macos-arm64 (release features metal,accelerate)

`Apple M1 (Virtual)` · 3 luồng / 3 nhân · RAM 7.0 GB · Rust chạy `--cpu`

| Bản | Sinh giọng (ms) | RTF | Nạp model (ms) | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 4,306 | 0.573 | 14,059 | 1,544 | [▶ mp3](macos-arm64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 6,882 | 0.915 | 820 | 1,688 | [▶ mp3](macos-arm64/old_base.mp3) |
| **mới** · base FP32 | 3,162 | 0.420 | 280 | 997 | [▶ mp3](macos-arm64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 4,693 | 0.638 | 442 | 987 | [▶ mp3](macos-arm64/old_q8.mp3) |
| **mới** · q8 GGUF | 2,752 | 0.391 | 400 | 716 | [▶ mp3](macos-arm64/new_q8.mp3) |
| v0.2.1 · base ONNX | 4,300 | 0.597 | 2,016 | 1,517 | [▶ mp3](macos-arm64/old_onnx.mp3) |
| **mới** · base ONNX | 2,596 | 0.361 | 2,013 | 1,357 | [▶ mp3](macos-arm64/new_onnx.mp3) |

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (353280 vs 337920) · onnx: cùng độ dài, lệch tối đa 1 LSB

> Cũ/mới khác nhau vài mẫu là bình thường: kernel mới cộng FP32 theo thứ tự khác, với q8 có thể làm lệch một lần lấy mẫu token nên độ dài audio khác chút.
