# Benchmark & audio mẫu

Tự sinh bởi workflow **Benchmark** (commit `69fb50b` · [log chạy](https://github.com/vuisme/VieNeu-TTS-Rust/actions/runs/50613154714)). Nghe trực tiếp trên trang: https://vuisme.github.io/VieNeu-TTS-Rust/bench/

Câu đọc (giọng *Hải Đăng*, `--seed 7`): “Hôm nay trời Hà Nội se lạnh, nhiệt độ khoảng mười tám độ. Người dân đổ ra đường đi làm từ sáng sớm, các quán phở ven đường đông khách hơn mọi ngày.”

## Tóm tắt: thời gian sinh giọng (ms, trung vị, thấp hơn là tốt hơn)

| Nền tảng | Python FP32 | base FP32 cũ → **mới** | q8 cũ → **mới** | ONNX cũ → **mới** |
|---|---|---|---|---|
| linux-x64 | 4,535 | 9,504 → **3,611** | 7,683 → **3,620** | 4,470 → **3,381** |
| windows-x64 | 4,464 | 9,673 → **4,129** | 5,817 → **2,712** | 4,953 → **4,163** |
| linux-arm64 | 3,716 | 5,896 → **2,248** | 3,498 → **2,002** | 2,734 → **2,100** |
| macos-arm64 | 4,804 | 8,580 → **4,110** | 6,918 → **2,579** | 4,868 → **3,579** |

## Thời gian nạp model (ms, trung vị)

Python tính cả `import vieneu` và lần nạp đầu tiên trong một tiến trình (1 mẫu); Rust là thời gian nạp model do CLI in ra (`load=`), trung vị 3 lượt.

| Nền tảng | Python FP32 | base FP32 cũ → **mới** | q8 cũ → **mới** | ONNX cũ → **mới** |
|---|---|---|---|---|
| linux-x64 | 6,326 | 1,258 → **638** | 525 → **435** | 2,512 → **2,504** |
| windows-x64 | 60,806 | 1,077 → **421** | 404 → **332** | 3,997 → **3,998** |
| linux-arm64 | 12,291 | 653 → **280** | 256 → **186** | 1,695 → **1,691** |
| macos-arm64 | 17,298 | 778 → **782** | 493 → **273** | 2,973 → **2,516** |

## linux-x64

`AMD EPYC 7763 64-Core Processor` · 4 luồng / 2 nhân · RAM 15.6 GB

| Bản | Sinh giọng (ms) | RTF | Nạp model (ms) | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 4,535 | 0.637 | 6,326 | 1,569 | [▶ mp3](linux-x64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 9,504 | 1.264 | 1,258 | 1,294 | [▶ mp3](linux-x64/old_base.mp3) |
| **mới** · base FP32 | 3,611 | 0.480 | 638 | 708 | [▶ mp3](linux-x64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 7,683 | 1.079 | 525 | 543 | [▶ mp3](linux-x64/old_q8.mp3) |
| **mới** · q8 GGUF | 3,620 | 0.503 | 435 | 395 | [▶ mp3](linux-x64/new_q8.mp3) |
| v0.2.1 · base ONNX | 4,470 | 0.621 | 2,512 | 1,498 | [▶ mp3](linux-x64/old_onnx.mp3) |
| **mới** · base ONNX | 3,381 | 0.470 | 2,504 | 1,316 | [▶ mp3](linux-x64/new_onnx.mp3) |
| mới · base · 4 luồng (SMT) | 3,646 | 0.485 | 665 | 708 |  |
| mới · q8 · 4 luồng (SMT) | 3,637 | 0.505 | 460 | 396 |  |

Ghim 1 core (kịch bản issue #2): q8 42,970 → **7,507** ms · base 11,388 → **6,195** ms · onnx 5,512 → **4,564** ms

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (341760 vs 345600) · onnx: cùng độ dài, lệch tối đa 1 LSB

## windows-x64

`INTEL(R) XEON(R) PLATINUM 8573C` · 4 luồng / 2 nhân · RAM 16.0 GB

| Bản | Sinh giọng (ms) | RTF | Nạp model (ms) | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 4,464 | 0.607 | 60,806 | 1,465 | [▶ mp3](windows-x64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 9,673 | 1.286 | 1,077 | 1,271 | [▶ mp3](windows-x64/old_base.mp3) |
| **mới** · base FP32 | 4,129 | 0.549 | 421 | 690 | [▶ mp3](windows-x64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 5,817 | 0.799 | 404 | 639 | [▶ mp3](windows-x64/old_q8.mp3) |
| **mới** · q8 GGUF | 2,712 | 0.377 | 332 | 487 | [▶ mp3](windows-x64/new_q8.mp3) |
| v0.2.1 · base ONNX | 4,953 | 0.696 | 3,997 | 1,486 | [▶ mp3](windows-x64/old_onnx.mp3) |
| **mới** · base ONNX | 4,163 | 0.585 | 3,998 | 1,315 | [▶ mp3](windows-x64/new_onnx.mp3) |
| mới · base · 4 luồng (SMT) | 4,789 | 0.637 | 431 | 689 |  |
| mới · q8 · 4 luồng (SMT) | 4,160 | 0.578 | 342 | 486 |  |

Ghim 1 core (kịch bản issue #2): q8 104,280 → **4,638** ms · base 17,500 → **7,263** ms · onnx 8,683 → **5,911** ms

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (349440 vs 345600) · onnx: cùng độ dài, lệch tối đa 1 LSB

## linux-arm64

`Neoverse-V3` · 4 luồng / 4 nhân · RAM 15.6 GB

| Bản | Sinh giọng (ms) | RTF | Nạp model (ms) | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 3,716 | 0.499 | 12,291 | 1,532 | [▶ mp3](linux-arm64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 5,896 | 0.784 | 653 | 1,273 | [▶ mp3](linux-arm64/old_base.mp3) |
| **mới** · base FP32 | 2,248 | 0.299 | 280 | 711 | [▶ mp3](linux-arm64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 3,498 | 0.470 | 256 | 676 | [▶ mp3](linux-arm64/old_q8.mp3) |
| **mới** · q8 GGUF | 2,002 | 0.288 | 186 | 505 | [▶ mp3](linux-arm64/new_q8.mp3) |
| v0.2.1 · base ONNX | 2,734 | 0.384 | 1,695 | 1,487 | [▶ mp3](linux-arm64/old_onnx.mp3) |
| **mới** · base ONNX | 2,100 | 0.295 | 1,691 | 1,314 | [▶ mp3](linux-arm64/new_onnx.mp3) |

Ghim 1 core (kịch bản issue #2): q8 5,313 → **5,393** ms · base 8,236 → **6,713** ms · onnx 5,621 → **5,026** ms

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (357120 vs 334080) · onnx: cùng độ dài, lệch tối đa 1 LSB

## macos-arm64 (release features metal,accelerate)

`Apple M1 (Virtual)` · 3 luồng / 3 nhân · RAM 7.0 GB · Rust chạy `--cpu`

| Bản | Sinh giọng (ms) | RTF | Nạp model (ms) | RAM đỉnh (MB) | Audio |
|---|---|---|---|---|---|
| Python vieneu 3.8.7 · FP32 (ONNX) | 4,804 | 0.667 | 17,298 | 1,525 | [▶ mp3](macos-arm64/python_fp32.mp3) |
| v0.2.1 · base FP32 | 8,580 | 1.141 | 778 | 1,688 | [▶ mp3](macos-arm64/old_base.mp3) |
| **mới** · base FP32 | 4,110 | 0.547 | 782 | 997 | [▶ mp3](macos-arm64/new_base.mp3) |
| v0.2.1 · q8 GGUF | 6,918 | 0.940 | 493 | 942 | [▶ mp3](macos-arm64/old_q8.mp3) |
| **mới** · q8 GGUF | 2,579 | 0.366 | 273 | 716 | [▶ mp3](macos-arm64/new_q8.mp3) |
| v0.2.1 · base ONNX | 4,868 | 0.676 | 2,973 | 1,517 | [▶ mp3](macos-arm64/old_onnx.mp3) |
| **mới** · base ONNX | 3,579 | 0.497 | 2,516 | 1,357 | [▶ mp3](macos-arm64/new_onnx.mp3) |

So output cũ/mới: base: cùng độ dài, lệch tối đa 1 LSB · q8: độ dài khác (353280 vs 337920) · onnx: cùng độ dài, lệch tối đa 1 LSB

> Cũ/mới khác nhau vài mẫu là bình thường: kernel mới cộng FP32 theo thứ tự khác, với q8 có thể làm lệch một lần lấy mẫu token nên độ dài audio khác chút.
