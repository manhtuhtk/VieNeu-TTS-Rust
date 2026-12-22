# Triển khai VieNeu-TTS server lên Mac (Apple Silicon)

Gói chạy được trên mọi máy Mac chip M1 trở lên, macOS 14 trở lên. Máy đích không cần cài Rust.

## 1. Đóng gói (trên máy dev)

```bash
deploy/macos/package.sh                      # mặc định gói cả enhanced, q8, base (~2.1 GB)
deploy/macos/package.sh --models enhanced    # chỉ gói enhanced (gọn hơn)
```

- Kết quả là file `dist/vieneu-server-<phiên bản>-macos-arm64.tar.gz`.
- Trước khi nén, script đọc thử một câu với từng model, chỉ dùng file trong gói. Nếu gói thiếu file, script dừng và báo lỗi.

## 2. Cài trên Mac mini

```bash
scp dist/vieneu-server-*-macos-arm64.tar.gz user@macmini:~
ssh user@macmini
tar -xzf vieneu-server-*-macos-arm64.tar.gz
cd vieneu-server-*-macos-arm64
sudo ./install-service.sh --model enhanced --port 8080
```

Script sẽ:
- Chép gói vào `/opt/vieneu-server`.
- Tạo LaunchDaemon `vn.vieneu.server`: dịch vụ chạy ngay khi bật máy, không cần đăng nhập, và tự chạy lại khi tiến trình chết.
- Cấu hình xoay vòng log.
- Chờ đến khi `/health` trả lời được.

Nếu không truyền `--api-key`, script tạo một key ngẫu nhiên và in ra màn hình. Hãy lưu key này lại.

| Tham số | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `--model` | `enhanced` | `enhanced`, `q8` hoặc `base` (phải có trong gói) |
| `--host` | `0.0.0.0` | `127.0.0.1` nếu chỉ phục vụ nội bộ máy / reverse proxy |
| `--port` | `8080` | Cổng HTTP |
| `--api-key` | tự tạo | Bearer token cho mọi route trừ `/health` |
| `--threads` | số nhân hiệu năng (tối đa 8) | Số luồng tính toán |
| `--user` | user đã gõ `sudo` | User chạy dịch vụ (không dùng root) |
| `--prefix` | `/opt/vieneu-server` | Thư mục cài đặt |

Backend luôn là Candle CPU (`--backend candle --cpu`), là cấu hình nhanh nhất đo được trên Apple Silicon. Model được giữ sẵn trong RAM (`--idle-timeout 0`).

## 3. Vận hành

```bash
curl http://<ip>:8080/health                               # kiểm tra
tail -f /opt/vieneu-server/logs/server.log                 # log
sudo launchctl kickstart -k system/vn.vieneu.server        # khởi động lại
sudo launchctl print system/vn.vieneu.server | head -30    # trạng thái
sudo pmset -a sleep 0 disksleep 0 autorestart 1            # không ngủ, tự bật lại sau mất điện
```

- **Cập nhật bản mới:** giải nén gói mới rồi chạy lại `sudo ./install-service.sh` với cùng tham số. API key cũ được giữ nếu không truyền key mới. Giọng clone trong `/opt/vieneu-server/voices` không bị xoá.
- **Gỡ dịch vụ:** `sudo ./uninstall-service.sh`, file vẫn được giữ lại. Thêm `--purge` để xoá luôn `/opt/vieneu-server`.
- **mp3/opus/flac/aac:** cần ffmpeg (`brew install ffmpeg`). Nếu không có ffmpeg thì chỉ trả được `wav` và `pcm`.

## 4. Lưu ý

- Mỗi tiến trình xử lý **một request một lúc**; các request khác phải xếp hàng chờ. Muốn chạy song song thì cài thêm tiến trình ở cổng khác (đổi `LABEL` và `--port`), mỗi tiến trình tốn khoảng 0.8 GB RAM. Sau đó đặt Caddy hoặc nginx phía trước để chia tải.
- Nếu mở ra ngoài mạng LAN, nên đặt sau reverse proxy có HTTPS.
- Đặc tả API: `docs/API.md` trong repo.
