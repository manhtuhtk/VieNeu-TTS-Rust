#!/usr/bin/env bash
# Cài VieNeu-TTS server thành dịch vụ hệ thống (LaunchDaemon) trên macOS.
# Chạy từ thư mục gói đã giải nén:
#
#   sudo ./install-service.sh [--model enhanced] [--port 8080] [--host 0.0.0.0]
#                             [--api-key KEY] [--threads N] [--user TÊN]
#                             [--prefix /opt/vieneu-server]
#
# Dịch vụ chạy ngay khi bật máy (không cần đăng nhập) và tự chạy lại nếu tiến
# trình chết. Chạy lại script này để cập nhật bản mới hoặc đổi tham số; các
# giọng clone đã lưu trong voices/ được giữ nguyên.
set -euo pipefail

LABEL="vn.vieneu.server"
PLIST="/Library/LaunchDaemons/$LABEL.plist"
SRC="$(cd "$(dirname "$0")" && pwd)"

PREFIX="/opt/vieneu-server"
MODEL="enhanced"
HOST="0.0.0.0"
PORT="8080"
API_KEY="${VIENEU_API_KEY:-}"
THREADS=""
RUN_USER="${SUDO_USER:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --user) RUN_USER="$2"; shift 2 ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) echo "Tham số không hỗ trợ: $1" >&2; exit 2 ;;
  esac
done

[[ $EUID -eq 0 ]] || { echo "Cần chạy bằng sudo: sudo $0 $*" >&2; exit 1; }
[[ "$(uname -m)" == "arm64" ]] || { echo "Gói này chỉ dành cho Mac Apple Silicon." >&2; exit 1; }
[[ -n "$RUN_USER" && "$RUN_USER" != "root" ]] \
  || { echo "Chọn user chạy dịch vụ bằng --user <tên> (không dùng root)." >&2; exit 1; }
id "$RUN_USER" >/dev/null 2>&1 || { echo "Không có user '$RUN_USER'." >&2; exit 1; }
[[ -x "$SRC/vieneu" && -d "$SRC/models" ]] \
  || { echo "Chạy script này từ thư mục gói đã giải nén (có vieneu và models/)." >&2; exit 1; }

PLIST_EXISTED=0
[[ -f "$PLIST" ]] && PLIST_EXISTED=1
if [[ -z "$API_KEY" && $PLIST_EXISTED -eq 1 ]]; then
  # Cập nhật bản mới: giữ API key cũ nếu không truyền key mới.
  API_KEY="$(/usr/libexec/PlistBuddy -c 'Print :EnvironmentVariables:VIENEU_API_KEY' "$PLIST" 2>/dev/null || true)"
fi
GENERATED_KEY=0
if [[ -z "$API_KEY" ]]; then
  API_KEY="$(openssl rand -hex 24)"
  GENERATED_KEY=1
fi

echo "==> Dừng dịch vụ cũ (nếu có)"
launchctl bootout "system/$LABEL" 2>/dev/null || true

echo "==> Chép gói vào $PREFIX"
mkdir -p "$PREFIX/voices" "$PREFIX/logs"
if [[ "$SRC" != "$PREFIX" ]]; then
  # --delete để bỏ file cũ của bản trước, nhưng không đụng tới giọng clone và log.
  rsync -a --delete --exclude 'voices/' --exclude 'logs/' "$SRC/" "$PREFIX/"
  if compgen -G "$SRC/voices/*.json" >/dev/null; then
    cp -n "$SRC"/voices/*.json "$PREFIX/voices/" || true
  fi
fi
chown -R "$RUN_USER":staff "$PREFIX"
xattr -dr com.apple.quarantine "$PREFIX" 2>/dev/null || true

FFMPEG=""
for c in /opt/homebrew/bin/ffmpeg /usr/local/bin/ffmpeg; do
  [[ -x "$c" ]] && { FFMPEG="$c"; break; }
done

echo "==> Ghi $PLIST"
ARGS=(serve --model "$MODEL" --backend candle --cpu --idle-timeout 0 --host "$HOST" --port "$PORT")
[[ -n "$THREADS" ]] && ARGS+=(--threads "$THREADS")
{
  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PREFIX/vieneu</string>
EOF
  for a in "${ARGS[@]}"; do printf '    <string>%s</string>\n' "$a"; done
  cat <<EOF
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>VIENEU_HOME</key><string>$PREFIX</string>
    <key>VIENEU_API_KEY</key><string>$API_KEY</string>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
  </dict>
  <key>UserName</key><string>$RUN_USER</string>
  <key>WorkingDirectory</key><string>$PREFIX</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>$PREFIX/logs/server.log</string>
  <key>StandardErrorPath</key><string>$PREFIX/logs/server.log</string>
</dict>
</plist>
EOF
} > "$PLIST"
# Plist chứa API key: chỉ root đọc được (launchd chạy bằng root nên vẫn nạp được).
chown root:wheel "$PLIST"
chmod 600 "$PLIST"
plutil -lint "$PLIST" >/dev/null

echo "==> Xoay vòng log (newsyslog: giữ 5 bản, mỗi bản tối đa 20 MB)"
cat > /etc/newsyslog.d/vieneu-server.conf <<EOF
# logfilename                         [owner:group]   mode count size(KB) when flags
$PREFIX/logs/server.log   $RUN_USER:staff 644  5     20480    *    NJ
EOF

echo "==> Khởi động dịch vụ"
launchctl bootstrap system "$PLIST"
launchctl enable "system/$LABEL"

URL="http://127.0.0.1:$PORT/health"
for _ in $(seq 1 60); do
  curl -sf "$URL" >/dev/null 2>&1 && break
  sleep 1
done
if ! curl -sf "$URL" >/dev/null 2>&1; then
  echo "Dịch vụ chưa trả lời sau 60 giây. Xem log: tail -50 $PREFIX/logs/server.log" >&2
  exit 1
fi

IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo '<ip-mac-mini>')"
echo
echo "Dịch vụ đã chạy: model=$MODEL, lắng nghe $HOST:$PORT, user=$RUN_USER"
echo "  Health : curl http://$IP:$PORT/health"
if [[ $GENERATED_KEY -eq 1 ]]; then
  echo "  API key (tạo ngẫu nhiên, hãy lưu lại): $API_KEY"
else
  echo "  API key: giữ như đã cấu hình (xem bằng: sudo /usr/libexec/PlistBuddy -c 'Print :EnvironmentVariables:VIENEU_API_KEY' $PLIST)"
fi
echo "  Log    : tail -f $PREFIX/logs/server.log"
[[ -z "$FFMPEG" ]] && echo "  Lưu ý  : chưa có ffmpeg, chỉ trả được wav/pcm. Cần mp3/opus thì: brew install ffmpeg"
echo
echo "Nên tắt chế độ ngủ để máy phục vụ liên tục:"
echo "  sudo pmset -a sleep 0 disksleep 0 autorestart 1"
