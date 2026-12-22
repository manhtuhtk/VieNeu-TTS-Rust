#!/usr/bin/env bash
# Gỡ dịch vụ VieNeu-TTS (LaunchDaemon).
#
#   sudo ./uninstall-service.sh            # dừng và gỡ dịch vụ, giữ nguyên file
#   sudo ./uninstall-service.sh --purge    # xoá luôn /opt/vieneu-server (cả giọng clone)
set -euo pipefail

LABEL="vn.vieneu.server"
PLIST="/Library/LaunchDaemons/$LABEL.plist"
PREFIX="/opt/vieneu-server"
PURGE=0
[[ "${1:-}" == "--purge" ]] && PURGE=1
[[ $EUID -eq 0 ]] || { echo "Cần chạy bằng sudo." >&2; exit 1; }

launchctl bootout "system/$LABEL" 2>/dev/null || true
rm -f "$PLIST" /etc/newsyslog.d/vieneu-server.conf
echo "Đã gỡ dịch vụ $LABEL."

if [[ $PURGE -eq 1 ]]; then
  rm -rf "$PREFIX"
  echo "Đã xoá $PREFIX."
else
  echo "File vẫn còn ở $PREFIX (thêm --purge để xoá)."
fi
