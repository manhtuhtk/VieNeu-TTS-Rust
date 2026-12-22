#!/usr/bin/env bash
# Đóng gói VieNeu-TTS server để mang sang một máy Mac Apple Silicon khác.
#
#   deploy/macos/package.sh [--models "enhanced q8 base"] [--no-build]
#
# Kết quả: dist/vieneu-server-<phiên bản>-macos-arm64.tar.gz, gồm binary,
# models/, runtime/ (ONNX Runtime, cần cho clone giọng và khử nhiễu), voices/
# và các script cài đặt dịch vụ. Chạy từ bất kỳ đâu trong repo.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODELS="enhanced q8 base"
BUILD=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models) MODELS="$2"; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    -h|--help) sed -n 2,9p "$0"; exit 0 ;;
    *) echo "Tham số không hỗ trợ: $1" >&2; exit 2 ;;
  esac
done

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] \
  || { echo "Chỉ đóng gói được trên Mac Apple Silicon." >&2; exit 1; }

cd "$ROOT"
if [[ $BUILD -eq 1 ]]; then
  echo "==> Build bản release (metal + accelerate)"
  cargo build --release --bin vieneu --features metal,accelerate
fi
BIN="$ROOT/target/release/vieneu"
[[ -x "$BIN" ]] || { echo "Không thấy $BIN; bỏ --no-build để build." >&2; exit 1; }

VERSION="$(git describe --tags --always --dirty 2>/dev/null || echo dev)"
NAME="vieneu-server-${VERSION}-macos-arm64"
STAGE="$ROOT/dist/$NAME"
rm -rf "$STAGE" "$ROOT/dist/$NAME.tar.gz"
mkdir -p "$STAGE/voices" "$STAGE/logs"

echo "==> Chép binary, runtime và giọng clone"
cp "$BIN" "$STAGE/"
rsync -a --exclude '.DS_Store' "$ROOT/runtime/" "$STAGE/runtime/"
if compgen -G "$ROOT/voices/*.json" >/dev/null; then
  cp "$ROOT"/voices/*.json "$STAGE/voices/"
fi

echo "==> Chép model: $MODELS"
M="$ROOT/models"
DST="$STAGE/models"
mkdir -p "$DST"
# Dùng chung cho mọi model v3-Turbo: từ điển G2P, danh sách giọng, codec MOSS.
for f in manifest.json sea_g2p.bin voices_v3_turbo.json; do
  [[ -e "$M/$f" ]] && cp "$M/$f" "$DST/"
done
rsync -a --exclude '.DS_Store' "$M/moss-audio-tokenizer-nano/" "$DST/moss-audio-tokenizer-nano/"

for m in $MODELS; do
  case "$m" in
    base)
      rsync -a --exclude '.DS_Store' --exclude 'gguf/' \
        "$M/vieneu-tts-v3-turbo/" "$DST/vieneu-tts-v3-turbo/" ;;
    q8)
      # q8 là một file GGUF; denoiser/speaker encoder và cấu hình nằm cùng thư mục base.
      mkdir -p "$DST/vieneu-tts-v3-turbo"
      rsync -a --exclude '.DS_Store' --exclude 'update/' --exclude 'onnx_update/' \
        "$M/vieneu-tts-v3-turbo/" "$DST/vieneu-tts-v3-turbo/" ;;
    enhanced)
      rsync -a --exclude '.DS_Store' \
        "$M/vienue-v3-turbo-enhanced/" "$DST/vienue-v3-turbo-enhanced/" ;;
    *) echo "Model không hỗ trợ: $m (chọn trong: enhanced q8 base)" >&2; exit 2 ;;
  esac
done

cp "$ROOT/deploy/macos/install-service.sh" "$ROOT/deploy/macos/uninstall-service.sh" \
   "$ROOT/deploy/macos/README.md" "$STAGE/"
chmod +x "$STAGE"/*.sh "$STAGE/vieneu"
echo "$VERSION" > "$STAGE/VERSION"

echo "==> Kiểm tra gói chạy độc lập (đọc thử một câu với từng model, chỉ dùng file trong gói)"
CHECK_DIR="$(mktemp -d)"
for m in $MODELS; do
  ( cd "$CHECK_DIR" && env -u VIENEU_HOME "$STAGE/vieneu" speak --model "$m" --backend candle --cpu \
      -v hai_dang -t "Kiểm tra gói cài đặt." -o "$CHECK_DIR/$m.wav" >/dev/null 2>"$CHECK_DIR/$m.err" ) \
    || { echo "Model $m không chạy được từ gói:" >&2; tail -5 "$CHECK_DIR/$m.err" >&2; exit 1; }
  echo "    $m: ok ($(wc -c < "$CHECK_DIR/$m.wav" | tr -d ' ') byte)"
done
rm -rf "$CHECK_DIR"

echo "==> Nén"
tar -C "$ROOT/dist" -czf "$ROOT/dist/$NAME.tar.gz" "$NAME"
du -sh "$STAGE" "$ROOT/dist/$NAME.tar.gz"
echo
echo "Xong: dist/$NAME.tar.gz"
echo "Chép sang Mac mini, giải nén rồi chạy: sudo ./install-service.sh   (xem README.md trong gói)"
