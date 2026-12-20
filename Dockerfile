# syntax=docker/dockerfile:1

ARG BUILDER_IMAGE=ubuntu:24.04
ARG RUNTIME_IMAGE=ubuntu:24.04
ARG ORT_VERSION=1.31.1
ARG ORT_FLAVOR=cpu
ARG VIENEU_DEVICE=cpu
ARG CUDA_COMPUTE_CAP=80

# -----------------------------------------------------------------------------
# Stage 1: Build pure-Rust `vieneu` natively on $BUILDPLATFORM (zero QEMU
#          overhead for Rust/LLVM LTO cross-compilation via cargo-zigbuild;
#          enables native Candle CUDA BF16 when built with CUDA devel builder)
# -----------------------------------------------------------------------------
FROM --platform=$BUILDPLATFORM ${BUILDER_IMAGE} AS builder

ARG BUILDARCH
ARG TARGETARCH
ARG ORT_VERSION=1.31.1
ARG ORT_FLAVOR=cpu
ARG VIENEU_DEVICE=cpu
ARG CUDA_COMPUTE_CAP=80

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/root/.cargo \
    RUSTUP_HOME=/root/.rustup \
    PATH="/usr/local/cuda/bin:/root/.cargo/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      gcc \
      g++ \
      libc6-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
       | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY assets ./assets

RUN set -eu; \
    RAW_BUILD="${BUILDARCH:-$(uname -m)}"; \
    RAW_TARGET="${TARGETARCH:-$(uname -m)}"; \
    case "$RAW_BUILD" in amd64|x86_64) BUILD_A="amd64" ;; arm64|aarch64) BUILD_A="arm64" ;; *) BUILD_A="$RAW_BUILD" ;; esac; \
    case "$RAW_TARGET" in amd64|x86_64) TARGET_A="amd64" ;; arm64|aarch64) TARGET_A="arm64" ;; *) echo "Unsupported target: $RAW_TARGET" >&2; exit 1 ;; esac; \
    mkdir -p /stage; \
    if [ "$BUILD_A" = "$TARGET_A" ]; then \
      if [ "${ORT_FLAVOR}" != "cpu" ] && [ "${ORT_FLAVOR}" != "auto" ] && [ -x /usr/local/cuda/bin/nvcc ]; then \
        export CUDA_HOME=/usr/local/cuda; \
        export CUDA_COMPUTE_CAP="${CUDA_COMPUTE_CAP}"; \
        export LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:${LIBRARY_PATH:-}"; \
        cargo build --release --features cuda --bin vieneu; \
      else \
        cargo build --release --bin vieneu; \
      fi; \
      cp /build/target/release/vieneu /stage/vieneu; \
    else \
      case "$TARGET_A" in \
        arm64) RUST_TARGET="aarch64-unknown-linux-gnu"; ZIG_TARGET="aarch64-unknown-linux-gnu.2.28" ;; \
        amd64) RUST_TARGET="x86_64-unknown-linux-gnu"; ZIG_TARGET="x86_64-unknown-linux-gnu.2.27" ;; \
      esac; \
      apt-get update && apt-get install -y --no-install-recommends python3-pip && rm -rf /var/lib/apt/lists/*; \
      pip3 install --no-cache-dir --break-system-packages cargo-zigbuild ziglang; \
      rustup target add "$RUST_TARGET"; \
      cargo zigbuild --release --target "$ZIG_TARGET" --bin vieneu; \
      cp "/build/target/${RUST_TARGET}/release/vieneu" /stage/vieneu; \
    fi; \
    chmod +x /stage/vieneu

# Pre-stage matching ONNX Runtime shared libraries (preserving .so symlinks)
RUN set -eu; \
    ARCH="${TARGETARCH:-$(uname -m)}"; \
    case "$ARCH" in \
      amd64|x86_64) ORT_ARCH="x64" ;; \
      arm64|aarch64) ORT_ARCH="aarch64" ;; \
      *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;; \
    esac; \
    case "${ORT_FLAVOR}" in \
      cpu|auto) ORT_ASSET="onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}.tgz" ;; \
      cuda12) \
        if [ "$ORT_ARCH" != "x64" ]; then echo "Prebuilt ORT CUDA requires amd64" >&2; exit 1; fi; \
        ORT_ASSET="onnxruntime-linux-x64-gpu_cuda12-${ORT_VERSION}.tgz" ;; \
      cuda13) \
        if [ "$ORT_ARCH" != "x64" ]; then echo "Prebuilt ORT CUDA requires amd64" >&2; exit 1; fi; \
        ORT_ASSET="onnxruntime-linux-x64-gpu_cuda13-${ORT_VERSION}.tgz" ;; \
      *) echo "Unsupported ORT_FLAVOR: ${ORT_FLAVOR} (use cpu|cuda12|cuda13)" >&2; exit 1 ;; \
    esac; \
    mkdir -p /tmp/ort /stage/runtime; \
    curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_ASSET}" -o /tmp/ort.tgz; \
    tar -xzf /tmp/ort.tgz -C /tmp/ort; \
    find /tmp/ort ! -path "*.dSYM*" ! -path "*/testdata/*" \( -type f -o -type l \) -name "*onnxruntime*.so*" -exec cp -P {} /stage/runtime/ \;; \
    rm -rf /tmp/ort /tmp/ort.tgz

# -----------------------------------------------------------------------------
# Stage 2: Minimal Ubuntu 24.04 (or NVIDIA CUDA/cuDNN) headless runtime image
# -----------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime

ARG VIENEU_DEVICE=cpu

LABEL org.opencontainers.image.title="VieNeu-TTS-Rust" \
      org.opencontainers.image.description="Pure-Rust VieNeu-TTS v3 Turbo 48 kHz Vietnamese TTS & Zero-Shot Voice Cloning (CLI & OpenAI HTTP API)" \
      org.opencontainers.image.source="https://github.com/vuisme/VieNeu-TTS-Rust" \
      org.opencontainers.image.url="https://github.com/vuisme/VieNeu-TTS-Rust" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    VIENEU_HOME=/app \
    VIENEU_DEVICE=${VIENEU_DEVICE} \
    VIENEU_IDLE_TIMEOUT=20

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      ffmpeg \
      libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app/assets /app/runtime /app/models /app/voices

COPY --from=builder /stage/vieneu /usr/local/bin/vieneu
COPY --from=builder /build/assets/voices_v3_turbo.json /app/assets/voices_v3_turbo.json
COPY --from=builder /stage/runtime/ /app/runtime/

WORKDIR /app
EXPOSE 8080

# GET /health does NOT wake an idle-unloaded model (keeps idle RSS ~42 MB).
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8080/health || exit 1

ENTRYPOINT ["vieneu"]
CMD ["serve", "--auto-download", "--host", "0.0.0.0", "--port", "8080"]
