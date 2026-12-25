#!/usr/bin/env python3
"""GPU/HTTP throughput benchmark client for VieNeu-TTS-Rust (`vieneu serve`).

Pure Python 3 standard library — zero third-party dependencies.

Usage examples:
  python3 scripts/bench_gpu_throughput.py
  python3 scripts/bench_gpu_throughput.py --url http://127.0.0.1:8080 --ccu 16 --json-out bench.json
  python3 scripts/bench_gpu_throughput.py --clone-voice my_clone_id --scenarios all
  python3 scripts/bench_gpu_throughput.py --scenarios short,long35,stream --api-key secret
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import http.client
import io
import json
import math
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from typing import Any

# Baseline from docs/BENCHMARK-v0.2.2.md (Table 2A, row 1):
# Rust v0.2.2 · Candle CUDA BF16 (base) on NVIDIA GeForce RTX 3060 12 GB (~35.14 s audio)
BASELINE_LONG35_RTF = 0.366
BASELINE_LABEL = "v0.2.2 Candle CUDA BF16 (RTX 3060 12 GB, BENCHMARK-v0.2.2.md)"

ALL_SCENARIOS = ("short", "long35", "long180", "clone", "stream")

# ~3.5s Vietnamese utterance (14 syllables, ~4.0 syll/s on v3-Turbo).
SHORT_TEXT = "Hôm nay thời tiết Hà Nội rất đẹp, nắng nhẹ và gió mát dịu."

# ~5.4-5.6s Vietnamese utterance (exact short sample from docs/BENCHMARK-v0.2.2.md).
STREAM_TEXT = (
    "Hôm nay trời Hà Nội mát mẻ khoảng 22 độ, "
    "rất thích hợp để dạo phố và thưởng thức một tách cà phê sáng."
)

# ~35s Vietnamese paragraph (134 words, exact long sample from docs/BENCHMARK-v0.2.2.md).
LONG35_TEXT = (
    "Hệ thống tổng hợp tiếng nói VieNeu phiên bản 0.2.2 được viết hoàn toàn bằng ngôn ngữ Rust, "
    "mang lại tốc độ khởi động chỉ hơn 200 mili giây và tiết kiệm gần một nửa bộ nhớ RAM so với trước đây. "
    "Nhờ bộ nhân tính toán SIMD tối ưu sâu cho cả kiến trúc x86 và ARM, ứng dụng có thể đọc mượt mà "
    "những đoạn văn bản dài hàng trăm từ ngay trên máy chủ CPU phổ thông mà không cần card đồ họa rời. "
    "Bên cạnh chất lượng âm thanh phòng thu 48 kHz sắc nét với 33 giọng đọc ba miền Bắc, Trung, Nam, "
    "hệ thống còn tích hợp sẵn máy chủ HTTP tương thích chuẩn OpenAI và tự động giải phóng bộ nhớ sau 20 giây nhàn rỗi."
)

# ~180s multi-paragraph Vietnamese article/audiobook excerpt (~710 words across 5 paragraphs).
LONG180_TEXT = "\n\n".join(
    [
        (
            "Khi mặt trời vừa nhô lên sau những tán cây sấu già trên phố Phan Đình Phùng, "
            "cả thành phố bắt đầu thức dậy theo một nhịp điệu quen thuộc và chậm rãi. "
            "Tiếng chổi tre quét nhẹ trên vỉa hè hòa lẫn với mùi hoa sữa thoang thoảng còn vương lại từ đêm qua "
            "tạo nên một buổi sáng rất riêng của Hà Nội. "
            "Tại các quán nhỏ ven đường, người ta lặng lẽ xếp những chiếc ghế nhựa màu xanh, "
            "pha ấm trà nóng đầu ngày và chuẩn bị từng phin cà phê đậm đà cho những vị khách quen. "
            "Khoảnh khắc giao mùa luôn khiến người đi xa nhớ về bầu không khí se lạnh, "
            "nơi mỗi câu chào buổi sáng đều mang theo sự gần gũi và ấm áp khó quên."
        ),
        (
            "Trong hành trình phát triển của công nghệ âm thanh hiện đại, việc tái tạo giọng nói tiếng Việt tự nhiên "
            "từng là một bài toán đầy thách thức đối với nhiều nhóm nghiên cứu. "
            "Ngôn ngữ của chúng ta có sáu thanh điệu rõ rệt, giàu nhạc tính và thay đổi tinh tế theo từng vùng miền "
            "từ Bắc vào Trung rồi đến Nam. "
            "Chỉ cần sai lệch một độ cao nhỏ ở cuối câu hỏi hoặc ngắt nghỉ không đúng chỗ giữa hai vế phức tạp, "
            "người nghe sẽ lập tức nhận ra cảm giác cứng nhắc của máy móc. "
            "Chính vì vậy, các mô hình tổng hợp thế hệ mới không chỉ học cách phát âm đúng từng âm tiết, "
            "mà còn phải nắm bắt ngữ cảnh của cả đoạn văn dài để truyền tải hơi thở, nhịp độ và cảm xúc một cách chân thực."
        ),
        (
            "Khi ứng dụng công nghệ đọc văn bản vào sản xuất sách nói hoặc bản tin thời sự tự động, "
            "độ ổn định của hệ thống trên những tài liệu kéo dài hàng chục phút là yếu tố quan trọng hàng đầu. "
            "Một chương trình phát thanh có thể xen kẽ rất nhiều con số, ngày tháng, đơn vị đo lường "
            "và những thuật ngữ kỹ thuật bằng tiếng Anh như GPU, API, HTTP hay WebSocket. "
            "Bộ tiền xử lý tốt cần chuẩn hóa trơn tru toàn bộ các biểu thức đó trước khi đưa vào mô hình âm học, "
            "đồng thời đảm bảo âm lượng đồng đều và không xuất hiện tiếng rè ở khoảng lặng giữa hai đoạn. "
            "Khi chất lượng âm thanh đầu ra đạt tới chuẩn phòng thu, người nghe có thể thư giãn trọn vẹn "
            "trong nhiều giờ liên tục mà không hề cảm thấy mỏi tai."
        ),
        (
            "Rời thủ đô xuôi về miền Trung, du khách sẽ dễ dàng cảm nhận một sắc thái hoàn toàn khác bên dòng sông Hương "
            "phẳng lặng giữa lòng cố đô Huế. "
            "Vào những buổi chiều muộn tháng 10, ánh nắng vàng nhạt trải dài lên bờ thành cổ kính, "
            "phản chiếu xuống mặt nước trong xanh những đường nét trầm mặc của hàng trăm năm lịch sử. "
            "Đi thêm vài giờ xe qua đèo Hải Vân mây phủ, khung cảnh lại mở ra mênh mông với biển xanh Đà Nẵng "
            "và nhịp sống năng động của một đô thị ven biển trẻ trung. "
            "Chính sự giao thoa hài hòa giữa quá khứ và hiện tại đã biến dải đất miền Trung "
            "thành điểm dừng chân đầy cảm hứng cho bất kỳ ai yêu thích khám phá."
        ),
        (
            "Trở lại với thế giới phần mềm hiệu năng cao, các máy chủ suy luận hiện đại ngày nay hướng tới mục tiêu "
            "vừa phục vụ được hàng chục kết nối phát trực tuyến cùng lúc, vừa giữ độ trễ phản hồi ở mức thấp nhất có thể. "
            "Bằng cách gom nhóm linh hoạt các yêu cầu đến đồng thời trên card đồ họa, "
            "hệ thống tận dụng tối đa băng thông bộ nhớ VRAM và năng lực tính toán song song của nhân tensor. "
            "Nhờ đó, ngay cả khi lưu lượng người dùng tăng đột biến vào giờ cao điểm, "
            "từng câu trả lời của trợ lý thoại vẫn bắt đầu phát ra gần như tức thì sau vài trăm mili giây. "
            "Đó chính là nền tảng giúp công nghệ tiếng nói tiếng Việt tiến gần hơn tới trải nghiệm giao tiếp tự nhiên "
            "trong đời sống hằng ngày."
        ),
    ]
)

PCM_RATE_RE = re.compile(r"rate=(\d+)", re.IGNORECASE)


def parse_base_url(raw_url: str) -> tuple[str, str, int, str]:
    parsed = urllib.parse.urlparse(raw_url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme in {raw_url!r}; expected http:// or https://")
    host = parsed.hostname
    if not host:
        raise ValueError(f"Missing hostname in URL {raw_url!r}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    return parsed.scheme, host, port, base_path


def make_connection(scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


def build_headers(api_key: str | None, json_body: bool = False) -> dict[str, str]:
    headers: dict[str, str] = {}
    if json_body:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (0 <= p <= 100); handles len 1 safely."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)


def parse_header_float(headers: Any, name: str) -> float | None:
    raw = headers.get(name)
    if raw is None:
        return None
    try:
        return float(str(raw).strip())
    except ValueError:
        return None


def parse_pcm_rate(content_type: str, fallback: int) -> int:
    m = PCM_RATE_RE.search(content_type or "")
    if m:
        try:
            rate = int(m.group(1))
            if rate > 0:
                return rate
        except ValueError:
            pass
    return fallback


def wav_duration_seconds(wav_bytes: bytes) -> tuple[float, int, int, int]:
    """Return (duration_secs, sample_rate, channels, sample_width)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        frames = wf.getnframes()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        duration = frames / float(sr) if sr > 0 else 0.0
        return duration, sr, channels, sampwidth


def fetch_health(base_url: str, api_key: str | None, timeout: float) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/health"
    req = urllib.request.Request(url, headers=build_headers(api_key), method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise RuntimeError(f"Expected JSON object from /health, got {type(data).__name__}")
        return data


def post_speech_batch(
    base_url: str,
    api_key: str | None,
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    """Send a non-streaming POST /v1/audio/speech request and measure WAV output."""
    url = base_url.rstrip("/") + "/v1/audio/speech"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers=build_headers(api_key, json_body=True),
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            wav_bytes = resp.read()
            wall_secs = time.perf_counter() - t0
            status = resp.status
            headers = resp.headers
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from /v1/audio/speech: {err_body}") from exc

    if status != 200:
        raise RuntimeError(f"Unexpected HTTP {status} from /v1/audio/speech")

    audio_secs, sample_rate, channels, sampwidth = wav_duration_seconds(wav_bytes)
    if audio_secs <= 0.0:
        raise RuntimeError("Returned WAV audio has 0.0s duration")

    rtf = wall_secs / audio_secs
    x_realtime = audio_secs / wall_secs if wall_secs > 0 else 0.0

    server_synth_ms = parse_header_float(headers, "X-Synthesis-Ms")
    server_audio_secs = parse_header_float(headers, "X-Audio-Seconds")
    server_rtf = parse_header_float(headers, "X-RTF")
    warning = headers.get("X-VieNeu-Warning")
    backend = headers.get("X-Backend")

    return {
        "wall_secs": wall_secs,
        "wall_ms": wall_secs * 1000.0,
        "audio_secs": audio_secs,
        "rtf": rtf,
        "x_realtime": x_realtime,
        "wav_bytes": len(wav_bytes),
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width": sampwidth,
        "server_synth_ms": server_synth_ms,
        "server_audio_secs": server_audio_secs,
        "server_rtf": server_rtf,
        "backend": backend,
        "warning": warning,
    }


def run_short(
    base_url: str,
    api_key: str | None,
    voice: str,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    print("[short] Warming up (1 run) + measuring 3 runs (stream=false, wav)...", flush=True)
    payload: dict[str, Any] = {
        "input": SHORT_TEXT,
        "voice": voice,
        "response_format": "wav",
        "stream": False,
        "seed": seed,
    }
    warmup = post_speech_batch(base_url, api_key, payload, timeout)
    print(
        f"  warmup: {warmup['wall_ms']:.1f} ms | audio={warmup['audio_secs']:.2f} s | "
        f"RTF={warmup['rtf']:.3f}",
        flush=True,
    )

    runs: list[dict[str, Any]] = []
    for i in range(3):
        run_payload = dict(payload, seed=seed + i)
        res = post_speech_batch(base_url, api_key, run_payload, timeout)
        runs.append(res)
        print(
            f"  run {i + 1}/3: {res['wall_ms']:.1f} ms | audio={res['audio_secs']:.2f} s | "
            f"RTF={res['rtf']:.3f} ({res['x_realtime']:.2f}x RT)",
            flush=True,
        )

    med_wall_secs = statistics.median(r["wall_secs"] for r in runs)
    med_audio_secs = statistics.median(r["audio_secs"] for r in runs)
    med_rtf = statistics.median(r["rtf"] for r in runs)
    med_x_rt = statistics.median(r["x_realtime"] for r in runs)
    srv_ms_vals = [r["server_synth_ms"] for r in runs if r["server_synth_ms"] is not None]
    med_srv_ms = statistics.median(srv_ms_vals) if srv_ms_vals else None

    return {
        "scenario": "short",
        "mode": "batch wav (median/3)",
        "word_count": len(SHORT_TEXT.split()),
        "warmup": warmup,
        "runs": runs,
        "wall_secs": med_wall_secs,
        "wall_ms": med_wall_secs * 1000.0,
        "audio_secs": med_audio_secs,
        "rtf": med_rtf,
        "x_realtime": med_x_rt,
        "server_synth_ms": med_srv_ms,
    }


def run_long35(
    base_url: str,
    api_key: str | None,
    voice: str,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    print("[long35] Measuring ~35s paragraph (stream=false, wav)...", flush=True)
    payload: dict[str, Any] = {
        "input": LONG35_TEXT,
        "voice": voice,
        "response_format": "wav",
        "stream": False,
        "seed": seed,
    }
    res = post_speech_batch(base_url, api_key, payload, timeout)
    speedup = BASELINE_LONG35_RTF / res["rtf"] if res["rtf"] > 0 else 0.0
    print(
        f"  result: {res['wall_ms']:.1f} ms | audio={res['audio_secs']:.2f} s | "
        f"RTF={res['rtf']:.3f} ({res['x_realtime']:.2f}x RT) | "
        f"vs {BASELINE_LONG35_RTF:.3f}: {speedup:.2f}x",
        flush=True,
    )
    return {
        "scenario": "long35",
        "mode": "batch wav",
        "word_count": len(LONG35_TEXT.split()),
        "baseline_rtf": BASELINE_LONG35_RTF,
        "speedup_vs_baseline": speedup,
        **res,
    }


def run_long180(
    base_url: str,
    api_key: str | None,
    voice: str,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    words = len(LONG180_TEXT.split())
    paragraphs = len([p for p in LONG180_TEXT.split("\n\n") if p.strip()])
    print(
        f"[long180] Measuring ~180s multi-paragraph excerpt ({words} words, {paragraphs} paragraphs, stream=false, wav)...",
        flush=True,
    )
    payload: dict[str, Any] = {
        "input": LONG180_TEXT,
        "voice": voice,
        "response_format": "wav",
        "stream": False,
        "seed": seed,
    }
    res = post_speech_batch(base_url, api_key, payload, timeout)
    print(
        f"  result: {res['wall_secs']:.2f} s | audio={res['audio_secs']:.2f} s | "
        f"RTF={res['rtf']:.3f} ({res['x_realtime']:.2f}x RT)",
        flush=True,
    )
    return {
        "scenario": "long180",
        "mode": "batch wav",
        "word_count": words,
        "paragraph_count": paragraphs,
        **res,
    }


def run_clone(
    base_url: str,
    api_key: str | None,
    clone_voice: str,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    print(
        f"[clone] Comparing clone_candidates=1 vs 4 on long35 (voice={clone_voice!r})...",
        flush=True,
    )
    results: dict[str, dict[str, Any]] = {}
    for candidates in (1, 4):
        payload: dict[str, Any] = {
            "input": LONG35_TEXT,
            "voice": clone_voice,
            "response_format": "wav",
            "stream": False,
            "clone_candidates": candidates,
            "seed": seed,
        }
        res = post_speech_batch(base_url, api_key, payload, timeout)
        if res.get("warning"):
            print(f"  warning (c={candidates}): {res['warning']}", flush=True)
        print(
            f"  clone_candidates={candidates}: {res['wall_ms']:.1f} ms | "
            f"audio={res['audio_secs']:.2f} s | RTF={res['rtf']:.3f} ({res['x_realtime']:.2f}x RT)",
            flush=True,
        )
        results[f"c{candidates}"] = res

    c1 = results["c1"]
    c4 = results["c4"]
    wall_ratio = c4["wall_secs"] / c1["wall_secs"] if c1["wall_secs"] > 0 else 0.0
    rtf_ratio = c4["rtf"] / c1["rtf"] if c1["rtf"] > 0 else 0.0
    print(
        f"  Best-of-4 overhead: {wall_ratio:.2f}x wall ({rtf_ratio:.2f}x RTF)",
        flush=True,
    )
    return {
        "scenario": "clone",
        "voice": clone_voice,
        "c1": c1,
        "c4": c4,
        "overhead_wall_ratio": wall_ratio,
        "overhead_rtf_ratio": rtf_ratio,
        "warning": c4.get("warning") or c1.get("warning"),
    }


def _stream_worker(
    idx: int,
    scheme: str,
    host: str,
    port: int,
    path: str,
    api_key: str | None,
    payload_bytes: bytes,
    default_sr: int,
    timeout: float,
    barrier: threading.Barrier,
) -> dict[str, Any]:
    conn: http.client.HTTPConnection | None = None
    status: int | None = None
    total_bytes = 0
    chunks = 0
    sample_rate = default_sr
    t_req_start = 0.0
    t_headers = 0.0
    t_first_byte: float | None = None
    t_end = 0.0
    headers_received = False

    try:
        conn = make_connection(scheme, host, port, timeout)
        conn.connect()
        try:
            barrier.wait(timeout=min(30.0, timeout))
        except threading.BrokenBarrierError:
            pass

        headers = build_headers(api_key, json_body=True)
        headers["Connection"] = "close"

        t_req_start = time.perf_counter()
        conn.request("POST", path, body=payload_bytes, headers=headers)
        resp = conn.getresponse()
        t_headers = time.perf_counter()
        headers_received = True
        status = resp.status

        if status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:300]
            return {
                "idx": idx,
                "ok": False,
                "http_error": True,
                "truncated": False,
                "status": status,
                "error": f"HTTP {status}: {err_body}",
                "total_bytes": 0,
                "audio_secs": 0.0,
            }

        ct = resp.getheader("Content-Type") or ""
        sample_rate = parse_pcm_rate(ct, default_sr)
        expected_len = resp.getheader("Content-Length")
        expected_bytes = int(expected_len) if expected_len and expected_len.isdigit() else None

        # Read with read1() so TTFA captures the very first available audio bytes
        # without blocking to fill a fixed-size buffer.
        while True:
            chunk = resp.read1(8192)
            if not chunk:
                break
            if t_first_byte is None:
                t_first_byte = time.perf_counter()
            total_bytes += len(chunk)
            chunks += 1

        t_end = time.perf_counter()

        truncated_reason: str | None = None
        if total_bytes == 0:
            truncated_reason = "empty body (0 audio bytes)"
        elif total_bytes % 2 != 0:
            truncated_reason = f"odd PCM byte count ({total_bytes})"
        elif expected_bytes is not None and total_bytes != expected_bytes:
            truncated_reason = f"got {total_bytes} bytes, expected Content-Length {expected_bytes}"

        audio_secs = (total_bytes / 2.0) / float(sample_rate) if sample_rate > 0 else 0.0
        if truncated_reason is None and audio_secs < 0.5:
            truncated_reason = f"suspiciously short stream ({audio_secs:.3f}s)"

        if t_first_byte is None:
            t_first_byte = t_end

        return {
            "idx": idx,
            "ok": truncated_reason is None,
            "http_error": False,
            "truncated": truncated_reason is not None,
            "status": status,
            "error": truncated_reason,
            "sample_rate": sample_rate,
            "total_bytes": total_bytes,
            "chunks": chunks,
            "audio_secs": audio_secs,
            "headers_wait_ms": (t_headers - t_req_start) * 1000.0,
            "ttfa_after_headers_ms": (t_first_byte - t_headers) * 1000.0,
            "ttfa_e2e_ms": (t_first_byte - t_req_start) * 1000.0,
            "total_secs": t_end - t_req_start,
        }
    except http.client.IncompleteRead as exc:
        total_bytes += len(exc.partial or b"")
        audio_secs = (total_bytes / 2.0) / float(sample_rate) if sample_rate > 0 else 0.0
        return {
            "idx": idx,
            "ok": False,
            "http_error": False,
            "truncated": True,
            "status": status,
            "error": f"IncompleteRead: {exc}",
            "total_bytes": total_bytes,
            "chunks": chunks,
            "audio_secs": audio_secs,
        }
    except (OSError, http.client.HTTPException) as exc:
        is_truncated = headers_received and status == 200
        audio_secs = (total_bytes / 2.0) / float(sample_rate) if sample_rate > 0 else 0.0
        return {
            "idx": idx,
            "ok": False,
            "http_error": not is_truncated,
            "truncated": is_truncated,
            "status": status,
            "error": f"{type(exc).__name__}: {exc}",
            "total_bytes": total_bytes,
            "chunks": chunks,
            "audio_secs": audio_secs,
        }
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def run_stream(
    base_url: str,
    api_key: str | None,
    voice: str,
    ccu: int,
    default_sr: int,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    scheme, host, port, base_path = parse_base_url(base_url)
    path = f"{base_path}/v1/audio/speech"
    print(
        f"[stream] Launching {ccu} concurrent PCM streams (stream=true, response_format=pcm)...",
        flush=True,
    )

    payloads = [
        json.dumps(
            {
                "input": STREAM_TEXT,
                "voice": voice,
                "response_format": "pcm",
                "stream": True,
                "seed": seed + i,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        for i in range(ccu)
    ]

    barrier = threading.Barrier(ccu)
    t_wall_start = time.perf_counter()
    workers: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=ccu) as pool:
        futs = [
            pool.submit(
                _stream_worker,
                i,
                scheme,
                host,
                port,
                path,
                api_key,
                payloads[i],
                default_sr,
                timeout,
                barrier,
            )
            for i in range(ccu)
        ]
        for fut in as_completed(futs):
            workers.append(fut.result())
    wall_secs = time.perf_counter() - t_wall_start
    workers.sort(key=lambda w: w["idx"])

    ok_workers = [w for w in workers if w["ok"]]
    http_errors = [w for w in workers if w.get("http_error")]
    truncated = [w for w in workers if w.get("truncated")]

    ttfa_after_hdr = [w["ttfa_after_headers_ms"] for w in ok_workers]
    ttfa_e2e = [w["ttfa_e2e_ms"] for w in ok_workers]
    hdr_wait = [w["headers_wait_ms"] for w in ok_workers]
    total_audio_secs = sum(w.get("audio_secs", 0.0) for w in ok_workers)
    agg_x_rt = total_audio_secs / wall_secs if wall_secs > 0 else 0.0

    p50 = percentile(ttfa_after_hdr, 50)
    p95 = percentile(ttfa_after_hdr, 95)
    pmax = max(ttfa_after_hdr) if ttfa_after_hdr else 0.0
    e2e_p50 = percentile(ttfa_e2e, 50)
    e2e_p95 = percentile(ttfa_e2e, 95)
    hdr_p50 = percentile(hdr_wait, 50)

    print(
        f"  ok={len(ok_workers)}/{ccu} | http_err={len(http_errors)} | truncated={len(truncated)} | "
        f"TTFA(after hdr) P50={p50:.1f} ms P95={p95:.1f} ms max={pmax:.1f} ms | "
        f"TTFA(e2e) P50={e2e_p50:.1f} ms | wall={wall_secs:.2f} s | "
        f"audio={total_audio_secs:.2f} s | throughput={agg_x_rt:.2f}x RT",
        flush=True,
    )
    for bad in http_errors + truncated:
        print(f"    [FAIL stream #{bad['idx']}] {bad.get('error')}", flush=True)

    return {
        "scenario": "stream",
        "ccu": ccu,
        "word_count": len(STREAM_TEXT.split()),
        "ok_count": len(ok_workers),
        "http_error_count": len(http_errors),
        "truncated_count": len(truncated),
        "wall_secs": wall_secs,
        "total_audio_secs": total_audio_secs,
        "aggregate_x_realtime": agg_x_rt,
        "aggregate_rtf": (wall_secs / total_audio_secs) if total_audio_secs > 0 else 0.0,
        "ttfa_after_headers_p50_ms": p50,
        "ttfa_after_headers_p95_ms": p95,
        "ttfa_after_headers_max_ms": pmax,
        "ttfa_e2e_p50_ms": e2e_p50,
        "ttfa_e2e_p95_ms": e2e_p95,
        "headers_wait_p50_ms": hdr_p50,
        "workers": workers,
    }


def print_health(health: dict[str, Any]) -> None:
    print("=== Server Health (/health) ===", flush=True)
    primary_keys = (
        "status",
        "version",
        "model",
        "backend",
        "sample_rate",
        "model_loaded",
        "idle_timeout_secs",
        "preset_voices",
        "custom_voices",
    )
    gpu_keys = ("max_batch_size", "max_streams", "cuda_graphs")
    for k in primary_keys:
        if k in health:
            print(f"  {k:<18}: {health[k]}", flush=True)
    found_gpu = False
    for k in gpu_keys:
        if k in health:
            print(f"  {k:<18}: {health[k]}", flush=True)
            found_gpu = True
    if not found_gpu:
        print("  (GPU batch metadata max_batch_size/max_streams/cuda_graphs not reported)", flush=True)
    if health.get("model_loaded") is False:
        print(
            "  NOTE: model_loaded=false; first request will include cold reload latency.",
            flush=True,
        )
    print(flush=True)


def render_markdown_summary(
    args: argparse.Namespace,
    health: dict[str, Any],
    results: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("### VieNeu-TTS-Rust GPU Throughput Benchmark")
    lines.append("")
    meta_parts = [
        f"Backend: `{health.get('backend', 'unknown')}`",
        f"Model: `{health.get('model', 'unknown')}`",
        f"Voice: `{args.voice}`",
        f"Sample rate: `{health.get('sample_rate', 'unknown')} Hz`",
    ]
    for k in ("max_batch_size", "max_streams", "cuda_graphs"):
        if k in health:
            meta_parts.append(f"`{k}={health[k]}`")
    lines.append("> " + " · ".join(meta_parts))
    lines.append("")
    lines.append("| Scenario | Mode | Audio | Latency / Wall | RTF | Speed (×RT) | Notes |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |")

    if "short" in results:
        r = results["short"]
        lines.append(
            f"| `short` | {r['mode']} | `{r['audio_secs']:.2f} s` | "
            f"`{r['wall_ms']:.0f} ms` | `{r['rtf']:.3f}` | `{r['x_realtime']:.2f}×` | "
            f"warmup 1 + median 3 ({r['word_count']} từ) |"
        )

    if "long35" in results:
        r = results["long35"]
        lines.append(
            f"| `long35` | {r['mode']} | `{r['audio_secs']:.2f} s` | "
            f"`{r['wall_ms']:.0f} ms` | `{r['rtf']:.3f}` | `{r['x_realtime']:.2f}×` | "
            f"`{r['speedup_vs_baseline']:.2f}×` vs baseline `{r['baseline_rtf']:.3f}` |"
        )

    if "long180" in results:
        r = results["long180"]
        lines.append(
            f"| `long180` | {r['mode']} | `{r['audio_secs']:.2f} s` | "
            f"`{r['wall_secs']:.2f} s` | `{r['rtf']:.3f}` | `{r['x_realtime']:.2f}×` | "
            f"{r['word_count']} từ ({r['paragraph_count']} đoạn) |"
        )

    if "clone" in results:
        r = results["clone"]
        c1, c4 = r["c1"], r["c4"]
        lines.append(
            f"| `clone (c=1)` | batch wav (`{r['voice']}`) | `{c1['audio_secs']:.2f} s` | "
            f"`{c1['wall_ms']:.0f} ms` | `{c1['rtf']:.3f}` | `{c1['x_realtime']:.2f}×` | "
            f"no rerank |"
        )
        warn_note = " ⚠️ ignored (see header)" if r.get("warning") else ""
        lines.append(
            f"| `clone (c=4)` | batch wav (`{r['voice']}`) | `{c4['audio_secs']:.2f} s` | "
            f"`{c4['wall_ms']:.0f} ms` | `{c4['rtf']:.3f}` | `{c4['x_realtime']:.2f}×` | "
            f"Best-of-4 overhead: `{r['overhead_wall_ratio']:.2f}×` wall / "
            f"`{r['overhead_rtf_ratio']:.2f}×` RTF{warn_note} |"
        )

    if "stream" in results:
        r = results["stream"]
        err_total = r["http_error_count"] + r["truncated_count"]
        status_note = (
            f"OK `{r['ok_count']}/{r['ccu']}`, 0 lỗi"
            if err_total == 0
            else f"OK `{r['ok_count']}/{r['ccu']}`, HTTP err `{r['http_error_count']}`, truncated `{r['truncated_count']}`"
        )
        lines.append(
            f"| `stream` | `ccu={r['ccu']}` pcm | `{r['total_audio_secs']:.2f} s` | "
            f"`{r['wall_secs']:.2f} s` | `{r['aggregate_rtf']:.3f}` | "
            f"`{r['aggregate_x_realtime']:.2f}×` | {status_note} |"
        )

    if "stream" in results:
        r = results["stream"]
        lines.append("")
        lines.append(
            "| CCU | OK / Errors / Truncated | TTFA P50 / P95 / Max (ms) | "
            "TTFA e2e P50 (ms) | Wall (s) | Total Audio (s) | Aggregate (×RT) |"
        )
        lines.append("| :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
        lines.append(
            f"| `{r['ccu']}` | `{r['ok_count']}` / `{r['http_error_count']}` / `{r['truncated_count']}` | "
            f"`{r['ttfa_after_headers_p50_ms']:.1f}` / `{r['ttfa_after_headers_p95_ms']:.1f}` / `{r['ttfa_after_headers_max_ms']:.1f}` | "
            f"`{r['ttfa_e2e_p50_ms']:.1f}` | `{r['wall_secs']:.2f}` | "
            f"`{r['total_audio_secs']:.2f}` | **`{r['aggregate_x_realtime']:.2f}×`** |"
        )
        lines.append("")
        lines.append(
            "<sub>TTFA = thời gian từ lúc nhận HTTP response headers tới byte âm thanh PCM đầu tiên "
            f"(đọc bằng `read1()`); `TTFA e2e P50` tính từ lúc gửi request (trễ header P50 = `{r['headers_wait_p50_ms']:.1f} ms`).</sub>"
        )

    if "long35" in results:
        lines.append("")
        lines.append(
            f"<sub>Baseline `long35`: `RTF = {BASELINE_LONG35_RTF:.3f}` — {BASELINE_LABEL}.</sub>"
        )

    return "\n".join(lines)


def parse_scenarios(raw: str) -> list[str]:
    val = raw.strip().lower()
    if val == "all":
        return list(ALL_SCENARIOS)
    items = [s.strip() for s in val.split(",") if s.strip()]
    if not items:
        raise ValueError("--scenarios cannot be empty")
    unknown = [s for s in items if s not in ALL_SCENARIOS]
    if unknown:
        raise ValueError(
            f"Unknown scenario(s): {', '.join(unknown)}. Valid: all, {', '.join(ALL_SCENARIOS)}"
        )
    # Deduplicate while preserving order
    seen: set[str] = set()
    ordered: list[str] = []
    for s in items:
        if s not in seen:
            seen.add(s)
            ordered.append(s)
    return ordered


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark VieNeu-TTS-Rust HTTP API throughput & streaming TTFA (pure stdlib)."
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8080",
        help="Base URL of `vieneu serve` (default: http://127.0.0.1:8080)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key for /v1/* endpoints",
    )
    parser.add_argument(
        "--voice",
        default="hai_dang",
        help="Preset or custom voice id (default: hai_dang)",
    )
    parser.add_argument(
        "--clone-voice",
        default=None,
        help="Optional saved cloned voice id for Best-of-4 (`clone_candidates` 1 vs 4) benchmark",
    )
    parser.add_argument(
        "--ccu",
        type=int,
        default=16,
        help="Concurrent streaming requests for `stream` scenario (default: 16)",
    )
    parser.add_argument(
        "--scenarios",
        default="all",
        help="Comma list or 'all': short,long35,long180,clone,stream (default: all)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write full benchmark results as JSON",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-request HTTP socket timeout in seconds (default: 600)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.ccu < 1:
        print("Error: --ccu must be >= 1", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("Error: --timeout must be > 0", file=sys.stderr)
        return 2

    try:
        parse_base_url(args.url)
        scenarios = parse_scenarios(args.scenarios)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        health = fetch_health(args.url, args.api_key, min(30.0, args.timeout))
    except Exception as exc:
        print(f"Error: failed to query {args.url.rstrip('/')}/health: {exc}", file=sys.stderr)
        return 2

    print_health(health)
    raw_sr = health.get("sample_rate")
    default_sr = int(raw_sr) if isinstance(raw_sr, (int, float)) and raw_sr > 0 else 48000

    results: dict[str, Any] = {}
    had_stream_failure = False

    try:
        for name in scenarios:
            if name == "short":
                results["short"] = run_short(
                    args.url, args.api_key, args.voice, args.seed, args.timeout
                )
            elif name == "long35":
                results["long35"] = run_long35(
                    args.url, args.api_key, args.voice, args.seed, args.timeout
                )
            elif name == "long180":
                results["long180"] = run_long180(
                    args.url, args.api_key, args.voice, args.seed, args.timeout
                )
            elif name == "clone":
                if not args.clone_voice:
                    print("[clone] Skipped (pass --clone-voice <id> to run Best-of-4 benchmark).", flush=True)
                else:
                    results["clone"] = run_clone(
                        args.url, args.api_key, args.clone_voice, args.seed, args.timeout
                    )
            elif name == "stream":
                res = run_stream(
                    args.url,
                    args.api_key,
                    args.voice,
                    args.ccu,
                    default_sr,
                    args.seed,
                    args.timeout,
                )
                results["stream"] = res
                if res["http_error_count"] > 0 or res["truncated_count"] > 0:
                    had_stream_failure = True
    except Exception as exc:
        print(f"\nError during benchmark: {exc}", file=sys.stderr)
        return 1

    print()
    md = render_markdown_summary(args, health, results)
    print(md, flush=True)

    if args.json_out:
        out_path = os.path.abspath(args.json_out)
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "args": {
                "url": args.url,
                "voice": args.voice,
                "clone_voice": args.clone_voice,
                "ccu": args.ccu,
                "scenarios": scenarios,
                "seed": args.seed,
                "timeout": args.timeout,
            },
            "health": health,
            "baseline": {
                "long35_rtf": BASELINE_LONG35_RTF,
                "label": BASELINE_LABEL,
            },
            "results": results,
        }
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print(f"\nSaved JSON report to: {out_path}", flush=True)

    return 1 if had_stream_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
