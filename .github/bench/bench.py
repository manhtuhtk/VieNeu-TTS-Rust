"""Cross-platform A/B benchmark for VieNeu-TTS-Rust (old vs new binary) + Python vieneu.

Usage: python bench.py --old <bin> --new <bin> --home <models home> [--python] [--runs 3]

Each Rust run is a fresh process (load + one synthesis), like the issue reports.
Peak RSS is sampled with psutil every 50 ms. Results go to stdout and, when set,
to $GITHUB_STEP_SUMMARY as a Markdown table.
"""

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import wave
from array import array

import psutil

TEXT = (
    "Hôm nay trời Hà Nội se lạnh, nhiệt độ khoảng mười tám độ. Người dân đổ ra đường "
    "đi làm từ sáng sớm, các quán phở ven đường đông khách hơn mọi ngày."
)
LINE_RE = re.compile(
    r"([\d.]+)s audio.*?load=(\d+) ms.*?synth=(\d+) ms.*?RTF=([\d.]+)", re.S
)
TIMEOUT_S = 900
EXTRA_ARGS = ["--cpu"] if platform.system() == "Darwin" else []

# Windows consoles default to cp1252, which cannot print Vietnamese.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Pinning must happen before the binary starts: it sizes its thread pools at startup.
# This tiny launcher pins itself, then runs the binary, which inherits the affinity.
PIN_LAUNCHER = (
    "import psutil,subprocess,sys;"
    "psutil.Process().cpu_affinity([int(c) for c in sys.argv[1].split(',')]);"
    "sys.exit(subprocess.call(sys.argv[2:]))"
)


def run_measured(cmd, env=None, timeout=TIMEOUT_S, cpu_list=None):
    """Runs cmd, returns (exit_code or 'timeout', combined output, peak_rss_mb, wall_s)."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
    )
    ps = psutil.Process(proc.pid)
    peak = 0
    chunks = []
    import threading

    def reader():
        for line in iter(proc.stdout.readline, b""):
            chunks.append(line)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    status = None
    user_cpu = 0.0
    while True:
        try:
            rss = ps.memory_info().rss
            for c in ps.children(recursive=True):
                rss += c.memory_info().rss
            peak = max(peak, rss)
            # Children vanish from the tree when they exit, so keep the max seen.
            user_cpu = max(user_cpu, ps.cpu_times().user + sum(
                c.cpu_times().user for c in ps.children(recursive=True)
            ))
        except psutil.Error:
            pass
        rc = proc.poll()
        if rc is not None:
            status = rc
            break
        if time.perf_counter() - t0 > timeout:
            proc.kill()
            status = "timeout"
            break
        time.sleep(0.05)
    th.join(timeout=5)
    wall = time.perf_counter() - t0
    out = b"".join(chunks).decode("utf-8", errors="replace")
    return status, out, peak / (1024 * 1024), wall, user_cpu


def rust_once(binary, home, model, wav, cpu_list=None, extra_env=None):
    env = dict(os.environ)
    env["VIENEU_HOME"] = home
    if extra_env:
        env.update(extra_env)
    backend = []
    if model == "onnx":
        model, backend = "base", ["--backend", "onnx"]
    cmd = [binary, "speak", "--home", home, "--model", model, *backend, "-v", "hai_dang",
           "--seed", "7", "-t", TEXT, "-o", wav] + EXTRA_ARGS
    if cpu_list is not None:
        cmd = [sys.executable, "-c", PIN_LAUNCHER, ",".join(map(str, cpu_list))] + cmd
    status, out, peak, wall, user = run_measured(cmd, env=env)
    m = LINE_RE.search(out)
    if status != 0 or not m:
        tail = "\n".join(out.strip().splitlines()[-5:])
        print(f"  FAILED ({status}) {binary} {model}:\n{tail}")
        return {"ok": False, "status": str(status), "wall": wall}
    audio, load, synth, rtf = m.groups()
    return {
        "ok": True, "audio": float(audio), "load": int(load), "synth": int(synth),
        "rtf": float(rtf), "rss": peak, "wall": wall, "user": user,
    }


def wav_samples(path):
    with wave.open(path, "rb") as w:
        a = array("h")
        a.frombytes(w.readframes(w.getnframes()))
        return a


def wav_diff(a_path, b_path):
    try:
        a, b = wav_samples(a_path), wav_samples(b_path)
    except Exception as e:
        return f"n/a ({e})"
    if len(a) != len(b):
        return f"độ dài khác ({len(a)} vs {len(b)})"
    return f"cùng độ dài, lệch tối đa {max((abs(x - y) for x, y in zip(a, b)), default=0)} LSB"


def med(rows, key):
    vals = [r[key] for r in rows if r.get("ok")]
    return statistics.median(vals) if vals else None


def fmt_cell(rows, key, unit, digits=0):
    vals = [r[key] for r in rows if r.get("ok")]
    bad = [r for r in rows if not r.get("ok")]
    if not vals:
        return "lỗi/timeout" if bad else "–"
    s = f"{statistics.median(vals):.{digits}f}{unit}"
    if len(vals) > 1:
        s += f" ({min(vals):.{digits}f}–{max(vals):.{digits}f})"
    if bad:
        s += f" +{len(bad)} lỗi"
    return s


def python_bench(runs, wav_path):
    code = r'''
import time, sys
t0=time.perf_counter()
from vieneu.v3turbo import V3TurboVieNeuTTS
tts=V3TurboVieNeuTTS(precision="fp32")
t1=time.perf_counter()
T=sys.argv[1]
for i in range(int(sys.argv[2])):
    t2=time.perf_counter(); wav=tts.infer(T, voice="Hải Đăng"); t3=time.perf_counter()
    sr=getattr(tts,"sample_rate",48000)
    if i==0:
        import numpy as np, wave
        pcm=(np.clip(np.asarray(wav,dtype=np.float32).reshape(-1),-1,1)*32767).astype("<i2")
        with wave.open(sys.argv[3],"wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())
    print(f"PYRUN load={(t1-t0)*1000:.0f} synth={(t3-t2)*1000:.0f} audio={len(wav)/sr:.2f}", flush=True)
'''
    status, out, peak, wall, user = run_measured(
        [sys.executable, "-c", code, TEXT, str(runs), wav_path], timeout=3600
    )
    rows = []
    for m in re.finditer(r"PYRUN load=(\d+) synth=(\d+) audio=([\d.]+)", out):
        load, synth, audio = int(m[1]), int(m[2]), float(m[3])
        rows.append({"ok": True, "load": load, "synth": synth, "audio": audio,
                     "rtf": synth / 1000 / audio, "rss": peak})
    if not rows:
        print("Python bench failed:\n" + "\n".join(out.strip().splitlines()[-15:]))
        rows = [{"ok": False}]
    return rows


def cpu_name():
    try:
        import cpuinfo
        return cpuinfo.get_cpu_info().get("brand_raw", platform.processor())
    except Exception:
        return platform.processor() or platform.machine()


def summarize(rows):
    ok = [x for x in rows if x.get("ok")]
    out = {"ok": len(ok), "failed": len(rows) - len(ok)}
    for k in ("synth", "rtf", "load", "rss", "audio"):
        v = med(rows, k)
        if v is not None:
            out[k] = v
    if ok and all("user" in x for x in ok):
        out["cpu_per_wall"] = statistics.median([x["user"] / x["wall"] for x in ok])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--out", default="bench-out")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--python", action="store_true")
    ap.add_argument("--onnx", action="store_true", help="also bench --backend onnx")
    ap.add_argument("--label", default=platform.platform())
    ap.add_argument("--old-name", default="v0.2.1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    logical = psutil.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or logical
    info = {
        "label": a.label, "cpu": cpu_name(), "logical": logical, "physical": physical,
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "os": platform.platform(),
        "runs": a.runs, "extra_args": EXTRA_ARGS, "old_name": a.old_name, "text": TEXT,
    }
    lines = []
    p = lines.append
    p(f"## Benchmark: {a.label}")
    p("")
    p(f"- CPU: `{info['cpu']}` · logical={logical} physical={physical} · RAM={info['ram_gb']} GB")
    if EXTRA_ARGS:
        p(f"- Rust chạy với `{' '.join(EXTRA_ARGS)}` (đo đường CPU, không dùng GPU ảo của runner)")
    p(f"- OS: `{info['os']}` · runs={a.runs} (mỗi lượt Rust là 1 tiến trình mới, chạy xen kẽ cũ/mới)")
    p("")

    models = ("base", "q8", "onnx") if a.onnx else ("base", "q8")
    results = {}
    for model in models:
        for r in range(a.runs):
            for tag, binary in (("old", a.old), ("new", a.new)):
                wav = os.path.join(a.out, f"{tag}_{model}.wav")
                res = rust_once(binary, a.home, model, wav)
                results.setdefault((tag, model), []).append(res)
                print(f"{model} {tag} run{r}: {res}", flush=True)

    # SMT machines: the decode kernels default to one thread per physical core. Measure
    # the new build with one thread per logical CPU too, to pick the better default.
    smt = []
    if logical > physical:
        for model in ("base", "q8"):
            key = f"{model}·{logical} luồng"
            smt.append((model, key))
            for r in range(a.runs):
                res = rust_once(a.new, a.home, model, os.path.join(a.out, "smt.wav"),
                                extra_env={"VIENEU_KERNEL_THREADS": str(logical)})
                results.setdefault(("new", key), []).append(res)
                print(f"{key} run{r}: {res}", flush=True)

    p("| Model | Bản | Sinh giọng (ms) | RTF | Nạp (ms) | RAM đỉnh (MB) | User CPU / wall |")
    p("|---|---|---|---|---|---|---|")
    for model in models:
        for tag, name in (("old", a.old_name), ("new", "mới")):
            rows = results[(tag, model)]
            ok = [x for x in rows if x.get("ok")]
            ratio = (f"{statistics.median([x['user'] / x['wall'] for x in ok]):.2f}"
                     if ok else "–")
            p(f"| {model} | {name} | {fmt_cell(rows, 'synth', '')} | {fmt_cell(rows, 'rtf', '', 3)} "
              f"| {fmt_cell(rows, 'load', '')} | {fmt_cell(rows, 'rss', '')} | {ratio} |")
        o, n = med(results[("old", model)], "synth"), med(results[("new", model)], "synth")
        if o and n:
            p(f"| {model} | **tăng tốc** | **{o / n:.2f}×** | | | | |")
    for model, key in smt:
        rows = results[("new", key)]
        p(f"| {model} | mới, {logical} luồng (SMT) | {fmt_cell(rows, 'synth', '')} "
          f"| {fmt_cell(rows, 'rtf', '', 3)} | {fmt_cell(rows, 'load', '')} "
          f"| {fmt_cell(rows, 'rss', '')} | – |")

    py = None
    if a.python:
        py = python_bench(a.runs, os.path.join(a.out, "python_fp32.wav"))
        p(f"| fp32 | Python vieneu 3.8.7 | {fmt_cell(py, 'synth', '')} | {fmt_cell(py, 'rtf', '', 3)} "
          f"| {fmt_cell(py, 'load', '')} | {fmt_cell(py, 'rss', '')} | – |")

    p("")
    p(f"**So output (cùng `--seed 7`, {a.old_name} vs mới):**")
    diffs = {}
    for model in models:
        diffs[model] = wav_diff(os.path.join(a.out, f"old_{model}.wav"),
                                os.path.join(a.out, f"new_{model}.wav"))
        p(f"- {model}: {diffs[model]}")

    # Issue #2: constrained CPU (1 pinned core), Linux/Windows only.
    pinned = {}
    if platform.system() in ("Linux", "Windows"):
        p("")
        p("**Giới hạn 1 core (CPU affinity, kịch bản issue #2):**")
        p("")
        p("| Model | Bản | Sinh giọng (ms) | RTF | User CPU / wall |")
        p("|---|---|---|---|---|")
        for model in ("q8", "base", "onnx") if a.onnx else ("q8", "base"):
            for tag, binary, name in (("old", a.old, a.old_name), ("new", a.new, "mới")):
                res = rust_once(binary, a.home, model, os.path.join(a.out, "pin.wav"), cpu_list=[0])
                print(f"pinned {model} {tag}: {res}", flush=True)
                pinned[f"{tag}_{model}"] = summarize([res])
                if res.get("ok"):
                    p(f"| {model} | {name} | {res['synth']} | {res['rtf']:.3f} | {res['user'] / res['wall']:.2f} |")
                else:
                    p(f"| {model} | {name} | {res['status']} (>{TIMEOUT_S}s?) | – | – |")

    md = "\n".join(lines) + "\n"
    print("\n" + md)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    data = {
        "info": info,
        "results": {f"{t}_{m}": summarize(rows) for (t, m), rows in results.items()},
        "python": summarize(py) if py else None,
        "diffs": diffs,
        "pinned": pinned,
    }
    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    for junk in ("pin.wav", "smt.wav"):
        try:
            os.remove(os.path.join(a.out, junk))
        except OSError:
            pass
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(md)


if __name__ == "__main__":
    main()
