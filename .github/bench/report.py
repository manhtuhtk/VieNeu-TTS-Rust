"""Builds docs/bench/ from the bench artifacts: MP3 samples, README.md and index.html.

Usage: python report.py <artifacts dir> <out dir> [--commit SHA] [--run-url URL]

<artifacts dir> holds one folder per runner (bench-out of bench.py: results.json + WAVs).
Audio is converted with ffmpeg (mono MP3, 64 kbit/s) so the samples stay small in git.
"""

import argparse
import html
import json
import os
import shutil
import subprocess

# (results key, label) rows of each platform table, in display order.
ROWS = [
    ("python", "Python vieneu 3.8.7 · FP32 (ONNX)"),
    ("old_base", "{old} · base FP32"),
    ("new_base", "**mới** · base FP32"),
    ("old_q8", "{old} · q8 GGUF"),
    ("new_q8", "**mới** · q8 GGUF"),
    ("old_onnx", "{old} · base ONNX"),
    ("new_onnx", "**mới** · base ONNX"),
]
AUDIO = {
    "python": "python_fp32.wav",
    "old_base": "old_base.wav", "new_base": "new_base.wav",
    "old_q8": "old_q8.wav", "new_q8": "new_q8.wav",
    "old_onnx": "old_onnx.wav", "new_onnx": "new_onnx.wav",
}


def slug(label):
    return label.split(" ")[0]


def to_mp3(src, dst):
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-b:a", "64k", dst],
        check=True,
    )


def num(v, digits=0):
    return "–" if v is None else f"{v:,.{digits}f}"


def load(art_dir):
    plats = []
    for name in sorted(os.listdir(art_dir)):
        path = os.path.join(art_dir, name, "results.json")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data["dir"] = os.path.join(art_dir, name)
        data["slug"] = slug(data["info"]["label"])
        plats.append(data)
    order = ["linux-x64", "windows-x64", "linux-arm64", "macos-arm64"]
    plats.sort(key=lambda d: order.index(d["slug"]) if d["slug"] in order else 99)
    return plats


def rows_of(d):
    res = dict(d["results"])
    if d.get("python"):
        res["python"] = d["python"]
    old = d["info"].get("old_name", "v0.2.1")
    out = [(k, lbl.format(old=old), res[k]) for k, lbl in ROWS if k in res]
    for k, v in res.items():  # SMT variants (e.g. "new_base·4 luồng")
        if "·" in k:
            model, threads = k[4:].split("·", 1)
            out.append((k, f"mới · {model} · {threads} (SMT)", v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts")
    ap.add_argument("out")
    ap.add_argument("--commit", default="")
    ap.add_argument("--run-url", default="")
    a = ap.parse_args()

    plats = load(a.artifacts)
    if not plats:
        raise SystemExit("no results.json found")
    for d in plats:
        shutil.rmtree(os.path.join(a.out, d["slug"]), ignore_errors=True)
    os.makedirs(a.out, exist_ok=True)

    # Audio samples.
    for d in plats:
        dst_dir = os.path.join(a.out, d["slug"])
        os.makedirs(dst_dir, exist_ok=True)
        d["audio"] = {}
        for key, wav in AUDIO.items():
            src = os.path.join(d["dir"], wav)
            if os.path.isfile(src):
                mp3 = wav[:-4] + ".mp3"
                to_mp3(src, os.path.join(dst_dir, mp3))
                d["audio"][key] = f"{d['slug']}/{mp3}"

    text = plats[0]["info"]["text"]
    src_note = f"commit `{a.commit[:7]}`" if a.commit else "nhánh hiện tại"
    if a.run_url:
        src_note += f" · [log chạy]({a.run_url})"

    # ── README.md (GitHub renders it when browsing docs/bench/) ──
    md = ["# Benchmark & audio mẫu", "",
          f"Tự sinh bởi workflow **Benchmark** ({src_note}). "
          "Nghe trực tiếp trên trang: https://vuisme.github.io/VieNeu-TTS-Rust/bench/", "",
          f"Câu đọc (giọng *Hải Đăng*, `--seed 7`): “{text}”", "",
          "## Tóm tắt: thời gian sinh giọng (ms, trung vị, thấp hơn là tốt hơn)", "",
          "| Nền tảng | Python FP32 | base FP32 cũ → **mới** | q8 cũ → **mới** | ONNX cũ → **mới** |",
          "|---|---|---|---|---|"]
    for d in plats:
        r = d["results"]
        g = lambda k: (r.get(k) or {}).get("synth")
        py = (d.get("python") or {}).get("synth")
        md.append(
            f"| {d['slug']} | {num(py)} | {num(g('old_base'))} → **{num(g('new_base'))}** "
            f"| {num(g('old_q8'))} → **{num(g('new_q8'))}** "
            f"| {num(g('old_onnx'))} → **{num(g('new_onnx'))}** |"
        )
    md += ["", "## Thời gian nạp model (ms, trung vị)", "",
           "Python tính cả `import vieneu` và lần nạp đầu tiên trong một tiến trình (1 mẫu); "
           "Rust là thời gian nạp model do CLI in ra (`load=`), trung vị 3 lượt.", "",
           "| Nền tảng | Python FP32 | base FP32 cũ → **mới** | q8 cũ → **mới** | ONNX cũ → **mới** |",
           "|---|---|---|---|---|"]
    for d in plats:
        r = d["results"]
        g = lambda k: (r.get(k) or {}).get("load")
        py = (d.get("python") or {}).get("load")
        md.append(
            f"| {d['slug']} | {num(py)} | {num(g('old_base'))} → **{num(g('new_base'))}** "
            f"| {num(g('old_q8'))} → **{num(g('new_q8'))}** "
            f"| {num(g('old_onnx'))} → **{num(g('new_onnx'))}** |"
        )
    for d in plats:
        i = d["info"]
        md += ["", f"## {i['label']}", "",
               f"`{i['cpu']}` · {i['logical']} luồng / {i['physical']} nhân · RAM {i['ram_gb']} GB"
               + (f" · Rust chạy `{' '.join(i['extra_args'])}`" if i.get("extra_args") else ""),
               "", "| Bản | Sinh giọng (ms) | RTF | Nạp model (ms) | RAM đỉnh (MB) | Audio |",
               "|---|---|---|---|---|---|"]
        for key, label, v in rows_of(d):
            link = f"[▶ mp3]({d['audio'][key]})" if key in d.get("audio", {}) else ""
            md.append(f"| {label} | {num(v.get('synth'))} | {num(v.get('rtf'), 3)} "
                      f"| {num(v.get('load'))} | {num(v.get('rss'))} | {link} |")
        if d.get("pinned"):
            pin = d["pinned"]
            cells = []
            for m in ("q8", "base", "onnx"):
                o, n = pin.get(f"old_{m}", {}), pin.get(f"new_{m}", {})
                if o or n:
                    cells.append(f"{m} {num(o.get('synth'))} → **{num(n.get('synth'))}** ms")
            md += ["", "Ghim 1 core (kịch bản issue #2): " + " · ".join(cells)]
        md += ["", "So output cũ/mới: " + " · ".join(f"{k}: {v}" for k, v in d["diffs"].items())]
    md += ["", "> Cũ/mới khác nhau vài mẫu là bình thường: kernel mới cộng FP32 theo thứ tự khác, "
           "với q8 có thể làm lệch một lần lấy mẫu token nên độ dài audio khác chút."]
    with open(os.path.join(a.out, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    # ── index.html (GitHub Pages: audio players next to every row) ──
    e = html.escape
    body = []
    body.append("<table><thead><tr><th>Nền tảng</th><th>Python FP32</th><th>base FP32 cũ → mới</th>"
                "<th>q8 cũ → mới</th><th>ONNX cũ → mới</th></tr></thead><tbody>")
    for d in plats:
        r = d["results"]
        g = lambda k: (r.get(k) or {}).get("synth")
        py = (d.get("python") or {}).get("synth")
        body.append(
            f"<tr><td><a href='#{e(d['slug'])}'>{e(d['slug'])}</a></td><td>{num(py)}</td>"
            f"<td>{num(g('old_base'))} → <b>{num(g('new_base'))}</b></td>"
            f"<td>{num(g('old_q8'))} → <b>{num(g('new_q8'))}</b></td>"
            f"<td>{num(g('old_onnx'))} → <b>{num(g('new_onnx'))}</b></td></tr>")
    body.append("</tbody></table>")
    body.append("<h2>Thời gian nạp model (ms)</h2><p class='muted'>Python tính cả "
                "<code>import vieneu</code> và lần nạp đầu tiên (1 mẫu).</p>")
    body.append("<table><thead><tr><th>Nền tảng</th><th>Python FP32</th><th>base FP32 cũ → mới</th>"
                "<th>q8 cũ → mới</th><th>ONNX cũ → mới</th></tr></thead><tbody>")
    for d in plats:
        r = d["results"]
        g = lambda k: (r.get(k) or {}).get("load")
        py = (d.get("python") or {}).get("load")
        body.append(
            f"<tr><td>{e(d['slug'])}</td><td>{num(py)}</td>"
            f"<td>{num(g('old_base'))} → <b>{num(g('new_base'))}</b></td>"
            f"<td>{num(g('old_q8'))} → <b>{num(g('new_q8'))}</b></td>"
            f"<td>{num(g('old_onnx'))} → <b>{num(g('new_onnx'))}</b></td></tr>")
    body.append("</tbody></table>")
    for d in plats:
        i = d["info"]
        body.append(f"<h2 id='{e(d['slug'])}'>{e(i['label'])}</h2>")
        body.append(f"<p class='muted'><code>{e(i['cpu'])}</code> · {i['logical']} luồng / "
                    f"{i['physical']} nhân · RAM {i['ram_gb']} GB</p>")
        body.append("<table><thead><tr><th>Bản</th><th>Sinh giọng (ms)</th><th>RTF</th>"
                    "<th>Nạp (ms)</th><th>RAM (MB)</th><th>Nghe</th></tr></thead><tbody>")
        for key, label, v in rows_of(d):
            lbl = e(label).replace("**", "")
            if "mới" in label:
                lbl = f"<b>{lbl}</b>"
            src = d.get("audio", {}).get(key)
            player = (f"<audio controls preload='none' src='{e(src)}'></audio>" if src else "")
            body.append(f"<tr><td>{lbl}</td><td>{num(v.get('synth'))}</td>"
                        f"<td>{num(v.get('rtf'), 3)}</td><td>{num(v.get('load'))}</td>"
                        f"<td>{num(v.get('rss'))}</td>"
                        f"<td>{player}</td></tr>")
        body.append("</tbody></table>")
    page = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VieNeu-TTS-Rust · Benchmark &amp; audio mẫu</title>
<style>
body{{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#1c1c1e}}
h1{{font-size:1.6rem;margin-bottom:.2rem}} h2{{margin-top:2.2rem;font-size:1.2rem}}
table{{border-collapse:collapse;width:100%;margin:.6rem 0}}
th,td{{border-bottom:1px solid #e3e3e8;padding:.4rem .5rem;text-align:left;vertical-align:middle}}
th{{background:#f5f5f7;font-weight:600}} td:nth-child(n+2):not(:last-child){{font-variant-numeric:tabular-nums}}
audio{{height:32px;width:220px}} .muted{{color:#6e6e73}} code{{font-size:.9em}}
@media (prefers-color-scheme:dark){{body{{background:#111;color:#eee}}th{{background:#222}}th,td{{border-color:#333}}.muted{{color:#999}}}}
</style></head><body>
<h1>Benchmark &amp; audio mẫu</h1>
<p class="muted">Tự sinh bởi workflow Benchmark ({e(a.commit[:7]) or 'nhánh hiện tại'}).
Thời gian sinh giọng tính bằng ms (trung vị {plats[0]['info']['runs']} lượt, thấp hơn là tốt hơn).
<a href="../">← VieNeu-TTS-Rust Studio</a></p>
<p>Câu đọc (giọng <i>Hải Đăng</i>, <code>--seed 7</code>): “{e(text)}”</p>
{''.join(body)}
</body></html>
"""
    with open(os.path.join(a.out, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {a.out}: {len(plats)} platforms")


if __name__ == "__main__":
    main()
