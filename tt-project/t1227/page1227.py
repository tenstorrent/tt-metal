"""page1227.py <outputs folder>: write index.html there from what the folder holds, CPU only, no model.
Reads meas/lxd.jsonl and meas/lxz.jsonl (the device arms of blx04 jobs 426-477), meas/kept.jsonl (job 411), meas/first.jsonl, meas/ref-*.jsonl (the
CPU runs with the authors' code, ref1227.py) and an optional TEXT.html (the finding, put on top as it is). Each arm: its
numbers by RULE.txt (dark = more than 10 frames with mean luma under 0.85 x frame 0's), its stills, its clip, and the
clip beside the control with the change from the frame before x 8 under each."""
import html
import json
import sys
from pathlib import Path

X = Path(sys.argv[1])
ARMS = {
    "a-d": "device 1344x768, 158 frames: job 411's request again (two anchored pictures, no plain reference), every forward dense",
    "a-s": "device: the same with Sol attention on the last two forwards (ddss)",
    "pa-d": "device: a plain reference (the ex4 sheet) ahead of the two anchors, dense",
    "pa-s": "device: plain reference + two anchors, ddss",
    "fa-d": "device: the first picture also as a plain reference, then the two anchors, dense",
    "x2a-d": "device: two anchored pictures only, dense, on case ex2 (task 1115's pictures and prompt)",
    "p-d": "device: serving's 12-02 packing, the plain sheet alone, no anchor, dense",
    "p-s": "device: serving's 12-02 packing, the plain sheet alone, ddss",
    "da-d": "device: two anchored pictures only, dense, both ex4 pictures dimmed to the level the model renders at without anchors (every value times 0.5854)",
    "bx2a-d": "device: two anchored pictures only, dense, on case ex2 with both pictures raised to ex4's level (one gamma curve)",
    "sa-d": "device 448x256, 124 frames: two anchored pictures only, dense, the CPU run's pictures and noise (the device twin of ref-anchored)",
    "sp-d": "device 448x256, 124 frames: the two pictures as plain references, no anchor, dense (the device twin of ref-plain)",
    "fp-d": "device 1344x768, 158 frames: the two pictures as plain references, no anchor, dense",
    "f22a-d": "device 1344x768, 22 frames: two anchored pictures only, dense",
    "ha-d": "device 896x512, 124 frames: two anchored pictures only, dense",
    "f124a-d": "device 1344x768, 124 frames: two anchored pictures only, dense",
    "sl-d": "device 448x256, 158 frames: two anchored pictures only, dense",
    "ref-anchored": "CPU 448x256, 124 frames, fp32: the authors' Diffusers pipeline (workflow ref2va) with our anchored layout in place of its position ids",
    "ref-plain": "CPU 448x256, 124 frames, fp32: the authors' Diffusers pipeline, nothing edited (the two pictures as its own plain references)",
}


def rows(name):
    path = X / "meas" / name
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def token(clip):
    stem = Path(clip).stem
    return stem[4:-4] if stem.startswith("lxd-") else None


measured = {}
for r in rows("lxd.jsonl") + rows("lxz.jsonl"):
    if r["clip"].endswith(".yuv") and token(r["clip"]):
        measured[token(r["clip"])] = r
for path in sorted((X / "meas").glob("ref-*.jsonl")):
    if not path.stem.endswith("-first"):
        for r in rows(path.name):
            if r["clip"].endswith(".yuv"):
                measured[path.stem] = r
first = {r["token"]: r for name in ["first.jsonl", "lxz-first.jsonl"] + [p.name for p in sorted((X / "meas").glob("ref-*-first.jsonl"))] for r in rows(name)}
out = ["<!doctype html><meta charset='utf-8'><title>LightX2V reference clip with two anchored pictures: dark in the middle</title>",
       "<style>body{font:14px sans-serif;margin:16px;max-width:1400px}td,th{border:1px solid #999;padding:3px 6px;text-align:right}"
       "td.l,th.l{text-align:left}table{border-collapse:collapse}img,video{max-width:100%}h3{margin-top:28px}</style>",
       "<h2>LightX2V reference clip with two anchored pictures: dark in the middle (task 1227)</h2>"]
if (X / "TEXT.html").exists():
    out.append((X / "TEXT.html").read_text())
out.append("<p>Rule (RULE.txt): a clip is dark when more than 10 frames have a mean luma (Y, whole frame) under 0.85 x frame 0's. "
           "Numbers are from the lossless frames. Seed 44, the ex4 prompt and pictures unless said, base H3 reference model + LightX2V ref2v adapter, 4 forwards.</p>")
out.append("<table><tr><th class=l>arm</th><th class=l>what</th><th>frames</th><th>frame 0 Y</th><th>lowest Y (frame)</th><th>lowest / frame 0</th>"
           "<th>frames under 0.85 x</th><th>last frame Y</th><th>frame 0 vs first picture, PSNR-Y</th><th>verdict</th></tr>")
for k, what in ARMS.items():
    r = measured.get(k)
    if r:
        f = first.get(k, {}).get("first", {})
        out.append(f"<tr><td class=l>{k}</td><td class=l>{html.escape(what)}</td><td>{r['frames']}</td><td>{r['y0']}</td><td>{r['y_min']} ({r['at']})</td>"
                   f"<td>{r['min_over_y0']}</td><td>{r['under_0.85']} {r['runs_0.85'] or ''}</td><td>{r['y_last']}</td><td>{f.get('psnr_y', '')}</td>"
                   f"<td>{'dark' if r['dark'] else 'not dark'}</td></tr>")
out.append("</table>")
for k, what in ARMS.items():
    if k not in measured:
        continue
    out.append(f"<h3>{k}: {html.escape(what)}</h3>")
    for still in (f"look/strip-{k}.png", f"look/first-{k}.png", f"look/last-{k}.png"):
        if (X / still).exists():
            out.append(f"<p><img src='{still}'><br>{still}</p>")
    for clip, label in ((f"clips/pair-{k}.mp4", "beside the control (a-d), the change from the frame before x 8 under each"),
                        (f"clips/col-{k}.mp4", "the clip over its change from the frame before x 8"),
                        (f"clips/lxd-{k}-s44.mp4", "the clip (served recipe: x264 veryfast crf 17, no sharpen)"),
                        (f"clips/{k}-s44.mp4", "the clip (x264 veryfast crf 17)")):
        if (X / clip).exists():
            out.append(f"<p><video controls loop muted preload='none' src='{clip}'></video><br>{clip}: {label}</p>")
tmp = X / "index.html.tmp"
tmp.write_text("\n".join(out) + "\n")
tmp.rename(X / "index.html")
