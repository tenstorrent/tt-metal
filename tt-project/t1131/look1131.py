#!/usr/bin/env python3
"""look1131.py OUTDIR TAG CLIP [CLIP...]: the look standard of task 1131 for a set of clips of one seed (same start noise).
Writes in OUTDIR:
  TAG-diff-<window>.jpg   |f[n+1]-f[n]| x6 (luma) in the static windows, 8 consecutive frames at 48, 120, 200, a row a clip
  TAG-tcrop-<region>.jpg  256 px textured regions, 8 consecutive frames from 120, shown 2x on the sheet (open at 200% for 4x)
  TAG-map.jpg             mean |f[n+1]-f[n]| over frames 24..last, whole frame, x20, a panel a clip (tile patterns show here)
  TAG-series.txt          per frame: mean |f[n+1]-f[n]| (mean step removed) in each window, a column a clip (pulses show here)
Prints a line a clip: static text / leaves (first.py's measure), their first and second half, and the per-frame p10/p50/p90."""
import json, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

WIN = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}
REG = {"text": (1118, 268, 256), "leaves": (0, 238, 256)}
if os.environ.get("T1131_WIN"):  # another cell's windows (RULE-text.txt), as pick1131.py prints them
    WIN = {k: tuple(v) for k, v in json.loads(os.environ["T1131_WIN"]).items()}
    REG = {k: tuple(v) for k, v in json.loads(os.environ["T1131_REG"]).items()}
out, tag, clips = sys.argv[1], sys.argv[2], sys.argv[3:]


def load(c):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", c],
                       capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    gray = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return v, np.frombuffer(gray, np.uint8).reshape(-1, h, w).astype(np.float32)


def name(c):
    return c.split("/")[-1].rsplit(".", 1)[0]


vids = [(name(c),) + load(c) for c in clips]
series = {}
for n, v, y in vids:
    parts = []
    for wn, (x0, y0, S) in WIN.items():
        win = y[24:, y0:y0 + S, x0:x0 + S]
        d = win[1:] - win[:-1]
        d = np.abs(d - d.mean((1, 2), keepdims=True)).mean((1, 2))
        series[(n, wn)] = d
        h = len(d) // 2
        parts.append("%s %.2f (first half %.2f, second %.2f; frames p10 %.2f p50 %.2f p90 %.2f max %.2f)" % (
            wn, d.mean(), d[:h].mean(), d[h:].mean(), *np.percentile(d, (10, 50, 90)), d.max()))
    print("%-34s %df | static %s" % (n[:34], len(y), " | ".join(parts)), flush=True)

with open("%s/%s-series.txt" % (out, tag), "w") as f:
    f.write("frame " + " ".join("%s:%s" % k for k in series) + "\n")
    L = min(len(s) for s in series.values())
    for i in range(L):
        f.write("%d " % (i + 24) + " ".join("%.2f" % s[i] for s in series.values()) + "\n")


def sheet(rows, path):
    im = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
    yy = 0
    for r in rows:
        im.paste(r, (0, yy))
        yy += r.height
    im.save(path, quality=92)


for wn, (x0, y0, S) in WIN.items():
    rows = []
    for n, v, y in vids:
        for st in (48, 120, 200):
            row = Image.new("RGB", (8 * S, S + 14), "white")
            ImageDraw.Draw(row).text((3, 1), "%s  |f[n+1]-f[n]| x6  frames %d..%d  window %s (%d,%d,%d)" % (n, st, st + 7, wn, x0, y0, S), fill="black")
            for k in range(8):
                d = np.clip(np.abs(y[st + k + 1, y0:y0 + S, x0:x0 + S] - y[st + k, y0:y0 + S, x0:x0 + S]) * 6, 0, 255).astype(np.uint8)
                row.paste(Image.fromarray(d).convert("RGB"), (k * S, 14))
            rows.append(row)
    sheet(rows, "%s/%s-diff-%s.jpg" % (out, tag, wn))

for rn, (x0, y0, S) in REG.items():
    rows = []
    for n, v, y in vids:
        row = Image.new("RGB", (8 * S * 2, S * 2 + 14), "white")
        ImageDraw.Draw(row).text((3, 1), "%s  frames 120..127  region %s (%d,%d,%d) 2x nearest (view at 200%% for 4x)" % (n, rn, x0, y0, S), fill="black")
        for k in range(8):
            row.paste(Image.fromarray(v[120 + k, y0:y0 + S, x0:x0 + S]).resize((S * 2, S * 2), Image.NEAREST), (k * S * 2, 14))
        rows.append(row)
    sheet(rows, "%s/%s-tcrop-%s.jpg" % (out, tag, rn))

rows = []
for n, v, y in vids:
    m = np.abs(y[25:] - y[24:-1]).mean(0)
    row = Image.new("RGB", (m.shape[1], m.shape[0] + 14), "white")
    ImageDraw.Draw(row).text((3, 1), "%s  mean |f[n+1]-f[n]| frames 24..last, x20 (white = 12.75 grey levels)" % n, fill="black")
    row.paste(Image.fromarray(np.clip(m * 20, 0, 255).astype(np.uint8)).convert("RGB"), (0, 14))
    rows.append(row)
sheet(rows, "%s/%s-map.jpg" % (out, tag))
