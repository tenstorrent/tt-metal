#!/usr/bin/env python3
"""pop1535.py PICTURE.png CLIP...: the start-pop measure of tt-project/t1535/RULE-pop.txt (task 1535, step 1).
A CLIP is an .mp4 export or a lossless .yuv (yuv420p 1344x768). Per clip one JSON line: for frames 0..8 the head
shift against the start picture (best whole-pixel match of the head window within +-40 px, dy > 0 is down), its
length, H2 / H8 (largest length over frames 1-2 / 1-8), the eye reading E_k (share of the two eye boxes, moved with
the head, darker than luma 70), O2 / O8 (largest |E_k - E_picture|), the largest one-frame step, and D24, the
downward dip of tt-project/t1422/tpdip1422.py (search +-24) for the check against the rows on record.
The clips are limited range: their Y is brought to full range first, as the picture is. Run with python -I."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

W, H = 1344, 768
HEAD = (240, 328, 224, 208)  # x, y, w, h
EYES = ((290, 416, 40, 34), (362, 416, 40, 34))
DARK = 70.0
N = 9  # frames 0..8


def ffmpeg(args):
    return subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "4"] + args, capture_output=True, check=True).stdout


def shift(a0, yt, x0, y0, r):  # tpdip1422.py's search, with the radius a parameter
    h, w = a0.shape
    best = None
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ys, xs = y0 + dy, x0 + dx
            if ys < 0 or xs < 0 or ys + h > yt.shape[0] or xs + w > yt.shape[1]:
                continue
            key = (float(np.mean((yt[ys : ys + h, xs : xs + w] - a0) ** 2)), dx * dx + dy * dy)
            if best is None or key < best[0]:
                best = (key, dx, dy)
    return [best[1], best[2]], best[0][0]


def eyes(img, dx=0, dy=0):
    px = [img[y + dy : y + dy + h, x + dx : x + dx + w] < DARK for x, y, w, h in EYES]
    return float(np.concatenate([p.ravel() for p in px]).mean())


def frames(path):
    if path.endswith(".yuv"):
        with open(path, "rb") as f:
            raw = f.read(N * W * H * 3 // 2)
    else:
        raw = ffmpeg(["-i", path, "-map", "0:v:0", "-frames:v", str(N), "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"])
    y = np.frombuffer(raw, np.uint8).reshape(N, H * 3 // 2, W)[:, :H].astype(np.float32)
    return np.clip((y - 16.0) * (255.0 / 219.0), 0.0, 255.0)


pic = np.frombuffer(ffmpeg(["-i", sys.argv[1], "-map", "0:v:0", "-vf", f"scale={W}:{H}:flags=bicubic", "-vsync", "0",
                            "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]), np.uint8).reshape(-1, H, W)[0].astype(np.float32)  # fmt: skip
x0, y0, w, h = HEAD
a0 = pic[y0 : y0 + h, x0 : x0 + w]
e_pic = eyes(pic)
for clip in sys.argv[2:]:
    fr = frames(clip)
    sh, mse = zip(*(shift(a0, fr[k], x0, y0, 40) for k in range(N)))
    ln = [float(np.hypot(*s)) for s in sh]
    e = [eyes(fr[k], *sh[k]) for k in range(N)]
    o = [abs(v - e_pic) for v in e]
    step = max(float(np.hypot(sh[k][0] - sh[k - 1][0], sh[k][1] - sh[k - 1][1])) for k in range(1, N))
    d24 = max(0, max(shift(a0, fr[k], x0, y0, 24)[0][1] for k in range(1, N)))
    print(json.dumps({"name": Path(clip).name, "shift": list(sh), "len": [round(v, 1) for v in ln],
                      "edge": any(abs(v) == 40 for s in sh[1:] for v in s), "H2": round(max(ln[1:3]), 1), "H8": round(max(ln[1:]), 1),
                      "E": [round(v, 3) for v in e], "E_picture": round(e_pic, 3), "O2": round(max(o[1:3]), 3), "O8": round(max(o[1:]), 3),
                      "step": round(step, 1), "D24": d24, "mse": [round(v, 1) for v in mse]}), flush=True)  # fmt: skip
