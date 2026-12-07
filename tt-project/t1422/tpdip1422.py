#!/usr/bin/env python3
"""tpdip1422.py PICTURE.png YUV...: the head dip D of frames 1-8 (task #1431's measure R1) on lossless frames.
shift() and dip() are copied unchanged from tt-project/t1431/measure1431.py (HEAD from t1324/measure1324.py), so
nothing of task 1431 is imported or written: the head window x 240 y 328 w 224 h 208 of the clip's own frame 0 (and,
beside it, of the start picture) is followed over frames 1..12 by the best whole-pixel match within +-24 px;
dy > 0 is down; D = largest dy over frames 1..8, D12 over 1..12. One JSON line a clip. Run with python -I."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

W, H = 1344, 768
HEAD = (240, 328, 224, 208)  # x, y, w, h


def shift(a0, yt, x0, y0, r=24):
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
    return [best[1], best[2]]


def dip(frames, a0=None):
    x0, y0, w, h = HEAD
    a0 = frames[0][y0 : y0 + h, x0 : x0 + w] if a0 is None else a0
    sh = {t: shift(a0, frames[t], x0, y0) for t in range(1, 13)}
    return {"D": max(0, max(sh[t][1] for t in range(1, 9))), "D12": max(0, max(sh[t][1] for t in range(1, 13))),
            "dy": [sh[t][1] for t in sh], "edge": any(abs(v) == 24 for t in sh for v in sh[t])}  # fmt: skip


# the start picture as task 1431 reads it (measure1431.py grey(PIC, "scale=W:H:flags=bicubic"))
raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", sys.argv[1], "-map", "0:v:0", "-vf",
                      f"scale={W}:{H}:flags=bicubic", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                     capture_output=True, check=True).stdout  # fmt: skip
pic = np.frombuffer(raw, np.uint8).reshape(-1, H, W)[0].astype(np.float32)
x0, y0, w, h = HEAD
for y in sys.argv[2:]:
    with open(y, "rb") as f:
        lo = np.frombuffer(f.read(13 * W * H * 3 // 2), np.uint8).reshape(13, H * 3 // 2, W)[:, :H].astype(np.float32)
    fr = list(lo)
    print(json.dumps({"name": Path(y).stem, "own": dip(fr), "picture": dip(fr, pic[y0 : y0 + h, x0 : x0 + w])}), flush=True)
