#!/usr/bin/env python3
"""flick1449.py <clip.mp4> ...: is the fix's higher still-pixel flicker more shimmer, or the same shimmer on a crisper
picture? Per clip and window (sign 1150,300,192; leaves 0,270,192; frames 24 on, luma as stored):
flicker (measure1431.flicker: mean |frame step - its window mean|), the window's contrast (std of luma), its edge
energy (mean |horizontal and vertical pixel step|) and flicker over each. Run through fasth3-cpu with python -I."""
import subprocess
import sys

import numpy as np

W, H = 1344, 768
WIN = {"sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192)}


def luma(path):
    raw = subprocess.run(
        [
            "/usr/bin/ffmpeg",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            path,
            "-vf",
            "extractplanes=y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


for path in sys.argv[1:]:
    g = luma(path)
    out = []
    for k, (x0, y0, w, h) in WIN.items():
        c = g[24:, y0 : y0 + h, x0 : x0 + w].astype(np.float32)
        d = c[1:] - c[:-1]
        fl = float(np.abs(d - d.mean((1, 2), keepdims=True)).mean())
        std = float(c.std((1, 2)).mean())
        edge = float((np.abs(np.diff(c, axis=2)).mean() + np.abs(np.diff(c, axis=1)).mean()) / 2)
        out.append(
            f"{k}: flicker {fl:.4f} contrast {std:.2f} edge {edge:.3f} flicker/contrast {fl / std:.5f} flicker/edge {fl / edge:.4f}"
        )
    print(path.rsplit("/", 1)[-1].replace(".mp4", ""), "|", " | ".join(out), flush=True)
