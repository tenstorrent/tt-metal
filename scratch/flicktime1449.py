#!/usr/bin/env python3
"""flicktime1449.py clip.mp4 ...: the sign window's still-pixel flicker (mean |frame step - its window mean|, luma)
by frame range, with the window's mean luma and contrast, to tell a rise at the start from a rise all along."""
import subprocess
import sys

import numpy as np

W, H = 1344, 768
x0, y0, w, h = 1150, 300, 192, 192
for path in sys.argv[1:]:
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
    g = np.frombuffer(raw, np.uint8).reshape(-1, H, W)[:, y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    d = g[1:] - g[:-1]
    r = np.abs(d - d.mean((1, 2), keepdims=True)).mean((1, 2))
    parts = " ".join(
        f"{a}-{b}:{r[a:b].mean():.3f}" for a, b in ((0, 8), (8, 24), (24, 72), (72, 120), (120, 168), (168, len(r)))
    )
    print(path.split("/")[-1][:-4], parts, f"luma {g[24:].mean():.1f} std {g[24:].std((1, 2)).mean():.2f}")
