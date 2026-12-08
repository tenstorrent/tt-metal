#!/usr/bin/env python3
"""flickmap1449.py out.png a.mp4 b.mp4: where in the sign window the still-pixel flicker rises from clip a to clip b.
Per pixel the mean |frame step - its window mean| over frames 24 on (luma); panels: a's mean frame, a's map x200,
b's map x200, (b - a) x400 on mid-grey. Prints the rise on text edges against flat areas."""
import subprocess
import sys

import numpy as np
from PIL import Image

W, H = 1344, 768
x0, y0, w, h = 1150, 300, 192, 192


def load(path):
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
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)[24:, y0 : y0 + h, x0 : x0 + w].astype(np.float32)


out, a, b = sys.argv[1:4]
ga, gb = load(a), load(b)
maps = []
for g in (ga, gb):
    d = g[1:] - g[:-1]
    maps.append(np.abs(d - d.mean((1, 2), keepdims=True)).mean(0))
ma, mb = maps
mean = ga.mean(0)
gy, gx = np.gradient(mean)
edge = np.hypot(gx, gy)
hi = edge > np.percentile(edge, 75)
lo = edge < np.percentile(edge, 25)
print(
    f"{b.split('/')[-1][:-4]} against {a.split('/')[-1][:-4]}: all {ma.mean():.3f}->{mb.mean():.3f} ({mb.mean() / ma.mean() - 1:+.1%})"
    f" | text edges (top quarter by gradient) {ma[hi].mean():.3f}->{mb[hi].mean():.3f} ({mb[hi].mean() / ma[hi].mean() - 1:+.1%})"
    f" | flat areas (bottom quarter) {ma[lo].mean():.3f}->{mb[lo].mean():.3f} ({mb[lo].mean() / ma[lo].mean() - 1:+.1%})"
)
panels = [mean, ma * 200, mb * 200, 128 + (mb - ma) * 400]
img = np.concatenate([np.clip(p, 0, 255) for p in panels], 1).astype(np.uint8)
Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(out)
