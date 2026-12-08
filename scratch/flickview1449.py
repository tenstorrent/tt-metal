#!/usr/bin/env python3
"""flickview1449.py OUT.png clip.mp4 ...: per clip one row: the sign window (1150,300,192) at frame 60, then
|frame step - its window mean| x 24 for frame steps 60-61, 61-62, 62-63 and its mean over frames 24 on x 48 (luma)."""
import subprocess
import sys

import numpy as np
from PIL import Image

W, H = 1344, 768
x0, y0, w, h = 1150, 300, 192, 192
rows = []
for path in sys.argv[2:]:
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout  # fmt: skip
    g = np.frombuffer(raw, np.uint8).reshape(-1, H, W)[:, y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    d = g[1:] - g[:-1]
    r = np.abs(d - d.mean((1, 2), keepdims=True))
    cells = [g[60]] + [np.clip(r[i] * 24, 0, 255) for i in (60, 61, 62)] + [np.clip(r[24:].mean(0) * 48, 0, 255)]
    rows.append(np.concatenate(cells, 1))
    print(path.rsplit("/", 1)[-1], "mean residue frames 24 on", round(float(r[24:].mean()), 4), flush=True)
Image.fromarray(np.concatenate(rows, 0).astype(np.uint8)).resize((5 * w * 2, len(rows) * h * 2), Image.NEAREST).save(
    sys.argv[1]
)
