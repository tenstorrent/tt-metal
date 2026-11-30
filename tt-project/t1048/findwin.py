#!/usr/bin/env python3
"""findwin.py SHEET.png ROW CLIP: recover the look.py crop (x, y) of row ROW of a look.py sheet by matching its second tile
(frame 101, 96x96, 3x nearest) against frame 101 of CLIP. Prints the best (x, y) and the mean absolute error there."""
import subprocess, sys
import numpy as np
from PIL import Image

sheet, row, clip = sys.argv[1], int(sys.argv[2]), sys.argv[3]
S, Z = 96, 3
im = np.asarray(Image.open(sheet).convert("RGB"))
tile = im[row * S * Z:(row + 1) * S * Z:Z, S * Z:2 * S * Z:Z].astype(np.float32).mean(-1)
p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", clip], capture_output=True, text=True)
w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", "select=eq(n\\,101)", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True).stdout
f = np.frombuffer(raw, np.uint8).reshape(h, w, 3).astype(np.float32).mean(-1)
best = (1e9, 0, 0)
t8 = tile[::8, ::8]
for y in range(0, h - S + 1):
    for x in range(0, w - S + 1):
        e = np.abs(f[y:y + S:8, x:x + S:8] - t8).mean()
        if e < best[0]:
            best = (e, x, y)
e, x, y = best
print("clip %dx%d best x=%d y=%d coarse_mae=%.3f full_mae=%.3f" % (w, h, x, y, e, np.abs(f[y:y + S, x:x + S] - tile).mean()))
