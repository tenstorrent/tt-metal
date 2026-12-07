#!/usr/bin/env python3
"""look1441.py OUT.png START.png F,F,... TAG=PATH.yuv ...: task 1441's look sheet (a copy of task 1418's lookx1418.py). One row a clip (1344x768 yuv420p):
the start picture, then each named frame, all at one-third size."""
import sys
import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
FS = W * H * 3 // 2
TW, TH = W // 3, H // 3


def rgb(path, i):
    with open(path, "rb") as f:
        f.seek(FS * i)
        b = np.frombuffer(f.read(FS), np.uint8)
    y = b[:W * H].reshape(H, W).astype(np.float32)
    u = b[W * H:W * H * 5 // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    v = b[W * H * 5 // 4:].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    y = (y - 16) * 255 / 219
    r, g, bl = y + 1.5748 * v * 255 / 224, y - (0.1873 * u + 0.4681 * v) * 255 / 224, y + 1.8556 * u * 255 / 224
    return Image.fromarray(np.clip(np.stack([r, g, bl], -1), 0, 255).astype(np.uint8))


out, start, frames = sys.argv[1], Image.open(sys.argv[2]).convert("RGB"), [int(f) for f in sys.argv[3].split(",")]
clips = [a.split("=", 1) for a in sys.argv[4:]]
sheet = Image.new("RGB", (TW * (len(frames) + 1), (TH + 14) * len(clips)))
draw = ImageDraw.Draw(sheet)
for r, (tag, path) in enumerate(clips):
    cells = [("start picture", start)] + [(f"{tag} frame {f}", rgb(path, f)) for f in frames]
    for c, (label, im) in enumerate(cells):
        sheet.paste(im.resize((TW, TH), Image.LANCZOS), (c * TW, r * (TH + 14) + 14))
        draw.text((c * TW + 4, r * (TH + 14) + 2), label, fill=(255, 255, 0))
sheet.save(out)
