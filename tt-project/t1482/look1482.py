#!/usr/bin/env python3
"""look1482.py BASE.mp4 FIX.mp4 OUT_PREFIX FRAME...: difference pictures for the look that comes before the numbers.
Per frame k one PNG OUT_PREFIX-f<k>.png: base k | fix k | 8 x |fix - base| (RGB, half size). And OUT_PREFIX-join.png:
fix frame 0 | fix frame 1 | 8 x |fix 1 - fix 0| | 8 x |base 1 - base 0|. CPU only (run through harness/bin/fasth3-cpu)."""
import subprocess
import sys

import numpy as np
from PIL import Image

W, H = 1344, 768


def frames(mp4, ks):
    sel = "+".join(f"eq(n\\,{k})" for k in ks)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-vf", f"select='{sel}'", "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout  # fmt: skip
    a = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).astype(np.int16)
    assert len(a) == len(ks), (mp4, len(a), ks)
    return dict(zip(ks, a))


def half_size(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((W // 2, H // 2), Image.BICUBIC)


def row(cells, dst):
    sheet = Image.new("RGB", (len(cells) * W // 2, H // 2))
    for i, c in enumerate(cells):
        sheet.paste(half_size(c), (i * W // 2, 0))
    sheet.save(dst)
    print(dst, flush=True)


base, fix, out = sys.argv[1:4]
ks = sorted({0, 1, *map(int, sys.argv[4:])})
b, f = frames(base, ks), frames(fix, ks)
for k in map(int, sys.argv[4:]):
    row([b[k], f[k], 8 * np.abs(f[k] - b[k])], f"{out}-f{k}.png")
row([f[0], f[1], 8 * np.abs(f[1] - f[0]), 8 * np.abs(b[1] - b[0])], f"{out}-join.png")
