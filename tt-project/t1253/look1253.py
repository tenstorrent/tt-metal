#!/usr/bin/env python
"""t1253: sheets that show whether first.py's two flicker windows are still regions in a pair's clips (RULE-SHAPES iv).

  fasth3-cpu python -I look1253.py <tag> <frames> <W> <H>      (tag as under clips/, e.g. erosmax-5s-768x1344)

Writes crops/<tag>-s44-windows.png (both arms' frames 24, 48, 72, 96, last with the windows drawn; row 1 one pass,
row 2 two-pass) and crops/<tag>-s44-wincrops.png (the windows' own pixels: rows text one pass, text two-pass, leaves
one pass, leaves two-pass).
"""

import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1253")
from measure1253 import WINDOWS, X, decode, tiles  # noqa: E402

tag, n, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fr = [24, 48, 72, 96, n - 1]
sx, sy = w / 1344.0, h / 768.0
box = {k: (int(x0 * sx), int(y0 * sy), int(s * sx)) for k, (x0, y0, s) in WINDOWS.items()}  # first.py's scaling
arms = [decode(X / "clips" / f"{tag}-{a}-s44.mp4", "rgb24", w, h, fr) for a in ("one-pass-f6", "two-pass-f8")]
full = []
for a in arms:
    row = []
    for f in a:
        im = Image.fromarray(f)
        d = ImageDraw.Draw(im)
        for k, (x0, y0, s) in box.items():
            d.rectangle([x0, y0, x0 + s - 1, y0 + s - 1], outline=(255, 0, 0) if k == "text" else (0, 255, 0), width=4)
        row.append(np.asarray(im))
    full.append(row)
tw, th = (320, 320 * h // w) if w >= h else (240 * w // h, 240) if w < h else (240, 240)
tiles(full, tw, th, X / "crops" / f"{tag}-s44-windows.png")
rows = [[f[y0 : y0 + s, x0 : x0 + s] for f in a] for (x0, y0, s) in box.values() for a in arms]
tiles(rows, 200, 200, X / "crops" / f"{tag}-s44-wincrops.png")
print(tag, box)
