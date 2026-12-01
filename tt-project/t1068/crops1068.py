#!/usr/bin/env python3
"""Task 1068: full-size crops at frames 0, 40 and 80 for marking fur windows by an AI look on stills.

  crops1068.py rects RECTS.json OUTDIR    {"tag": [x0, y0, x1, y1]}: the crop with a 32 px grid labelled in frame px
  crops1068.py wins WINDOWS.json OUTDIR   {"tag": [[x, y], ...]}: the chosen 96 px windows drawn and numbered
Several clips per image (c0.png, c1.png, ...). Read-only on the clips.
"""
import json
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clips1068 import calib, clips  # noqa: E402
from stills1068 import grab, probe  # noqa: E402

IDX = [0, 40, 80]  # the measured segment: frames 0-80
WIN = 96
ML, MT = 28, 26  # margins for the y labels and the title + x labels


def row(tag, path, rect, wins):
    w, h, _ = probe(path)
    x0, y0, x1, y1 = max(rect[0], 0), max(rect[1], 0), min(rect[2], w), min(rect[3], h)
    fr = grab(path, IDX, w, h)
    cw, ch = x1 - x0, y1 - y0
    im = Image.new("RGB", (3 * (cw + ML), ch + MT), (40, 40, 40))
    d0 = ImageDraw.Draw(im)
    d0.text((2, 1), f"{tag}  {x0},{y0}-{x1},{y1}  f{IDX}", fill=(255, 255, 255))
    for k in range(3):
        c = Image.fromarray(fr[k][y0:y1, x0:x1]).convert("RGB")
        d = ImageDraw.Draw(c, "RGBA")
        ox = k * (cw + ML) + ML
        if wins is None:
            for gx in range(-(-x0 // 32) * 32, x1, 32):
                d.line([gx - x0, 0, gx - x0, ch], fill=(255, 255, 0, 150 if gx % 64 == 0 else 60))
                if gx % 64 == 0:
                    d0.text((ox + gx - x0 - 8, 13), str(gx), fill=(255, 255, 0))
            for gy in range(-(-y0 // 32) * 32, y1, 32):
                d.line([0, gy - y0, cw, gy - y0], fill=(255, 255, 0, 150 if gy % 64 == 0 else 60))
                if gy % 64 == 0:
                    d0.text((ox - ML + 2, MT + gy - y0 - 5), str(gy), fill=(255, 255, 0))
        else:
            for i, (x, y) in enumerate(wins):
                d.rectangle([x - x0, y - y0, x - x0 + WIN - 1, y - y0 + WIN - 1], outline=(255, 255, 0, 220))
                d.text((x - x0 + 3, y - y0 + 2), str(i), fill=(255, 255, 0, 255))
        im.paste(c, (ox, MT))
    return im


def main(mode, spec, out, maxh=1500):
    spec = json.load(open(spec))
    os.makedirs(out, exist_ok=True)
    rows, k = [], 0

    def flush():
        nonlocal rows, k
        if not rows:
            return
        im = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), (40, 40, 40))
        y = 0
        for r in rows:
            im.paste(r, (0, y))
            y += r.height
        im.save(f"{out}/c{k}.png")
        print(f"{out}/c{k}.png", im.size, flush=True)
        rows, k = [], k + 1

    for tag, _, _, _, path in clips() + [c for c in calib() if c[0] in spec]:
        if not spec.get(tag):
            continue
        if mode == "rects":
            r = row(tag, path, spec[tag], None)
        else:
            ws = spec[tag]
            rect = [min(x for x, _ in ws) - 40, min(y for _, y in ws) - 40,
                    max(x for x, _ in ws) + WIN + 40, max(y for _, y in ws) + WIN + 40]
            r = row(tag, path, rect, ws)
        if rows and sum(x.height for x in rows) + r.height > maxh:
            flush()
        rows.append(r)
    flush()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
