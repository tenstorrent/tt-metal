#!/usr/bin/env python3
"""Proposal pairs for a text cell from the look pages' frames: base left, arm right, labelled, 1280 px wide.

  pairtext1669.py <frames dir> <out dir> <seed> [<seed> ...]

<frames dir> holds `page-s<seed>-f<frame>.png` (1280x732: the labelled colour pair on top, the difference under).
One jpg a seed: the pair of frames 0, 8, 24 and 120, top to bottom, each under a bar with seed and frame.
"""
import os
import sys

from PIL import Image, ImageDraw

BAR = 18
FRAMES = (0, 8, 24, 120)


def main():
    src, dest = sys.argv[1:3]
    os.makedirs(dest, exist_ok=True)
    for seed in sys.argv[3:]:
        rows = []
        for f in FRAMES:
            page = Image.open(os.path.join(src, f"page-s{seed}-f{f}.png")).convert("RGB")
            pair = page.crop((0, 0, page.size[0], page.size[1] // 2))
            row = Image.new("RGB", (pair.size[0], pair.size[1] + BAR), "black")
            ImageDraw.Draw(row).text(
                (4, 3), f"seed {seed}  frame {f}  base (left)  |  factored to_qkv only (right)", fill="white"
            )
            row.paste(pair, (0, BAR))
            rows.append(row)
        sheet = Image.new("RGB", (rows[0].size[0], sum(r.size[1] for r in rows)))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y))
            y += r.size[1]
        out = os.path.join(dest, f"PAIR-fl1669a-qkv-vs-fl1669a-base-text-s{seed}.jpg")
        sheet.save(out, quality=82)
        print(out, sheet.size, os.path.getsize(out))


if __name__ == "__main__":
    main()
