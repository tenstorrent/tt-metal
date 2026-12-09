#!/usr/bin/env python3
"""Proposal pairs from a look page's chest sheet: base left, arm right, labelled, 1280 px wide.

  pairs1669.py <look dir> <arm name for the label> <out dir> [seed ...]

The sheet (`<case>-s<seed>-chest.png`, made by the picture rows) has three rows (start picture, base, arm) by three
columns (frames 8, 24, 120), each tile under an 18 px label bar. One png a seed: frame 8 pair over frame 24 pair.
"""
import glob
import os
import re
import sys

from PIL import Image, ImageDraw

BAR = 18
FRAMES = (8, 24, 120)


def tile(sheet, row, col):
    w, h = sheet.size[0] // 3, sheet.size[1] // 3
    return sheet.crop((col * w, row * h + BAR, (col + 1) * w, (row + 1) * h))


def pair(sheet, col, arm, seed, half=640):
    out = []
    for row, name in ((1, "base"), (2, arm)):
        t = tile(sheet, row, col)
        t = t.resize((half, round(t.size[1] * half / t.size[0])), Image.BICUBIC)
        page = Image.new("RGB", (half, t.size[1] + 22), "black")
        ImageDraw.Draw(page).text(
            (4, 5), f"{name}   seed {seed}   frame {FRAMES[col]}   (chest, same crop)", fill="white"
        )
        page.paste(t, (0, 22))
        out.append(page)
    both = Image.new("RGB", (2 * half, out[0].size[1]), "black")
    both.paste(out[0], (0, 0))
    both.paste(out[1], (half, 0))
    return both


def main():
    look, arm, dest = sys.argv[1:4]
    os.makedirs(dest, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(look, "*-chest.png"))):
        seed = re.search(r"-s(\d+)-chest\.png$", path).group(1)
        if sys.argv[4:] and seed not in sys.argv[4:]:
            continue
        sheet = Image.open(path).convert("RGB")
        rows = [pair(sheet, col, arm, seed) for col in (0, 1)]
        page = Image.new("RGB", (rows[0].size[0], sum(r.size[1] for r in rows)), "black")
        y = 0
        for r in rows:
            page.paste(r, (0, y))
            y += r.size[1]
        name = os.path.join(dest, f"PAIR-{os.path.basename(os.path.normpath(look + '/..'))}-s{seed}-chest.png")
        page.save(name)
        print(name, page.size)


if __name__ == "__main__":
    main()
