#!/usr/bin/env python3
"""look1513.py OUT_DIR TAG FRAMES NAME=CLIP...   (task 1513; python -I through fasth3-cpu; CPU only)

Sheets small enough to look at whole, from the exported clips (crops1437.py's crops are one very wide row):
  OUT_DIR/look-TAG-f<n>.png     a row per clip: eyes window and quill window of frame n, 4x nearest neighbour
  OUT_DIR/look-TAG-meandiff.png mean over the clip's frames 24..last of |Y[t]-Y[t-1]| x16 at half size, two clips a row,
                                with the two flicker windows (sign text 1150,300,192 and leaves 0,270,192) boxed
FRAMES is a comma list (8,24,96). The start picture's crops lead each frame sheet."""
import sys
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1437")
import crops1437 as c  # noqa: E402

PIC = "/home/smarton/chat-run/chili/ex4-first.jpg"


def main():
    out, tag, fr = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
    clips = [a.split("=", 1) for a in sys.argv[4:]]
    start = np.asarray(c.cover(Image.open(PIC).convert("RGB"), c.W, c.H))
    got = {n: c.frames(p, fr) for n, p in clips}
    for f in fr:
        rows = [c.hstack([c.cell(start[y : y + h, x : x + w], f"start picture {win}") for win, (x, y, w, h) in c.WINS.items()])]
        for n, _ in clips:
            rows.append(c.hstack([c.cell(got[n][f][y : y + h, x : x + w], f"{n} f{f} {win}") for win, (x, y, w, h) in c.WINS.items()]))
        c.vstack(rows).save(f"{out}/look-{tag}-f{f}.png")
    cells = []
    ys = {n: c.luma(p) for n, p in clips}
    last = min(len(y) for y in ys.values())  # every clip of a sheet on the same frames (a partial clip sets the window)
    for n, p in clips:
        y = ys[n][:last]
        m = np.abs(np.diff(y[24:], axis=0)).mean(0)
        im = Image.fromarray(np.clip(m * 16, 0, 255).astype(np.uint8)).convert("RGB")
        d = ImageDraw.Draw(im)
        for x0, y0, s in ((1150, 300, 192), (0, 270, 192)):
            d.rectangle((x0 // 2, y0 // 2, (x0 + s) // 2 - 1, (y0 + s) // 2 - 1), outline=(255, 64, 64))
        cells.append(c.cell(np.asarray(im), f"{n}: mean |Y[t]-Y[t-1]| f24..{last - 1}, x16 (frame mean {m.mean():.2f})", 1))
    rows = [c.hstack(cells[i : i + 2]) for i in range(0, len(cells), 2)]
    c.vstack(rows).save(f"{out}/look-{tag}-meandiff.png")
    print("look sheets written:", tag, ", ".join(n for n, _ in clips))


main()
