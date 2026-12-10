#!/usr/bin/env python3
"""defect1659.py -- our device clip of arm lxr-fl beside the fp32 CPU reference's frames (task #1659).

Per frame: mean luma, hair-scale detail (mean |4-neighbour Laplacian| of luma), edge-scale detail (mean gradient
of the 4x box-reduced luma). Over the clip: temporal second difference of luma (mean |L[f-1] - 2 L[f] + L[f+1]| / 2),
a flicker and shimmer measure that smooth motion mostly cancels. Writes ROWS-defect.txt and a sheet
(reference | ours, whole frame reduced, then a 1:1 centre crop of each) under /home/smarton/fasth3/data/t1659/defect.
Run on the project host only through tt-project/harness/bin/fasth3-cpu.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "t1542"))
from read1542 import Clip  # noqa: E402

# The HyperFlow twin: DEFECT_REF, DEFECT_OURS, DEFECT_OUT and DEFECT_TAG (hfr-fl) name its pair.
REF = os.environ.get("DEFECT_REF", "/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/frames")
OURS = os.environ.get("DEFECT_OURS", "/home/smarton/fasth3/data/t1524/lxr-fl/frames.yuv")
OUT = os.environ.get("DEFECT_OUT", "/home/smarton/fasth3/data/t1659/defect")
TAG = os.environ.get("DEFECT_TAG", "lxr-fl")
ROWS = (0, 4, 8, 16, 24, 47, 64, 96, 120, 144, 200, 236, 242)
SHEET = (8, 24, 47, 120)


def hair(L):
    return float(np.abs(4 * L[1:-1, 1:-1] - L[:-2, 1:-1] - L[2:, 1:-1] - L[1:-1, :-2] - L[1:-1, 2:]).mean())


def edge(L):
    h, w = L.shape[0] // 4 * 4, L.shape[1] // 4 * 4
    s = L[:h, :w].reshape(h // 4, 4, w // 4, 4).mean((1, 3))
    return float(np.hypot(s[1:, :-1] - s[:-1, :-1], s[:-1, 1:] - s[:-1, :-1]).mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    ref, ours = Clip(REF), Clip(OURS)
    lines = ["frames: reference %d, ours %d" % (ref.n, ours.n),
             "frame: mean luma ref / ours | hair detail ref / ours (ours as %% of ref) | edge detail ref / ours (%%)"]
    for f in ROWS:
        a, b = ref.luma(f), ours.luma(f)
        lines.append("%4d: %6.1f / %6.1f | %5.2f / %5.2f (%3.0f%%) | %5.2f / %5.2f (%3.0f%%)" % (
            f, a.mean(), b.mean(), hair(a), hair(b), 100 * hair(b) / hair(a), edge(a), edge(b), 100 * edge(b) / edge(a)))
    lines.append("temporal second difference of luma (levels), by span of frames: ref / ours")
    for lo, hi in ((2, 24), (24, 64), (64, 144), (144, 200), (200, 241)):
        t = []
        for c in (ref, ours):
            v = [np.abs(c.luma(f - 1) - 2 * c.luma(f) + c.luma(f + 1)).mean() / 2 for f in range(lo, hi, 4)]
            t.append((float(np.mean(v)), float(np.max(v))))
        lines.append("  %3d-%3d: mean %5.2f / %5.2f | largest %5.2f / %5.2f" % (lo, hi, t[0][0], t[1][0], t[0][1], t[1][1]))
    with open(os.path.join(OUT, "ROWS-defect.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    fw, fh_, cw, ch = 560, 320, 400, 320
    sheet = Image.new("RGB", (2 * fw + 2 * cw, len(SHEET) * ch), "black")
    d = ImageDraw.Draw(sheet)
    for r, f in enumerate(SHEET):
        x = 0
        for name, c in (("reference", ref), ("ours", ours)):
            im = Image.fromarray(c.rgb(f).round().astype(np.uint8))
            sheet.paste(im.resize((fw, fh_), Image.LANCZOS), (x, r * ch))
            d.text((x + 6, r * ch + 4), "%s frame %d" % (name, f), fill="yellow")
            x += fw
        for name, c in (("reference", ref), ("ours", ours)):
            im = Image.fromarray(c.rgb(f).round().astype(np.uint8))
            x0, y0 = (im.width - cw) // 2, (im.height - ch) // 2
            sheet.paste(im.crop((x0, y0, x0 + cw, y0 + ch)), (x, r * ch))
            d.text((x + 6, r * ch + 4), "%s 1:1 centre, frame %d" % (name, f), fill="yellow")
            x += cw
    p = os.path.join(OUT, "sheet-ref-ours-%s.png" % TAG)
    sheet.save(p)
    print("wrote %s" % p)


if __name__ == "__main__":
    main()
