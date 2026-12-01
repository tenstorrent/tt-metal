#!/usr/bin/env python3
"""lines1064.py: narrow lines in the spatial power spectrum (a pattern locked to the pixel grid), task 1064, CPU only.

  lines1064.py MAPS_DIR TAG=CLIP ...

Mean power map of 256x256 Hann windows (128 px step, every 6th frame) saved as MAPS_DIR/TAG.npy; then, along the
horizontal and the vertical axis (the 5 rows or columns nearest the axis), every bin whose power is over 1.5 x the
median of the 6 bins around it: its frequency in cycles per pixel, its period in pixels and that factor.
"""
import os
import subprocess
import sys

if not sys.flags.isolated:
    os.execv(sys.executable, [sys.executable, "-I"] + sys.argv)

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectrum1064 import frames, power  # noqa: E402

maps = sys.argv[1]
os.makedirs(maps, exist_ok=True)
for spec in sys.argv[2:]:
    tag, _, path = spec.partition("=")
    out = os.path.join(maps, tag + ".npy")
    if not os.path.exists(out):
        g = frames(path)
        n, h, w = g.shape
        acc = np.zeros((256, 256))
        used = 0
        for t in range(0, n, 6):
            acc += power(np.stack([g[t, y:y + 256, x:x + 256] for y in range(0, h - 255, 128) for x in range(0, w - 255, 128)]))
            used += 1
        np.save(out + ".tmp.npy", acc / used)
        os.replace(out + ".tmp.npy", out)
    p = np.load(out)
    hor = p[[0, 1, 2, 254, 255], :129].mean(axis=0)   # power by horizontal frequency
    ver = p[:129, [0, 1, 2, 254, 255]].mean(axis=1)   # power by vertical frequency
    for name, a in (("horizontal", hor), ("vertical", ver)):
        peaks = []
        for k in range(6, 129):
            nb = [a[j] for j in (k - 3, k - 2, k + 2, k + 3, k - 4, k + 4) if 0 <= j <= 128]
            f = a[k] / float(np.median(nb))
            if f > 1.5:
                peaks.append("%.4f c/px (period %.2f px) x%.1f" % (k / 256, 256 / k, f))
        print(tag, name, "lines:", "; ".join(peaks) if peaks else "none", flush=True)
