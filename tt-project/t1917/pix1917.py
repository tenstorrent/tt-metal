#!/usr/bin/env python3
"""pix1917.py (task 1917): the one pixel measure of every pixel row here, the measure of task 1908's pix1908.py:
luma PSNR per frame of a clip against the float32 CPU run's frames (PNG), peak 255, as the mean of the per-frame dB
over a span. A device clip is its raw decode (frames-<arm>.npy, I420: the Y plane); a CPU clip is a folder of PNG
frames, taken to studio-range luma with the matrix that fits frame 0 best. CPU only.
  pix1917.py <clip: frames-<arm>.npy or a PNG folder> <fp32 PNG folder> [label]"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

A, C = Path(sys.argv[1]), Path(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else A.name
KR = {"709": (0.2126, 0.7152, 0.0722), "601": (0.299, 0.587, 0.114)}


def luma(rgb, k):
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    return 16.0 + 219.0 * (k[0] * r + k[1] * g + k[2] * b) / 255.0


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255.0**2 / m)


def png(d, i):
    return np.asarray(Image.open(d / ("%04d.png" % i)).convert("RGB"))


n = len(list(C.glob("[0-9][0-9][0-9][0-9].png")))
if A.is_dir():
    k = "601"
    get = lambda i: luma(png(A, i), KR[k])  # noqa: E731
    n = min(n, len(list(A.glob("[0-9][0-9][0-9][0-9].png"))))
else:
    dev = np.load(A, mmap_mode="r")
    h = dev.shape[1] * 2 // 3
    k = max(KR, key=lambda m: psnr(luma(png(C, 0), KR[m]), dev[0, :h]))
    get = lambda i: dev[i, :h]  # noqa: E731
    n = min(n, dev.shape[0])
rows = []
for i in range(n):
    ref, x = luma(png(C, i), KR[k]), get(i)
    rows.append((psnr(x, ref), float(np.mean(x)) - float(ref.mean())))
r = np.array(rows)
print("%s: frames %d, luma matrix BT.%s; span: luma PSNR dB against the fp32 run | mean luma offset" % (label, n, k))
q = lambda f: int(round(n * f / 243))  # noqa: E731
for s, e in ((0, 1), (1, q(9)), (q(9), q(47)), (q(47), q(145)), (q(145), q(235)), (q(235), n - 1), (n - 1, n), (0, n)):
    if e > s:
        print("  %3d-%3d: %.2f | %+.2f" % (s, e - 1, *r[s:e].mean(0)))
print("  frames " + "  ".join("%d: %.2f" % (i, r[i, 0]) for i in (0, 8, 24, 60, 120, 180, 234, 242) if i < n))
