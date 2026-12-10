#!/usr/bin/env python3
"""flick1659.py -- is the higher temporal second difference of our lxr-fl device clip motion or flicker? (task #1659)

Frames 24-144 of the fp32 CPU reference and of our device clip: (a) second difference of the frame's MEAN luma
(brightness flicker; motion does not move it much), (b) the pixel second difference by frame number modulo 8 (a
chunk-join or latent-frame beat would show as one phase standing out), (c) the mean |frame difference| (motion size).
Run on the project host only through tt-project/harness/bin/fasth3-cpu.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "t1542"))
from read1542 import Clip  # noqa: E402

LO, HI = 24, 144
out = []
for name, path in (("reference", os.environ.get("DEFECT_REF", "/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/frames")),
                   ("ours", os.environ.get("DEFECT_OURS", "/home/smarton/fasth3/data/t1524/lxr-fl/frames.yuv"))):
    c = Clip(path)
    L = [c.luma(f)[::2, ::2] for f in range(LO - 1, HI + 1)]
    m = np.array([a.mean() for a in L])
    d2m = np.abs(m[:-2] - 2 * m[1:-1] + m[2:]) / 2
    d1 = np.array([np.abs(L[i + 1] - L[i]).mean() for i in range(len(L) - 1)])
    d2 = np.array([np.abs(L[i - 1] - 2 * L[i] + L[i + 1]).mean() / 2 for i in range(1, len(L) - 1)])
    ph = [float(d2[[i for i in range(len(d2)) if (LO + i) % 8 == p]].mean()) for p in range(8)]
    out.append("%-9s frames %d-%d: mean-luma second difference mean %.3f, largest %.3f | frame difference mean %.2f | "
               "pixel second difference mean %.2f, as %% of frame difference %.0f%% | by frame mod 8: %s"
               % (name, LO, HI, d2m.mean(), d2m.max(), d1.mean(), d2.mean(), 100 * d2.mean() / d1.mean(),
                  " ".join("%.2f" % v for v in ph)))
print("\n".join(out))
with open(os.path.join(os.environ.get("DEFECT_OUT", "/home/smarton/fasth3/data/t1659/defect"), "ROWS-flicker.txt"), "w") as fh:
    fh.write("\n".join(out) + "\n")
