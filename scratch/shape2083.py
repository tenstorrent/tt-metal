#!/usr/bin/env python3
"""t2083: shape of the change at the 17-frame marks on still regions (is frame 17k an outlier, or a step?)."""
import sys
import numpy as np

W, H = 1344, 768
FS = W * H * 3 // 2
REGIONS = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}
mm = np.memmap(sys.argv[1], dtype=np.uint8, mode="r")
n = mm.size // FS


def luma(i):
    return np.asarray(mm[i * FS : i * FS + W * H]).reshape(H, W).astype(np.float32)


for name, (x0, x1, y0, y1) in REGIONS.items():
    print(name)
    for k in (17, 34, 51, 119, 238):
        f = {i: luma(i)[y0:y1, x0:x1] for i in range(k - 4, min(k + 5, n))}
        d = lambda a, b: float(np.abs(f[a] - f[b]).mean()) if a in f and b in f else float("nan")
        print(
            f"  k={k}: consecutive",
            " ".join(f"{i}-{i+1}:{d(i, i+1):.2f}" for i in range(k - 4, k + 4)),
            f"| skip {k-1}-{k+1}:{d(k-1, k+1):.2f} {k-2}-{k}:{d(k-2, k):.2f} {k}-{k+2}:{d(k, k+2):.2f} {k-2}-{k+2}:{d(k-2,k+2):.2f}",
        )
