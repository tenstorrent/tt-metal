"""Task 1769: a 121-frame clip that holds a stage's frames 0, 8, 24, 120 at their own indexes (dark.py reads only those;
frames between repeat the earlier one). Last printed line: WxH of the frames.

mkred1769.py <frames.f4.npy> <out.yuv>            the job's 4 lossless frames of a stage
mkred1769.py <clip.yuv> <out.yuv> <W>x<H>         the same 4 frames taken from a lossless clip (the method's proof)
"""
import sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
if src.endswith(".npy"):
    f = np.load(src)
else:
    w, h = (int(x) for x in sys.argv[3].split("x"))
    m = np.memmap(src, dtype=np.uint8, mode="r").reshape(-1, h * 3 // 2, w)
    f = np.stack([m[i] for i in (0, 8, 24, 120)])
assert f.shape[0] == 4 and f.dtype == np.uint8, (f.shape, f.dtype)
hh = f.shape[1] * 2 // 3
with open(out, "wb") as o:
    for k, n in zip(range(4), (8, 16, 96, 1)):
        for _ in range(n):
            o.write(f[k].tobytes())
print("mean Y of frames 0, 8, 24, 120 (lossless):", [round(float(x[:hh].mean()), 3) for x in f])
print("%dx%d" % (f.shape[2], hh))
