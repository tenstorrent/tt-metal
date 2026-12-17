"""t2080: how different the frames of two raw yuv420 clips are: mean abs difference of the luma over the clip, and
in the rail and reel regions (whole clip / at frames 17k / at the other frames).
Use: pair2080.py <nameA> <a.yuv> <nameB> <b.yuv>"""
import sys

import numpy as np

W, H = 1344, 768
FS = W * H * 3 // 2
REG = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}
na, pa, nb, pb = sys.argv[1:5]
a, b = np.memmap(pa, np.uint8, "r"), np.memmap(pb, np.uint8, "r")
fa, fb = a.size // FS, b.size // FS
n = min(fa, fb)
full, reg = [], {k: [] for k in REG}
for t in range(n):
    x = np.asarray(a[t * FS : t * FS + W * H]).reshape(H, W).astype(np.int16)
    y = np.asarray(b[t * FS : t * FS + W * H]).reshape(H, W).astype(np.int16)
    d = np.abs(x - y)
    full.append(float(d.mean()))
    for k, (x0, x1, y0, y1) in REG.items():
        reg[k].append(float(d[y0:y1, x0:x1].mean()))
full = np.array(full)
seam = (np.arange(n) % 17 == 0) & (np.arange(n) > 0)
same = fa == fb and bool(np.array_equal(a, b))
out = f"pair {na} vs {nb}: frames {fa}/{fb}, {'byte-equal' if same else 'differ'}; luma mean abs diff {full.mean():.3f} (max frame {full.max():.3f} at {int(full.argmax())})"
for k, v in reg.items():
    v = np.array(v)
    out += f"; {k} {v.mean():.3f} (17k {v[seam].mean():.3f}, other {v[~seam].mean():.3f})"
print(out)
