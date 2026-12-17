"""Same-scene check (task 2075): correlation of each region's luma in a clip's first, middle and last frame with the
region in the reference clip's first frame.  A low value means the clip shows another scene or the region moves.
Use: same2075.py <ref.yuv> <clip.yuv> [more ...]"""
import sys
import numpy as np

w, h = 1344, 768
fs = w * h * 3 // 2
R = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}


def reg(p, t, r):
    mm = np.memmap(p, dtype=np.uint8, mode="r")
    y = np.asarray(mm[t * fs : t * fs + w * h]).reshape(h, w).astype(np.float32)
    x0, x1, y0, y1 = r
    return y[y0:y1, x0:x1]


ref = sys.argv[1]
for p in sys.argv[2:]:
    n = np.memmap(p, dtype=np.uint8, mode="r").size // fs
    out = []
    for k, r in R.items():
        a = reg(ref, 0, r)
        for t in (0, n // 2, n - 1):
            out.append(f"{k} f{t} {np.corrcoef(a.ravel(), reg(p, t, r).ravel())[0, 1]:.3f}")
    print(p.split("/")[-1], n, "frames; corr to ref f0:", "; ".join(out))
