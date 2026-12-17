"""Is the widest step of seam2054.py a tile seam or a scene edge? Per seed: the time-mean difference srv - ov64 (luma)
as a picture (x8 around mid grey), each column band's mean of q against the median, and for the widest border edges the
step of every 64-row piece beside the step of the as-served picture itself at the same place (a scene edge is tens of
grey levels in the picture and moves with the seed; a tile seam sits at a fixed column over a tile's height).
Run: fasth3-cpu python seamdiff2054.py 42 43 44"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


class s:  # seam2054.py's constants and its two functions, as they are (that reader runs on import)
    W, H, SEG, K, PAD = 1344, 768, 64, 4, 2
    BANDS = {"column": ((208, 256), (416, 464), (640, 672), (864, 896), (1088, 1120))}
    D = Path("/home/smarton/fasth3/data/t2054")

    @staticmethod
    def yuv(clip):
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
            capture_output=True,
            check=True,
        ).stdout
        assert len(raw) and len(raw) % (s.W * s.H * 3 // 2) == 0, (clip, len(raw))
        return np.frombuffer(raw, np.uint8).reshape(-1, s.W * s.H * 3 // 2)

    @staticmethod
    def steps(d):
        K, SEG = s.K, s.SEG
        c = np.cumsum(d, axis=2, dtype=np.float32)
        st = (c[:, :, 2 * K :] - c[:, :, K:-K]) / K - (c[:, :, K:-K] - c[:, :, : -2 * K]) / K
        f, h, w = st.shape
        return st[:, : h // SEG * SEG].reshape(f, h // SEG, SEG, w).mean(2)


OUT = s.D / "read" / "seam"
for seed in sys.argv[1:]:
    a, b = s.yuv(s.D / "out/j1" / ("clip-srv-s%s.mp4" % seed)), s.yuv(s.D / "out/j1" / ("clip-ov64-s%s.mp4" % seed))
    n = min(len(a), len(b))
    idx = list(range(0, n, 4))
    ya = a[idx, : s.W * s.H].reshape(-1, s.H, s.W).astype(np.float32)
    d = ya - b[idx, : s.W * s.H].reshape(-1, s.H, s.W).astype(np.float32)
    png = OUT / ("meandiff-s%s-x8.png" % seed)
    Image.fromarray(np.clip(128 + 8 * d.mean(0), 0, 255).astype(np.uint8)).save(png)
    m = np.abs(s.steps(d).mean(0))  # pieces x edges, the reader's measure
    own = np.abs(s.steps(ya).mean(0))  # the same step in the as-served picture itself
    q, med = m.mean(0), float(np.median(m.mean(0)))
    print("s%s mean-difference picture x8: %s | median of q over all edges %.3f" % (seed, png, med))
    for lo, hi in s.BANDS["column"]:
        e = np.arange(lo - s.PAD, hi + s.PAD + 1)
        k = int(e[q[e - s.K].argmax()])
        print(
            "s%s band %d-%d: mean q %.3f = %.2f x median | its widest edge %d|%d q %.3f | pieces' step there %s | picture's own step there %s"
            % (
                seed,
                lo,
                hi,
                q[e - s.K].mean(),
                q[e - s.K].mean() / med,
                k,
                k + 1,
                q[k - s.K],
                " ".join("%.1f" % v for v in m[:, k - s.K]),
                " ".join("%.0f" % v for v in own[:, k - s.K]),
            )
        )
    top = np.argsort(q)[::-1][:5]
    print(
        "s%s five widest edges anywhere (q): %s"
        % (seed, ", ".join("%d|%d %.3f" % (t + s.K, t + s.K + 1, q[t]) for t in top))
    )
