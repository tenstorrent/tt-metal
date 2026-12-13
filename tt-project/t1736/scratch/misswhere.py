#!/usr/bin/env python3
"""Where and when a missed text line sits (task 1736, CPU only; a reading beside the rule's numbers, not the rule's own code).

flicker: as flicker1634c.py (672x384, absolute luma change frame to frame without the last 8 steps, mean over the 10% of
pixels that move least), here with ffmpeg's gray instead of its BT.601 from rgb24: per 3x3 cell the share of the still
mask, and the change on the mask by frame (the mean of each quarter of the clip, the five highest frames).
edge: detail1736.py's edge-scale detail at one frame per 3x3 cell.
misswhere.py flicker <clip.mp4> | misswhere.py edge <frame> <clip.mp4>
"""
import subprocess
import sys

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1736")
NAMES = [f"{r}-{c}" for r in ("top", "mid", "bot") for c in ("lef", "cen", "rig")]


def clip(path, w, h, sel=None):
    vf = (f"select='{sel}'," if sel else "") + f"scale={w}:{h},format=gray"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", vf, "-vsync", "0", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).astype(np.float32).reshape(-1, h, w)


def grid(a):
    h, w = a.shape
    return [float(a[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3].mean()) for r in range(3) for c in range(3)]


if sys.argv[1] == "flicker":
    y = clip(sys.argv[2], 672, 384)
    d = np.abs(np.diff(y, axis=0))[:-8]
    m = d.mean(0)
    still = m <= np.percentile(m, 10)
    per = d[:, still].mean(1)
    q = np.array_split(per, 4)
    top = np.argsort(per)[::-1][:5]
    print(f"{sys.argv[2].split('/')[-1]}: flicker on its own still 10% {per.mean():.3f}")
    print("  share of the still mask per cell %: " + "  ".join(f"{n} {100 * v * 9 / 9:.0f}" for n, v in zip(NAMES, np.array(grid(still.astype(np.float32))) / max(1e-9, sum(grid(still.astype(np.float32)))))))
    print("  by quarter of the clip (frames 1-59, 60-117, 118-176, 177-234): " + " / ".join(f"{x.mean():.2f}" for x in q))
    print("  five highest frames: " + ", ".join(f"f{int(i) + 1} {per[i]:.1f}" for i in top))
else:
    import detail1736
    n = int(sys.argv[2])
    y = clip(sys.argv[3], 1344, 768, f"eq(n\\,{n})")[0]
    h, w = y.shape
    cells = [detail1736.edge(y[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3]) for r in range(3) for c in range(3)]
    print(f"{sys.argv[3].split('/')[-1]} frame {n}: edge-scale whole {detail1736.edge(y):.2f} | " + "  ".join(f"{a} {v:.2f}" for a, v in zip(NAMES, cells)))
