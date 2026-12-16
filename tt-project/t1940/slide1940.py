"""Task 1940: is there a still 28-frame window in a clip? Per region and window start: the shimmer measure of shim.py
(second temporal difference of the 5x5 high-pass) and the motion (mean |frame difference| of the plain grey levels).
  python -I -B slide1940.py <clip.mp4> [step]"""
import sys

import numpy as np

CLIP, STEP = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
sys.argv = sys.argv[:1]
sys.path.insert(0, "/home/smarton/relayer-momo/tools")
from regflick import box5, frames  # noqa: E402

REG = {"sweater": (400, 470, 200, 130), "mouth": (590, 250, 180, 120), "wall": (980, 120, 200, 130)}
rows = {}
for r, (x, y, w, h) in REG.items():
    f = frames(CLIP, x, y, w, h)
    hp = f - box5(f)
    n = f.shape[0]
    for a in list(range(0, n - 28, STEP)) + [n - 28]:
        d2 = float(np.abs(hp[a:a + 26] - 2 * hp[a + 1:a + 27] + hp[a + 2:a + 28]).mean() / 2)
        mo = float(np.abs(f[a + 1:a + 28] - f[a:a + 27]).mean())
        rows.setdefault(a, []).append("%s d2 %.3f motion %.2f" % (r, d2, mo))
print(CLIP.split("/")[-1], n, "frames")
for a in sorted(rows):
    print("%3d:%3d  " % (a, a + 28) + "   ".join(rows[a]))
