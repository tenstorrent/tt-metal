"""Task 1940: the owner's agent's shim.py (/home/smarton/relayer-momo/tools/shim.py, read only) with the end window
settable, for clips that are not 243 frames long (the 5 s twin, a tail-only decode). Same regions, same measure.

  SHIM_WIN=a:b   the end-pose window as frame indices (default 215:243, as shim.py); a negative a with an empty b
                 (-28:) is the last 28 frames of each clip
  SHIM_REF=clip  also print, per region, the mean |grey-level difference| of the window against the same number of
                 last frames of this clip (the device clip), as a check that both show the same picture
  python -I -B shim1940.py <clip.mp4>...     (ffmpeg on PATH; the tools' regflick.py is imported, not copied)
"""
import os
import sys

import numpy as np

CLIPS = sys.argv[1:]  # regflick empties sys.argv when imported
sys.argv = sys.argv[:1]
sys.path.insert(0, "/home/smarton/relayer-momo/tools")
from regflick import box5, frames  # noqa: E402

REG = {"sweater": (400, 470, 200, 130), "mouth": (590, 250, 180, 120), "wall": (980, 120, 200, 130), "hair": (470, 330, 110, 130)}
WIN = os.environ.get("SHIM_WIN", "215:243")
REF = os.environ.get("SHIM_REF", "")


def d2(hp):
    return float(np.abs(hp[:-2] - 2 * hp[1:-1] + hp[2:]).mean() / 2)


def window(n):
    a, b = WIN.split(":")
    a = int(a)
    return (n + a, n) if a < 0 else (a, int(b))


print("clip".ljust(34), *("%13s%13s" % (r + " end", "whole") for r in REG), "  window", "  |diff| to ref end" if REF else "")
for path in CLIPS:
    out, dif = [], []
    for r, (x, y, w, h) in REG.items():
        f = frames(path, x, y, w, h)
        lo, hi = window(f.shape[0])
        hp = f - box5(f)
        out.append("%13.3f%13.3f" % (d2(hp[lo:hi]), d2(hp)))
        if REF:
            g = frames(REF, x, y, w, h)
            dif.append("%.2f" % float(np.abs(f[lo:hi] - g[g.shape[0] - (hi - lo):]).mean()))
    print(path.split("/")[-1].ljust(34), *out, "  %d:%d of %d" % (lo, hi, f.shape[0]), "  " + " ".join(dif) if REF else "")
