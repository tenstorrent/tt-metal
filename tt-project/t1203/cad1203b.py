# cad1203b.py: static-window flicker at full resolution on the lossless frames, by frame number (task #1203).
# cad1203.py reads the 336x192 grey readings, where a pulse in fine texture is averaged away; this one reads the
# rule's two 192 px windows straight from the yuv. Per arm, clip and window: mean |Y[n] - Y[n-1]| by n mod 8 over
# frames 24..242, the peak/floor of that row, and the mean over the first 16 and the last 16 transitions.
# Run through fasth3-cpu.
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure1203 as m

R, T = "/home/smarton/fasth3/data/t1203/out", "ex4s-n243-f4-e-s44"
for arm, lab in (("lx", "lxhc"), ("er", "erd")):
    for k, c in enumerate(m.clips_yuv([f"{R}/{lab}/{lab}-{T}-k{k}.yuv" for k in (1, 2, 3, 4)], False), 1):
        for name, (x, y, s) in m.WIN.items():
            w = c[:, y:y + s, x:x + s].astype(np.int16)
            d = np.abs(w[1:] - w[:-1]).mean((1, 2))            # d[i] = change into frame i+1
            n = np.arange(1, len(d) + 1)
            mid = n >= 24
            by = [d[mid & (n % 8 == r)].mean() for r in range(8)]
            print(f"{arm} clip {k} {name:9s} by n mod 8 (frames 24..242): {' '.join(f'{v:.2f}' for v in by)}"
                  f"  peak/floor {max(by) / min(by):.1f}  median {np.median(d[mid]):.2f}"
                  f"  first 16 {d[:16].mean():.2f}  last 16 {d[-16:].mean():.2f}")
        del c
