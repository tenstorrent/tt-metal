# look1203c.py OUT_DIR [--pin]: the rule's two static windows around each join of both chains (task #1203), straight
# from the lossless frames (no encoder in the path; look1203b.sh's sheets come from x264-coded difference videos, whose
# B frames drop faint texture). Per join and window one sheet OUT_DIR/cmp-<raw|pin>-join<k>-<window>-lossless.png: rows
# = LightX2V before (clip k frames 231..242), LightX2V after (clip k+1 frames 1..12), h3-10eros before, h3-10eros
# after; each cell = |Y[n] - Y[n-1]| x 8 in the 192 px window. Prints each cell's mean (grey levels, full resolution).
# --pin applies serving's frame-0 pin and hand-off first. Run through fasth3-cpu.
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure1203 as m

R, T = "/home/smarton/fasth3/data/t1203/out", "ex4s-n243-f4-e-s44"
out, pin = sys.argv[1], "--pin" in sys.argv
tag = "pin" if pin else "raw"
rows = {}
for arm, lab in (("lx", "lxhc"), ("er", "erd")):
    keep = list(range(13)) + list(range(230, 243))
    v = [{n: c[n][:m.H].copy() for n in keep}
         for c in m.clips_yuv([f"{R}/{lab}/{lab}-{T}-k{k}.yuv" for k in (1, 2, 3, 4)], pin)]
    for k in (1, 2, 3):
        for name, (x, y, s) in m.WIN.items():
            def cells(c, frames):
                return [np.abs(v[c][n][y:y + s, x:x + s].astype(np.int16) - v[c][n - 1][y:y + s, x:x + s].astype(np.int16))
                        for n in frames]
            rows[(k, name, arm, "before")] = cells(k - 1, range(231, 243))
            rows[(k, name, arm, "after")] = cells(k, range(1, 13))
    del v
for k in (1, 2, 3):
    for name in m.WIN:
        sheet = []
        for arm in ("lx", "er"):
            for when in ("before", "after"):
                c = rows[(k, name, arm, when)]
                print(f"{tag} join {k} {name:9s} {arm} {when:6s} mean |d| per frame: {' '.join(f'{x.mean():.2f}' for x in c)}"
                      f"  row mean {np.mean([x.mean() for x in c]):.2f}")
                sheet.append(np.concatenate([np.clip(x * 8, 0, 255).astype(np.uint8) for x in c], 1))
        p = f"{out}/cmp-{tag}-join{k}-{name.split()[0]}-lossless.png"
        Image.fromarray(np.concatenate(sheet, 0)).save(p)
        print(p)
