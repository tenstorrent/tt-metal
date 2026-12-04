"""Task 1303: the step at each frame phase around a 17-frame decode seam, over the local step, per arm.

Phase p is the pair of frames (17k+p, 17k+p+1); p = -1 is the pair that enters the 5-frame zone, p = 0..3 are
inside it, p = 4 leaves it (inner seams only). 'local' is the mean of the 12 pairs before p = -1.
Inner seams: median over all seams of all clips of the arm. End: median over the arm's clips.
Usage: python -I phase.py <full_steps.jsonl>
"""
import json
import sys

import numpy as np

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
P = list(range(-3, 8))
inner, end = {}, {}
for r in rows:
    st = np.array(r["steps"])
    n = (r["frames"] - 5) // 17
    for k in range(1, n + 1):
        local = st[17 * k - 13 : 17 * k - 1].mean()
        prof = [st[17 * k + p] / local if 17 * k + p < len(st) else np.nan for p in P]
        (end if k == n else inner).setdefault(r["arm"], []).append(prof)
print("phase:                   " + " ".join(f"{p:5d}" for p in P))
for name, d in (("inner seams", inner), ("clip end", end)):
    for arm in sorted(d):
        a = np.array(d[arm])
        med = np.nanmedian(a, axis=0) if name == "inner seams" else [np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any() else np.nan for c in a.T]
        print(f"{name:<11} {arm:<27} n={len(a):3d} " + " ".join("     " if np.isnan(x) else f"{x:5.2f}" for x in med))
