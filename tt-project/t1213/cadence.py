#!/usr/bin/env python3
"""cadence.py NAME SIZE CLIP ...: the n mod 8 line of RULE.txt for each clip (task 1213). Run as python3 -I -B.
CLIP is a raw yuv420p .yuv of SIZE, a PNG pattern (frames/%04d.png) or an mp4. Uses task 1205's pops.py (read-only)."""
import importlib.util, json, sys
import numpy as np
spec = importlib.util.spec_from_file_location("pops", "/home/smarton/fasth3/private/lx-fl-pops/repro/pops.py")
pops = importlib.util.module_from_spec(spec); spec.loader.exec_module(pops)


def line(d, n, m):
    by = [float(np.median(d[n % m == r])) for r in range(m)]
    return by, min(by) / max(by)


def main():
    name, size = sys.argv[1], sys.argv[2]
    pops.SIZE = size
    for clip in sys.argv[3:]:
        y = pops.frames(clip)
        d = np.abs(y[1:] - y[:-1]).mean((1, 2))
        n = np.arange(1, len(y))
        by, r8 = line(d, n, 8)
        _, r7 = line(d, n, 7)
        _, r9 = line(d, n, 9)
        ref = pops.measure(clip)["by_mod8"]
        assert all(abs(a - b) < 0.006 for a, b in zip(ref, by)), (ref, by)   # the same line as pops.py's own
        # reading aid: d over the median of its 8 neighbours, then the same line
        e = np.array([d[i] / max(np.median(np.r_[d[max(0, i - 4):i], d[i + 1:i + 5]]), 1e-6) for i in range(len(d))])
        bye, re_ = line(e, n, 8)
        rec = {"name": name, "clip": clip, "frames": int(len(y)), "groups": int((len(y) - 1) // 8),
               "samples": [int((n % 8 == r).sum()) for r in range(8)], "median": round(float(np.median(d)), 3),
               "by_mod8": [round(b, 3) for b in by], "R": round(r8, 3), "R7": round(r7, 3), "R9": round(r9, 3),
               "low": [int(i) for i in np.argsort(by)[:2]], "norm_by_mod8": [round(b, 2) for b in bye], "Rnorm": round(re_, 3),
               "d": [round(float(x), 3) for x in d]}
        print("CAD " + json.dumps(rec))


main()
