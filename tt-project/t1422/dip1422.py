#!/usr/bin/env python3
"""dip1422.py SERIES.txt [FRAMES_OUT_PREFIX]: task #1430's fast-blur dip measure on series.py's per-frame band c
(sharp-chili/series.py with QUILL=<window> FRS=0-242): for each clip the deepest 4-frame dip of band c against the
8 frames after it (mean c[f:f+4] / mean c[f+4:f+12] - 1, f from 8, clear of the start-picture anchor) with its
first frame, and the count of separate dips over 10 % a clip (deepest first, 12 frames apart). Only between arms of
one request from the same noise, and always beside 2x head crops. Run with python -I."""
import sys

rows, lab = {}, None
for ln in open(sys.argv[1]):
    if ln.startswith("  c "):
        rows[lab] = [float(v) for v in ln.split()[1:]]
    elif not ln.startswith("  ") and ln.strip() and "=" not in ln and "DONE" not in ln:
        lab = ln.strip()
for lab, c in rows.items():
    n = len(c)
    d = {f: (sum(c[f:f + 4]) / 4) / (sum(c[f + 4:f + 12]) / 8) - 1 for f in range(8, n - 12)}
    left, dips = dict(d), []
    while left:
        f = min(left, key=left.get)
        if left[f] > -0.10:
            break
        dips.append((f, left[f]))
        left = {g: v for g, v in left.items() if abs(g - f) >= 12}
    f0 = min(d, key=d.get)
    mean = sum(c[8:]) / (n - 8)
    print(f"{lab:34s} frames {n} mean c {mean:.3f}  deepest dip {100 * d[f0]:+.1f} % at frames {f0}-{f0 + 3} "
          f"({sum(c[f0:f0 + 4]) / 4:.2f} against {sum(c[f0 + 4:f0 + 12]) / 8:.2f})  dips over 10 %: {len(dips)}"
          + ("" if not dips else " at " + ", ".join(f"{f} ({100 * v:+.0f} %)" for f, v in sorted(dips))))
    if len(sys.argv) > 2:
        open(f"{sys.argv[2]}{lab.replace(' ', '_')}.frames", "w").write(f"{f0 + 1},{f0 + 2},{f0 + 6},{f0 + 10}\n")
