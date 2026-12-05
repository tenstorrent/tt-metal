#!/usr/bin/env python3
"""Task 1333: whole-frame rows (pf/) against the MARGIN=16 re-read (pf16/), per clip: detail at 0/8/24/120 and flicker."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rejudge as rj

dd, fr, n = [], [], 0
worst = (0.0, "")
for name in sorted(os.listdir(os.path.join(rj.R, "pf16"))):
    if not name.endswith(".txt") or name.startswith("q7ah") or "-ex4fl-" not in name:
        continue  # q7ah's pf rows were margin rows already; chat clips are listed apart
    a, b = rj.read_pf(os.path.join(rj.R, "pf", name)), rj.read_pf(os.path.join(rj.R, "pf16", name))
    if not a or not b:
        continue
    n += 1
    for f in rj.FR:
        d = abs(a[0][f] - b[0][f])
        dd.append(d)
        if d > worst[0]:
            worst = (d, "%s frame %d" % (name, f))
    fr.append(b[1] / a[1])
print("own exports compared: %d clips; detail |margin - whole| mean %.3f, max %.2f (%s)" % (n, sum(dd) / len(dd), max(dd), worst[1]))
print("flicker margin / whole: mean %.3f, min %.3f, max %.3f" % (sum(fr) / len(fr), min(fr), max(fr)))
for stem in ("ttc", "soe", "oe4", "sem", "em4", "em"):
    a, b = rj.summarize(rj.arm_rows("pf", stem)), rj.summarize(rj.arm_rows("pf16", stem))
    if a and b:
        print("%-4s whole %.2f/%.2f/%.2f/%.2f fl %.3f | margin %.2f/%.2f/%.2f/%.2f fl %.3f" % (
            stem, a[0][0], a[0][8], a[0][24], a[0][120], a[1], b[0][0], b[0][8], b[0][24], b[0][120], b[1]))
