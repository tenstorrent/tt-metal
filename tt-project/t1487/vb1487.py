#!/usr/bin/env python3
"""vb1487.py: read the VBench rows of task 1487's score list and print each pair (arm | as-served twin) with the
V-1 line of RULE.txt's addendum of 05:26 PST 12-08 (the arm is not below its twin by more than 0.005 on a 0-1 scale,
0.5 on a 0-100 scale). Reads only. Run with python3 -I. Exit 0: every row is there; 1: a row is missing (named)."""
import json
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
PAIRS = [  # label, arm tag, as-served tag
    ("device ramp trim (commit 1)", "t1487-dev-on", "t1487-dev-off"),
    ("device picture gain (commit 2)", "t1487-p0c-on", "t1487-p0c-off"),
    ("CPU p0c hedgehog s44", "t1487-c1494-H44-p0c", "t1487-c1494-H44-a0"),
    ("CPU p0c face", "t1487-c1494-F1-p0c", "t1487-c1494-F1-a0"),
    ("CPU p0c still camera s44", "t1487-c1494-G1-44-p0c", "t1487-c1494-G1-44-a0"),
]
DIMS = ["subject_consistency", "background_consistency", "imaging_quality"]

rows, missing = {}, []
for line in open(os.path.join(D, "score.list")):
    clip, tag, _dims, log = line.split()
    vb = [l for l in open(log, errors="replace") if l.startswith("VB ")] if os.path.exists(log) else []
    if vb:
        rows[tag] = json.loads(vb[-1][3:])
    else:
        missing.append(tag)
if missing:
    print("missing rows:", " ".join(missing))
    sys.exit(1)
worst = 0.0
for label, arm, base in PAIRS:
    cells, ok = [], True
    for d in DIMS:
        a, b = rows[arm][d], rows[base][d]
        scale = 100.0 if max(a, b) > 1.5 else 1.0
        drop = (b - a) / scale
        worst = max(worst, drop)
        ok = ok and drop <= 0.005
        cells.append("%s %.4f | %.4f" % (d, a, b))
    print("V-1 %s  %s: %s" % ("pass" if ok else "MISS", label, "; ".join(cells)))
print("largest drop of an arm under its twin: %.4f (line 0.005; told to the coordinator over 0.02)" % worst)
