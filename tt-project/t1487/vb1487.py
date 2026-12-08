#!/usr/bin/env python3
"""vb1487.py: read the VBench rows of task 1487's score list and print each pair (arm | as-served twin) with the
V-1 line of RULE.txt's addendum of 05:26 PST 12-08 (the arm is not below its twin by more than 0.005 on a 0-1 scale,
0.5 on a 0-100 scale). Reads only. Run with python3 -I. Exit 0: every row is there; 1: a row is missing (named).
--line: one sentence for the notes instead of the table; exit 4 when an arm is over 0.02 below its twin (V-2)."""
import json
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
PAIRS = [  # label, arm tag, as-served tag
    ("ramp trim on blx04 (first commit)", "t1487-dev-on", "t1487-dev-off"),
    ("picture gain on blx04 (second commit)", "t1487-p0c-on", "t1487-p0c-off"),
    ("picture gain on CPU, hedgehog seed 44", "t1487-c1494-H44-p0c", "t1487-c1494-H44-a0"),
    ("picture gain on CPU, face", "t1487-c1494-F1-p0c", "t1487-c1494-F1-a0"),
    ("picture gain on CPU, pan seed 44", "t1487-c1494-G1-44-p0c", "t1487-c1494-G1-44-a0"),
    # second list (score2.list; RULE.txt addendum of 05:34 PST 12-08, line V-3)
    ("picture gain on CPU, pan seed 42", "t1487-c1494-G1-42-p0c", "t1487-c1494-G1-42-a0"),
    ("picture gain on CPU, pan seed 43", "t1487-c1494-G1-43-p0c", "t1487-c1494-G1-43-a0"),
    ("picture gain on CPU, pan render of 12-04", "t1487-c1494-G2-p0c", "t1487-c1494-G2-a0"),
    ("picture gain on CPU, owl", "t1487-c1494-G3-p0c", "t1487-c1494-G3-a0"),
]
DIMS = ["subject_consistency", "background_consistency", "imaging_quality"]

rows, missing = {}, []
for line in open(os.path.join(D, "score.list")).readlines() + open(os.path.join(D, "score2.list")).readlines():
    clip, tag, _dims, log = line.split()
    vb = [l for l in open(log, errors="replace") if l.startswith("VB ")] if os.path.exists(log) else []
    if vb:
        rows[tag] = json.loads(vb[-1][3:])
    else:
        missing.append(tag)
if missing:
    print("missing rows:", " ".join(missing))
    sys.exit(1)
worst, out, misses = 0.0, [], []
for label, arm, base in PAIRS:
    cells, ok = [], True
    for d in DIMS:
        a, b = rows[arm][d], rows[base][d]
        scale = 100.0 if max(a, b) > 1.5 else 1.0
        drop = (b - a) / scale
        worst = max(worst, drop)
        if drop > 0.005:
            ok = False
            misses.append("%s %s %.4f against %.4f" % (label, d.replace("_", " "), a, b))
        cells.append("%s %.4f | %.4f" % (d, a, b))
    out.append("V-1 %s  %s: %s" % ("pass" if ok else "MISS", label, "; ".join(cells)))
if "--line" in sys.argv:  # one sentence for the notes (no | or &); exit 4: a drop over 0.02 (rule V-2)
    head = (
        "VBench (subject consistency, background consistency, imaging quality; %d pairs, each arm against its as-served twin, scored on the Beanfield host): "
        % len(PAIRS)
    )
    if misses:
        print(head + "below the twin by more than 0.005: " + "; ".join(misses) + "; largest drop %.4f" % worst)
    else:
        print(head + "no arm is below its twin by more than 0.005 (largest drop %.4f)" % worst)
    sys.exit(4 if worst > 0.02 else 0)
print("\n".join(out))
print("largest drop of an arm under its twin: %.4f (line 0.005; told to the coordinator over 0.02)" % worst)
