#!/usr/bin/env python3
"""crisprows.py <crisp-*.jsonl>...: per arm the thin-line rows of crisp.py version 2, band c (1.00 = the start picture):
'all' = mean of frames 1..end at the eyes, quill and head windows, each beside arm S of the same file, and the fast-blur
dip of task 1430: the deepest 4-frame mean of band c against the mean of the 8 frames after it (eyes and head windows),
the frame it starts at and the count of separate dips over 10 % a clip. Arms of one request from the same noise only."""
import json
import sys


def dip(c):
    d = [(sum(c[f:f + 4]) / 4) / (sum(c[f + 4:f + 12]) / 8) - 1 for f in range(1, len(c) - 12)]
    at = min(range(len(d)), key=d.__getitem__)
    runs = sum(1 for i, v in enumerate(d) if v < -0.10 and (i == 0 or d[i - 1] >= -0.10))
    return d[at], at + 1, runs


for path in sys.argv[1:]:
    rows = [json.loads(x) for x in open(path) if x.strip()]
    base = next((r for r in rows if r["label"] == "S"), None)
    print(f"== {path} (band c; 'all' = frames 1..end; dip = deepest 4 frames against the 8 after, % @frame, dips over 10 %)")
    print(f"{'arm':6} {'eyes':>6} {'vs S':>6} {'quill':>6} {'vs S':>6} {'head':>6} {'vs S':>6}   {'eyes dip':>16} {'head dip':>16}")
    for r in rows:
        out = [f"{r['label']:6}"]
        for w in ("eyes", "quill", "head"):
            c = r["win"][w]["c"]
            m = sum(c[1:]) / len(c[1:])
            b = sum(base["win"][w]["c"][1:]) / len(base["win"][w]["c"][1:]) if base else m
            out.append(f"{m:6.3f} {100 * (m / b - 1):+5.1f}%")
        for w in ("eyes", "head"):
            v, at, n = dip(r["win"][w]["c"])
            out.append(f"  {100 * v:+6.1f}% @{at:<3} n={n}")
        print(" ".join(out))
