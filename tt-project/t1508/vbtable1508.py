#!/usr/bin/env python3
"""vbtable1508.py: the VBench rows of task 1508's round 2 arms beside task 1422's served and 49-forward rows.

Reads the `VB {json}` lines that fasth3-score wrote (fast dimensions and motion_smoothness in logs of
their own) and prints one row per arm and seed, then the three-seed means and each arm's difference to
the 49-forward clip ('dense') and to the served clip. A clip with no VB line yet is printed as 'not scored'.
"""
import glob
import json
import os
import sys

OURS = "/home/smarton/fasth3/private/eros-adapters/round2/vb"
T1442 = "/home/smarton/fasth3/private/eros-adapters/vb"
T1422 = "/home/smarton/fasth3/private/fast-vs-full/vb"
ARMS = [
    ("S", T1422, "srv-ex4fl-10-f4-eu-s{}"),
    ("50", T1422, "v1n-ex4fl-10-f49-eu-s{}"),
    ("L", T1442, "L-ex4fl-10-f4-eu-s{}"),
    ("ML", OURS, "ML-ex4fl-10-f4-eu-s{}"),
    ("ML3", OURS, "ML3-ex4fl-10-f3-eu-s{}"),
    ("2pL3", OURS, "2pL3-ex4fl-10-f4r3-2e-s{}"),
    ("2pLs3", OURS, "2pLs3-ex4fl-10-f4r3-2e-s{}"),
    ("L4s", OURS, "L4s-ex4fl-10-f4-eu-s{}"),
]
DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness"]
SEEDS = [44, 42, 43]


def read(folder, tag):
    out = {}
    for path in glob.glob(os.path.join(folder, tag + ".*.log")):
        for line in open(path, errors="replace"):
            if line.startswith("VB "):
                out.update(json.loads(line[3:]))
    return out


def main():
    print("VBench (fasth3-score; the raw export of every arm: x264 veryfast crf 17 mbtree=0)")
    print(f"  {'arm':4} {'seed':>4} " + " ".join(f"{d[:14]:>14}" for d in DIMS))
    means = {}
    for arm, folder, pat in ARMS:
        rows = []
        for s in SEEDS:
            v = read(folder, pat.format(s))
            if not any(d in v for d in DIMS):
                if os.path.exists(os.path.join(folder, pat.format(s) + ".fast.log")):
                    print(f"  {arm:6} {s:4d}  not scored yet")
                continue
            rows.append(v)
            print(f"  {arm:6} {s:4d} " + " ".join(f"{v[d]:14.4f}" if d in v else f"{'-':>14}" for d in DIMS))
        if rows:
            means[arm] = {d: (sum(r[d] for r in rows if d in r) / max(1, sum(d in r for r in rows)), sum(d in r for r in rows)) for d in DIMS}
    print("means over the scored seeds (n in brackets)")
    for arm, m in means.items():
        print(f"  {arm:6}      " + " ".join(f"{m[d][0]:10.4f} ({m[d][1]})" if m[d][1] else f"{'-':>14}" for d in DIMS))
    for base in ("50", "S"):
        if base not in means:
            continue
        print(f"difference of the means to {base}")
        for arm, m in means.items():
            if arm == base:
                continue
            print(f"  {arm:6}      " + " ".join(f"{m[d][0] - means[base][d][0]:+14.4f}" if m[d][1] and means[base][d][1] else f"{'-':>14}" for d in DIMS))


if __name__ == "__main__":
    sys.exit(main())
