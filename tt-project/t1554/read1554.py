#!/usr/bin/env python3
"""read1554.py [split log dir]: the split's rows read by RULE-1554 (tt-project/t1525/RULE-1554.txt).

First the gate: (PRE + FIR) / 2 of each clip against its scored VBench background row, within 0.0005.
While one clip is outside it, no PRE or FIR is printed. Then per seed the two terms of S, O and O2,
dS = S - O and d2 = O2 - O, the GAP test of each term (dS < -0.004 and dS < d2 - 0.004) and the reading.
"""
import json
import sys

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1554/split"
SCORED = "/home/smarton/fasth3/data/t1525/post-sc1/vb/flash%s-sc1s-n243-f6-t-s%d.log"
ARMS, SEEDS, GATE, MARGIN = ("S", "O", "O2"), (43, 44, 45), 0.0005, 0.004


def vb(path):
    row = {}
    for line in open(path, errors="replace"):
        if line.startswith(("VB ", "part VB ")):  # the final VB line drops "frames"; the part line has it
            row.update(json.loads(line[line.index("{"):]))
    return row


rows, out_of_gate = {}, 0
print("gate: (PRE + FIR) / 2 against the scored background row, within %.4f" % GATE)
for seed in SEEDS:
    for arm in ARMS:
        mine, scored = vb("%s/flash%s-s%d.log" % (SPLIT, arm, seed)), vb(SCORED % (arm, seed))["background_consistency"]
        mean = (mine["bg_pre"] + mine["bg_fir"]) / 2
        ok = abs(mean - scored) <= GATE and abs(mine["background_consistency"] - scored) <= GATE
        out_of_gate += 0 if ok else 1
        rows[seed, arm] = mine
        print("  s%d %-2s split %.4f scored %.4f diff %+.5f frames %d %s" % (seed, arm, mean, scored, mean - scored, mine["frames"], "ok" if ok else "OUTSIDE"))
if out_of_gate:
    sys.exit("gate: %d clip(s) outside %.4f: no PRE or FIR is read; correct split1554.py and rerun" % (out_of_gate, GATE))
print("gate: all nine inside\n")
readings = []
for seed in SEEDS:
    gap = {}
    for key, name in (("bg_pre", "PRE"), ("bg_fir", "FIR")):
        s, o, o2 = (rows[seed, a][key] for a in ARMS)
        ds, d2 = s - o, o2 - o
        gap[name] = ds < -MARGIN and ds < d2 - MARGIN
        print("s%d %s  S %.4f  O %.4f  O2 %.4f  dS %+.4f  d2 %+.4f  %s" % (seed, name, s, o, o2, ds, d2, "GAP" if gap[name] else "no gap"))
    reading = "A REAL MISS" if gap["PRE"] else "DIFFERENT PICTURE, NOT SWIM" if gap["FIR"] else "NO GAP"
    readings.append(reading)
    print("s%d reading: %s\n" % (seed, reading))
both = "A REAL MISS" if "A REAL MISS" in readings else "DIFFERENT PICTURE, NOT SWIM" if "DIFFERENT PICTURE, NOT SWIM" in readings else "NO GAP IN EITHER TERM"
print("the split's reading over the seeds: %s (%s)" % (both, "yes" if both == "A REAL MISS" else "no"))
