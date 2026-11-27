#!/usr/bin/env python3
"""#765: mean device idle before each block position (kernel timestamps, 1.35 GHz), sulphur #6813 data (read-only).
Usage: posgap765.py <cell dir>"""
import collections, json, statistics as st, sys

KD, CLK = "DEVICE KERNEL DURATION [ns]", 1.35e3
d = sys.argv[1]
bychip = collections.defaultdict(list)
for line in open(d + "/progs.jsonl"):
    for chip, rid, cores, a in json.loads(line)["progs"]:
        if KD in a:
            bychip[chip].append((rid, a[KD]))
g = collections.defaultdict(list)
for chip, seq in bychip.items():
    seq.sort()
    sd = [i for i, x in enumerate(seq) if x[1][2] > 5e6]
    b0 = sd[0] - 14
    for b in range(50):
        for p in range(1, 23):
            i = b0 + 23 * b + p
            g[p].append((seq[i][1][0] - seq[i - 1][1][1]) / CLK)
print(d, " ".join("p%d:%.1f" % (p, st.mean(v)) for p, v in sorted(g.items())), "(us, mean over chips and blocks)")
