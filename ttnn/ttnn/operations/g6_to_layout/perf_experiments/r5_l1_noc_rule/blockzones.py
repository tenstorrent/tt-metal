#!/usr/bin/env python3
"""blockzones.py <log> <variant> [zone] [risc]: per block index k (k-th execution of the zone on a core),
the median over cores and launches of that block's zone duration and of its end time from the
program's first kernel start (cycles)."""
import re, statistics, sys
from collections import defaultdict

log, variant = sys.argv[1], sys.argv[2]
zone = sys.argv[3] if len(sys.argv) > 3 else "load_rows_block"
risc_want = sys.argv[4] if len(sys.argv) > 4 else "NCRISC"
text = open(log, errors="replace").read()
names = re.findall(r"^AB_VARIANT (\S+)", text, re.M)
dev = open(log[:-4] + ".devpath").read().strip()
progs = defaultdict(list)
with open(dev) as h:
    h.readline()
    h.readline()
    for line in h:
        f = line.rstrip("\n").split(",", 14)
        if len(f) < 12:
            continue
        progs[int(f[7])].append((int(f[1]), int(f[2]), f[3].strip(), int(f[5]), f[10].strip(), f[11].strip()))
order = sorted(progs, key=lambda k: min(r[3] for r in progs[k]))
n = 12
v = names.index(variant)
dur = defaultdict(list)
end = defaultdict(list)
for pid in order[v * n + 1 : (v + 1) * n]:
    rows = progs[pid]
    t0 = min(r[3] for r in rows if r[4].endswith("-KERNEL") and r[5] == "ZONE_START")
    per = defaultdict(list)
    open_ = {}
    for x, y, risc, cyc, z, typ in sorted(rows, key=lambda r: r[3]):
        if risc != risc_want or z != zone:
            continue
        if typ == "ZONE_START":
            open_[(x, y)] = cyc
        elif typ == "ZONE_END" and (x, y) in open_:
            per[(x, y)].append((cyc - open_.pop((x, y)), cyc - t0))
    for core, seq in per.items():
        for k, (d, e) in enumerate(seq):
            dur[k].append(d)
            end[k].append(e)
for k in sorted(dur):
    print(
        f"block {k:2d} n={len(dur[k]):4d} dur med={statistics.median(dur[k]):6.0f} p90={sorted(dur[k])[int(0.9*len(dur[k]))]:6.0f} | end med={statistics.median(end[k]):6.0f} max={max(end[k]):6.0f}"
    )
