"""Host-only: per-occurrence durations (us) of one zone on one RISC, median over cores, from a profile_log_device.csv."""
import csv, sys
from collections import defaultdict
from statistics import median

path, risc, zone = sys.argv[1], sys.argv[2], sys.argv[3]
occ = defaultdict(list)
open_ = {}
with open(path) as f:
    next(f)
    rd = csv.reader(f)
    next(rd)
    for r in rd:
        if len(r) < 12 or r[3].strip() != risc or r[10].strip() != zone:
            continue
        core = (r[1].strip(), r[2].strip())
        t = int(r[5])
        if r[11].strip() == "ZONE_START":
            open_[core] = t
        elif core in open_:
            occ[core].append((open_.pop(core), t))
n = max(len(v) for v in occ.values())
t0 = {c: v[0][0] for c, v in occ.items()}
for i in range(n):
    d = [(v[i][1] - v[i][0]) / 1350 for v in occ.values() if len(v) > i]
    s = [(v[i][0] - t0[c]) / 1350 for c, v in occ.items() if len(v) > i]
    print(f"{zone}[{i}] dur p50={median(d):7.1f} max={max(d):7.1f}  start p50={median(s):7.1f}")
