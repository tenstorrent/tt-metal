"""Compute (TRISC_1) block timeline + slow-core DM zones around the block-1 drain, from a device zone log.
Usage: python3 compute_tl.py <csv> [--run=ID] [--core=x,y ...]"""
import csv, sys
from collections import defaultdict

path = sys.argv[1]
RUN = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--run=")), None)
CORES = [tuple(map(int, a.split("=", 1)[1].split(","))) for a in sys.argv if a.startswith("--core=")]
ev = defaultdict(list)
op = {}
t0 = None
with open(path) as f:
    f.readline()
    r = csv.reader(f)
    next(r)
    for row in r:
        row = [c.strip() for c in row]
        if RUN is not None and row[7] != RUN:
            continue
        x, y, risc, t, name, typ = int(row[1]), int(row[2]), row[3], int(row[5]), row[10], row[11]
        if name.endswith("-KERNEL") and typ == "ZONE_START":
            t0 = t if t0 is None else min(t0, t)
        k = (x, y, risc, name)
        if typ == "ZONE_START":
            op[k] = t
        elif k in op:
            ev[(x, y, risc)].append((op.pop(k), t, name))
us = lambda c: (c - t0) / 1350
mm = defaultdict(list)
for (x, y, risc), l in ev.items():
    if risc == "TRISC_1":
        mm[(x, y)] = sorted((s, e) for s, e, n in l if n == "cmp_matmul")
for i, lab in ((0, "mm1"), (1, "mm2")):
    for j, se in ((0, "start"), (1, "end")):
        v = [us(m[i][j]) for m in mm.values() if len(m) > i]
        print(f"{lab} {se:5s} min {min(v):7.1f} med {sorted(v)[len(v)//2]:7.1f} max {max(v):7.1f}")
for c in CORES:
    print(c)
    for risc in ("NCRISC", "BRISC"):
        for s, e, n in sorted(ev[(c[0], c[1], risc)]):
            if 440 < us(s) < 600 and us(e) - us(s) > 0.5:
                print(f"  {risc:6s} {n:20s} {us(s):7.1f} {us(e):7.1f} {us(e)-us(s):6.1f}")
