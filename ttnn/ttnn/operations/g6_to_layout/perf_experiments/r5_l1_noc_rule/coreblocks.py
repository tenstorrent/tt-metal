#!/usr/bin/env python3
"""coreblocks.py <log> <variant> <zone> <risc> <lx,ly> [<lx,ly> ...]: per listed core (logical), the
median over launches of each execution of the zone: duration and end time (cycles from program start)."""
import re, statistics, sys
from collections import defaultdict

log, variant, zone, risc_want = sys.argv[1:5]
cores = [tuple(map(int, c.split(","))) for c in sys.argv[5:]]
XS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13]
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
v = names.index(variant)
acc = defaultdict(list)
for pid in order[v * 12 + 1 : (v + 1) * 12]:
    rows = progs[pid]
    t0 = min(r[3] for r in rows if r[4].endswith("-KERNEL") and r[5] == "ZONE_START")
    open_ = {}
    seq = defaultdict(list)
    for x, y, risc, cyc, z, typ in sorted(rows, key=lambda r: r[3]):
        if risc != risc_want or z != zone or x not in XS:
            continue
        c = (XS.index(x), y - 2)
        if c not in cores:
            continue
        if typ == "ZONE_START":
            open_[c] = cyc
        elif typ == "ZONE_END" and c in open_:
            seq[c].append((cyc - open_.pop(c), cyc - t0))
    for c, s in seq.items():
        for k, (d, e) in enumerate(s):
            acc[(c, k)].append((d, e))
for c in cores:
    ks = sorted(k for (cc, k) in acc if cc == c)
    print(
        f"core {c}: "
        + " ".join(
            f"{statistics.median(d for d, _ in acc[(c, k)]):5.0f}/{statistics.median(e for _, e in acc[(c, k)]) / 1000:4.1f}k"
            for k in ks
        )
    )
