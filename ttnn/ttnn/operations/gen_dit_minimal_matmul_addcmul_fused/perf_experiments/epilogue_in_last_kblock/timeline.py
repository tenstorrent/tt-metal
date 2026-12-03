"""Host-only: per-zone START / END time distributions (us from the first marker of the run) for selected zones, and a
histogram of zone-occurrence end times. Usage: timeline.py <device.csv> [zone[:RISC] ...]"""
import csv, sys
from collections import defaultdict
from statistics import median

FREQ = 1350.0
f = sys.argv[1]
want = sys.argv[2:] or [
    "cmp_epilogue:TRISC_0",
    "wr_wait_out:BRISC",
    "wr_write:BRISC",
    "rd_residual:NCRISC",
    "rd_tail_write:NCRISC",
    "cmp_matmul:TRISC_0",
]
rows = []
t0 = 1 << 62
with open(f) as fh:
    next(fh)
    rd = csv.reader(fh)
    next(rd)
    for r in rd:
        if len(r) < 12:
            continue
        t = int(r[5])
        t0 = min(t0, t)
        rows.append((r[3].strip(), r[10].strip(), r[11].strip(), (int(r[1]), int(r[2])), t))
for w in want:
    zone, risc = (w.split(":") + ["TRISC_0"])[:2]
    first_start, last_end, ends = {}, {}, []
    open_ = {}
    for rk, z, typ, c, t in rows:
        if rk != risc or z != zone:
            continue
        if typ == "ZONE_START":
            open_[c] = t
            first_start.setdefault(c, (t - t0) / FREQ)
        elif c in open_:
            last_end[c] = (t - t0) / FREQ
            ends.append((t - t0) / FREQ)
    fs = sorted(first_start.values())
    le = sorted(last_end.values())
    if not fs:
        continue
    print(
        f"{zone:16s} {risc:7s} first_start min/p50/max {fs[0]:6.1f} {median(fs):6.1f} {fs[-1]:6.1f}  "
        f"last_end min/p50/max {le[0]:6.1f} {median(le):6.1f} {le[-1]:6.1f}"
    )
    if zone == "wr_write":
        hist = defaultdict(int)
        for e in ends:
            hist[int(e // 10) * 10] += 1
        print("   wr_write ends per 10us bin: " + " ".join(f"{k}:{hist[k]}" for k in sorted(hist)))
