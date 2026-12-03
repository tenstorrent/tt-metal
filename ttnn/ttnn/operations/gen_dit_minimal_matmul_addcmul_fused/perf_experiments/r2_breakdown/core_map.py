"""Per-core map of one zone (TRISC_0 or given RISC): grid of durations (us) by physical core x,y, and of end times."""
import csv, sys
from collections import defaultdict

FREQ = 1350.0
f, zone = sys.argv[1], sys.argv[2]
risc = sys.argv[3] if len(sys.argv) > 3 else "TRISC_0"
st, dur, end = {}, {}, {}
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
        if r[3].strip() != risc or r[10].strip() != zone:
            continue
        c = (int(r[1]), int(r[2]))
        if r[11].strip() == "ZONE_START":
            st[c] = t
        elif c in st:
            dur[c] = dur.get(c, 0) + (t - st[c]) / FREQ
            end[c] = (t - t0) / FREQ
xs = sorted({c[0] for c in dur})
ys = sorted({c[1] for c in dur})
for name, m in (("dur", dur), ("end", end)):
    print(f"{zone} {name}  x: " + " ".join(f"{x:5d}" for x in xs))
    for y in ys:
        print(f"  y={y:2d}        " + " ".join(f"{m[(x,y)]:5.0f}" if (x, y) in m else "    ." for x in xs))
