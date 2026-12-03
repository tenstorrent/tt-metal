"""Host-only: one core's zone occurrences (start-end, us from the run's first marker) after time T.
Usage: core_tl.py <device.csv> <x> <y> [T]"""
import csv, sys

FREQ = 1350.0
f, x, y = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
T = float(sys.argv[4]) if len(sys.argv) > 4 else 290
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
        if (int(r[1]), int(r[2])) == (x, y):
            rows.append((t, r[3].strip(), r[10].strip(), r[11].strip()))
rows.sort()
open_ = {}
out = []
for t, risc, z, typ in rows:
    if typ == "ZONE_START":
        open_[(risc, z)] = t
    elif (risc, z) in open_:
        s = (open_.pop((risc, z)) - t0) / FREQ
        e = (t - t0) / FREQ
        if e >= T and "FW" not in z and "KERNEL" not in z:
            out.append((risc, s, e, z))
for risc in ("TRISC_0", "BRISC", "NCRISC"):
    print(risc + ": " + "  ".join(f"{z}[{s:.0f}-{e:.0f}]" for r, s, e, z in out if r == risc))
