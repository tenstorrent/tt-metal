#!/usr/bin/env python3
"""b54_grid.py <logs dir> <zone> [nth=2]: per-core time (us) of a zone end marker (TRISC_1) in a core grid (rows by core_y)."""
import csv
import sys

d = sys.argv[1]
zone = sys.argv[2]
nth = int(sys.argv[3]) if len(sys.argv) > 3 else 2
ops = [r for r in csv.DictReader(open(d + "/cpp_device_perf_report.csv")) if r["DEVICE ID"] == "0"]
ops.sort(key=lambda r: int(r["GLOBAL CALL COUNT"]))
big = [r for r in ops if 48 <= int(r["CORE COUNT"]) <= 96]
rid = big[-nth]["GLOBAL CALL COUNT"]
rows = csv.reader(open(d + "/profile_log_device.csv"))
next(rows)
next(rows)
t0 = {}
z = {}
for r in rows:
    if r[0] != "0" or r[7] != rid:
        continue
    c = (int(r[2]), int(r[1]))
    if r[10].endswith("-KERNEL") and r[11] == "ZONE_START":
        t0[c] = min(t0.get(c, 1 << 62), int(r[5]))
    if r[10] == zone and r[11] == "ZONE_END" and r[3] in ("TRISC_1", "BRISC", "NCRISC"):
        z[c] = int(r[5])
ys = sorted({c[0] for c in z})
xs = sorted({c[1] for c in z})
print("x:", xs)
for y in ys:
    print(y, " ".join(f"{(z[(y,x)]-t0[(y,x)])/1350:6.0f}" if (y, x) in z else "     ." for x in xs))
