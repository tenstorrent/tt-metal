#!/usr/bin/env python3
"""b54_zones.py <gen/profiler/.logs dir> <nth pre op from the end, default 2> [dev=0]: marker times (us since the core's first kernel start) per zone name: min / median / max over cores of the 96-core op."""
import collections
import csv
import statistics as st
import sys

d = sys.argv[1]
nth = int(sys.argv[2]) if len(sys.argv) > 2 else 2
dev = sys.argv[3] if len(sys.argv) > 3 else "0"
ops = [r for r in csv.DictReader(open(d + "/cpp_device_perf_report.csv")) if r["DEVICE ID"] == dev]
ops.sort(key=lambda r: int(r["GLOBAL CALL COUNT"]))
import os

lo, hi = [int(v) for v in os.environ.get("CORES", "48,96").split(",")]
big = [r for r in ops if lo <= int(r["CORE COUNT"]) <= hi]
rid = big[-nth]["GLOBAL CALL COUNT"]
print("op", rid, "cores", big[-nth]["CORE COUNT"], "kernel us", float(big[-nth]["DEVICE KERNEL DURATION [ns]"]) / 1e3)
rows = csv.reader(open(d + "/profile_log_device.csv"))
next(rows)
hdr = next(rows)
freq = 1.35e3
ev = collections.defaultdict(list)
for r in rows:
    if r[0] != dev or r[7] != rid:
        continue
    ev[(int(r[1]), int(r[2]))].append((r[3], r[10], r[11], int(r[5])))
t0 = {c: min(t for (_, n, ty, t) in e if n.endswith("-KERNEL") and ty == "ZONE_START") for c, e in ev.items()}
names = collections.OrderedDict()
res = collections.defaultdict(list)
for c, e in ev.items():
    for risc, n, ty, t in e:
        if n.endswith("-FW") or n.endswith("-KERNEL"):
            if n.endswith("-KERNEL") and ty == "ZONE_END":
                res[(risc, "END")].append((t - t0[c]) / freq)
            continue
        if ty == "ZONE_END" and (risc == "TRISC_1" or risc in ("BRISC", "NCRISC")):
            res[(risc, n)].append((t - t0[c]) / freq)
for (risc, n), v in sorted(res.items(), key=lambda kv: (kv[0][0], st.median(kv[1]))):
    print(f"{risc:8s} {n:5s} n={len(v):3d} min {min(v):7.1f} med {st.median(v):7.1f} max {max(v):7.1f}")
