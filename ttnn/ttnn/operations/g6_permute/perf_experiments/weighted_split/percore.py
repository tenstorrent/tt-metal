"""percore.py LOG: DEVICE KERNEL DURATION of the run (ops CSV named in the log) and the per-core
kernel finish (cycles after the earliest kernel start) from the report's profile_log_device.csv,
summarized per NoC x column, joined with the WS_CORE unit counts of the log."""
import csv
import os
import re
import statistics
import sys
from collections import defaultdict

log = open(sys.argv[1], errors="replace").read()
dur = re.findall(r"Device kernel duration perf summary.*?min=(\d+)ns, avg=[\d.]+ns, max=(\d+)ns", log)
csv_path = sys.argv[2]
counts = {(int(m.group(1)), int(m.group(2))): int(m.group(3)) for m in re.finditer(r"WS_CORE (\d+) (\d+) (\d+)", log)}
plan = re.findall(r"WS_PLAN .*", log)
dev = csv_path
start = defaultdict(lambda: float("inf"))
end = defaultdict(int)
with open(dev) as f:
    next(f)
    for r in csv.DictReader(f, skipinitialspace=True):
        z = r["zone name"]
        if z not in ("BRISC-KERNEL", "NCRISC-KERNEL"):
            continue
        key = (r["run host ID"], int(r["core_x"]), int(r["core_y"]))
        t = int(r["time[cycles since reset]"])
        if r["type"] == "ZONE_START":
            start[key] = min(start[key], t)
        else:
            end[key] = max(end[key], t)
by_run = defaultdict(list)
for k in end:
    by_run[k[0]].append(k)
run = max(by_run, key=lambda r: len(by_run[r]))
keys = by_run[run]
t0 = min(start[k] for k in keys)
fin = {(k[1], k[2]): end[k] - t0 for k in keys}
print(f"csv={csv_path}\nkernel_ns={dur} {' '.join(plan)}")
# The plan prints translated worker x; the profiler log physical x: match the columns by rank.
xmap = dict(zip(sorted({x for x, _ in fin}), sorted({x for x, _ in counts})))
cols = defaultdict(list)
for (x, y), t in fin.items():
    cols[x].append((t, counts.get((xmap.get(x), y), 0)))
allt = sorted(fin.values())
print(
    f"cores={len(fin)} finish cycles min={allt[0]} median={statistics.median(allt):.0f} max={allt[-1]} spread={allt[-1]-allt[0]}"
)
for x in sorted(cols):
    ts = [t for t, _ in cols[x]]
    us = [u for _, u in cols[x]]
    print(f"  x={x:2d} units={min(us)}-{max(us)} finish min={min(ts)} med={statistics.median(ts):.0f} max={max(ts)}")
