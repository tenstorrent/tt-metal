"""owners.py LOG [launches_per_variant]: from the report dir of a bench log, per launch: span, owner-core kernel
duration (min/median/max, cycles), the core that ends last and its start offset. Idle cores (< 60 cycles) excluded."""
import csv
import os
import re
import statistics
import sys
from collections import defaultdict

log = sys.argv[1]
per = int(sys.argv[2]) if len(sys.argv) > 2 else 12
report = re.findall(r"PROFILER CSV: (\S+)", open(log, errors="replace").read())[-1]
rows = list(csv.reader(open(os.path.join(os.path.dirname(report), "profile_log_device.csv"))))[2:]
ev = defaultdict(dict)
for r in rows:
    if len(r) < 12 or not r[10].endswith("-KERNEL"):
        continue
    ev[(int(r[7]), (int(r[1]), int(r[2])), r[3])]["start" if r[11] == "ZONE_START" else "end"] = int(r[5])
runs = sorted({k[0] for k in ev})
by_variant = defaultdict(list)
for i, run in enumerate(runs):
    ks = {k: v for k, v in ev.items() if k[0] == run and "start" in v and "end" in v}
    t0 = min(v["start"] for v in ks.values())
    t1 = max(v["end"] for v in ks.values())
    owners = [v["end"] - v["start"] for v in ks.values() if v["end"] - v["start"] > 60] or [0]
    starts = [v["start"] - t0 for v in ks.values()]
    if i % per:
        by_variant[i // per].append((t1 - t0, statistics.median(owners), max(owners), max(starts)))
for v, xs in by_variant.items():
    span = statistics.median(x[0] for x in xs)
    med = statistics.median(x[1] for x in xs)
    mx = statistics.median(x[2] for x in xs)
    skew = statistics.median(x[3] for x in xs)
    print(
        f"variant#{v}: span {span:.0f} cyc ({span / 1.35:.0f} ns)  owner dur median {med:.0f} max {mx:.0f} cyc  "
        f"start skew {skew:.0f} cyc"
    )
