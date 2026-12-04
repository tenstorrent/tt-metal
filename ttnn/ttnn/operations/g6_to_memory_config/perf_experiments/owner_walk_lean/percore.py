"""percore.py DEVICE_LOG [run_ids...]: per launch, per core: NCRISC/BRISC kernel start offset and duration (cycles),
relative to the first kernel start of the launch. Shows which core ends last (the kernel span's critical path)."""
import csv
import sys
from collections import defaultdict

path = sys.argv[1]
want = set(sys.argv[2:])
rows = list(csv.reader(open(path)))[2:]
ev = defaultdict(dict)  # (run, core, risc) -> {start, end}
for r in rows:
    if len(r) < 12:
        continue
    run, x, y, risc, t, zone, typ = r[7], r[1], r[2], r[3], int(r[5]), r[10], r[11]
    if not zone.endswith("-KERNEL"):
        continue
    k = (run, (int(x), int(y)), risc)
    ev[k]["start" if typ == "ZONE_START" else "end"] = t
runs = sorted({k[0] for k in ev}, key=int)
for run in runs:
    if want and run not in want:
        continue
    ks = {k: v for k, v in ev.items() if k[0] == run and "start" in v and "end" in v}
    t0 = min(v["start"] for v in ks.values())
    t1 = max(v["end"] for v in ks.values())
    print(f"run {run}: span {t1 - t0} cyc ({(t1 - t0) / 1.35:.0f} ns)")
    for k, v in sorted(ks.items(), key=lambda kv: kv[1]["start"]):
        print(f"   {k[1]} {k[2]:6s} start +{v['start'] - t0:5d} dur {v['end'] - v['start']:5d} end +{v['end'] - t0:5d}")
