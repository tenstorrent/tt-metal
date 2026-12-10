#!/usr/bin/env python3
"""percore.py CSV [--skip-first 1]: per-core kernel span (cycles, median over launches) of each RISC on the grid,
and the kernel duration (first kernel start to last kernel end) per launch. Rows = physical NoC0 y, cols = x."""
import csv, statistics, sys
from collections import defaultdict

path = sys.argv[1]
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 1
zones = defaultdict(dict)  # (run, x, y, risc) -> {start, end}
with open(path) as f:
    next(f)
    rows = csv.reader(f)
    header = [h.strip() for h in next(rows)]
    ix = {h: i for i, h in enumerate(header)}
    for r in rows:
        name = r[ix["zone name"]].strip()
        if not name.endswith("-KERNEL"):
            continue
        key = (
            int(r[ix["run host ID"]]),
            int(r[ix["core_x"]]),
            int(r[ix["core_y"]]),
            r[ix["RISC processor type"]].strip(),
        )
        zones[key][r[ix["type"]].strip()] = int(r[ix["time[cycles since reset]"]])
runs = sorted({k[0] for k in zones})[skip:]
spans = defaultdict(list)
durs = []
for run in runs:
    s = [v["ZONE_START"] for k, v in zones.items() if k[0] == run]
    e = [v["ZONE_END"] for k, v in zones.items() if k[0] == run]
    durs.append(max(e) - min(s))
    t0 = min(s)
    for k, v in zones.items():
        if k[0] == run:
            spans[(k[1], k[2], k[3])].append((v["ZONE_END"] - v["ZONE_START"], v["ZONE_END"] - t0))
print(
    f"launches {len(runs)}  kernel duration cycles median {statistics.median(durs):.0f}  ns {statistics.median(durs)/1.35:.0f}"
)
xs = sorted({k[0] for k in spans})
ys = sorted({k[1] for k in spans})
for risc in sorted({k[2] for k in spans}):
    for label, idx in (("span", 0), ("end-since-first-start", 1)):
        print(f"\n{risc} per-core {label} (k cycles, median over launches)")
        print("y\\x " + " ".join(f"{x:5d}" for x in xs))
        for y in ys:
            cells = []
            for x in xs:
                v = spans.get((x, y, risc))
                cells.append(f"{statistics.median(t[idx] for t in v)/1000:5.1f}" if v else "    -")
            print(f"{y:3d} " + " ".join(cells))
