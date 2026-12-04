"""Per-core NCRISC zone timeline (us from first kernel start) of one launch: python3 timeline.py <device.csv> <run_id> [x,y ...]"""
import csv, sys
from collections import defaultdict

path, run = sys.argv[1], sys.argv[2]
want = set(tuple(map(int, a.split(","))) for a in sys.argv[3:])
ev = defaultdict(list)
t0 = None
with open(path) as f:
    next(f)
    for r in csv.DictReader(f, skipinitialspace=True):
        if r["run host ID"] != run:
            continue
        x, y = int(r["core_x"]), int(r["core_y"])
        t = int(r["time[cycles since reset]"])
        if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START":
            t0 = t if t0 is None else min(t0, t)
        ev[(x, y, r["RISC processor type"])].append((t, r["zone name"], r["type"]))
for (x, y, risc), lst in sorted(ev.items()):
    if risc != "NCRISC" or (want and (x, y) not in want):
        continue
    lst.sort()
    out = []
    stack = {}
    for t, z, ty in lst:
        if ty == "ZONE_START":
            stack[z] = t
        elif z in stack:
            out.append(f"{z[:8]}[{(stack[z]-t0)/1350:.1f}-{(t-t0)/1350:.1f}]")
    print(f"({x},{y})", " ".join(o for o in out if not o.startswith("NCRISC")))
