"""gt_parse.py LOG: per combo (GT_COMBO lines, in order) the DEVICE KERNEL DURATION of each launch, and from
profile_log_device.csv per core: NCRISC-KERNEL end, BRISC-KERNEL end (cycles after the run's earliest kernel
start) and the tail gap BRISC end - NCRISC end. Prints median / max of the gap and of the finish."""
import csv
import os
import re
import statistics
import sys
from collections import defaultdict

log = open(sys.argv[1], errors="replace").read()
csv_path = re.findall(r"SAFE_PYTEST: PROFILER CSV: (\S+)", log)[-1]
combos = re.findall(r"^GT_COMBO (\S+) (.*)$", log, re.M)
# The precompile collect pass prints the combos once before the real pass: keep the real pass's.
combos = combos[-len({c[0] for c in combos}) :]
ops = [r for r in csv.DictReader(open(csv_path)) if r.get("OP CODE", "Generic").startswith("Generic")]
n = len(ops) // max(len(combos), 1)
dev = os.path.join(os.path.dirname(csv_path), "profile_log_device.csv")
start = defaultdict(lambda: float("inf"))
end = {}
with open(dev) as f:
    next(f)
    for r in csv.DictReader(f, skipinitialspace=True):
        z = r["zone name"]
        if z not in ("BRISC-KERNEL", "NCRISC-KERNEL") or r["type"] != "ZONE_END" and r["type"] != "ZONE_START":
            continue
        run = int(r["run host ID"])
        t = int(r["time[cycles since reset]"])
        core = (int(r["core_x"]), int(r["core_y"]))
        if r["type"] == "ZONE_START":
            start[run] = min(start[run], t)
        else:
            end[(run, core, z)] = max(end.get((run, core, z), 0), t)
print(f"csv={csv_path}")
for ci, (name, info) in enumerate(combos):
    rows = ops[ci * n : (ci + 1) * n]
    for r in rows:
        run = int(r["GLOBAL CALL COUNT"])
        cores = {c for (rr, c, z) in end if rr == run}
        gaps, fin, nc_end = [], [], []
        for c in cores:
            br = end.get((run, c, "BRISC-KERNEL"))
            nc = end.get((run, c, "NCRISC-KERNEL"))
            if br is None or nc is None:
                continue
            gaps.append(br - nc)
            fin.append(max(br, nc) - start[run])
            nc_end.append(nc - start[run])
        if not gaps:
            print(f"{name:22s} kernel={r['DEVICE KERNEL DURATION [ns]']} (no per-core zones, run {run})")
            continue
        print(
            f"{name:22s} kernel={r['DEVICE KERNEL DURATION [ns]']:>7s} ns  tail gap med={statistics.median(gaps):.0f} "
            f"max={max(gaps)} cyc  finish med={statistics.median(fin):.0f} max={max(fin)}  "
            f"nc_end max={max(nc_end)}  cores={len(gaps)}  {info.split('exact=')[-1] and 'exact=' + info.split('exact=')[-1]}"
        )
