# Routing chain vs shared expert, last run: per zone (any RISC) earliest start / latest end, durations per occurrence.
import csv, sys, collections

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
for r in rd:
    rows[r["run host ID"]].append(r)
run = max((k for k, v in rows.items() if any(x["zone name"] == "SE-GU" for x in v)), key=int)
R = rows[run]
t0 = min(int(r["time[cycles since reset]"]) for r in R)
Z = collections.defaultdict(list)
open_ = {}
for r in sorted(R, key=lambda r: int(r["time[cycles since reset]"])):
    z = r["zone name"]
    if not z.startswith("SE-") or r["type"] not in ("ZONE_START", "ZONE_END"):
        continue
    k = (z, r["PCIe slot"], r["core_x"], r["core_y"], r["RISC processor type"])
    t = (int(r["time[cycles since reset]"]) - t0) / M
    if r["type"] == "ZONE_START":
        open_[k] = t
    elif k in open_:
        Z[z].append((open_.pop(k), t))
for z in sorted(Z):
    v = Z[z]
    if z.startswith("SE-R") or z in ("SE-GU", "SE-DOWNRS", "SE-DEFFIN"):
        d = sorted(e - s for s, e in v)
        print(
            f"{z:12s} n={len(v):4d} first start {min(s for s,_ in v):7.1f} last end {max(e for _,e in v):7.1f}  dur med {d[len(d)//2]:6.1f} max {d[-1]:6.1f} us"
        )
