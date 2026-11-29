# Per-chunk gate/up waits (SE-GUXW/GUWW/GUPW wall-clock sums, one record a chunk) + SE-GU zone span, last run.
import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
for r in rd:
    z = r["zone name"]
    if z in ("SE-GUXW", "SE-GUWW", "SE-GUPW", "SE-GU"):
        rows[r["run host ID"]].append(r)
run = max(rows, key=int)
R = rows[run]
risc = sys.argv[2] if len(sys.argv) > 2 else "TRISC_0"
occ = collections.defaultdict(list)
for r in R:
    if r["RISC processor type"] != risc:
        continue
    occ[(r["zone name"], r["type"], r["PCIe slot"], r["core_x"], r["core_y"])].append(r)
t0 = min(int(r["time[cycles since reset]"]) for r in R)
per = collections.defaultdict(list)
for (z, typ, *core), lst in occ.items():
    lst.sort(key=lambda r: int(r["time[cycles since reset]"]))
    for i, r in enumerate(lst):
        if z == "SE-GU":
            per[("GU-" + typ, i // 1)].append((int(r["time[cycles since reset]"]) - t0) / M)
        else:
            per[(z, i)].append(int(r["data"]) / M)
for k in sorted(per):
    v = per[k]
    print(f"{k[0]:16s} chunk {k[1]}: med {st.median(v):7.1f} max {max(v):7.1f} min {min(v):7.1f} us (n={len(v)})")
