import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
R = list(csv.DictReader(f, skipinitialspace=True))
run = max(int(r["run host ID"]) for r in R)
R = [r for r in R if int(r["run host ID"]) == run]
t0 = min(int(r["time[cycles since reset]"]) for r in R)
lo = t0 & 0xFFFFFFFF
per = collections.defaultdict(dict)
for r in R:
    z = r["zone name"]
    if z.startswith("RP-"):
        per[(r["PCIe slot"], r["core_x"], r["core_y"], r["RISC processor type"])][z] = (
            (int(r["data"]) - lo) & 0xFFFFFFFF
        ) / M
ph = collections.defaultdict(list)
for k, d in per.items():
    for z, t in d.items():
        ph[z].append(t)
for z in sorted(ph):
    print(z, f"med {st.median(ph[z]):6.1f} min {min(ph[z]):6.1f} max {max(ph[z]):6.1f} n={len(ph[z])}")
