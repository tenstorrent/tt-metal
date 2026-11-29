import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
R = list(csv.DictReader(f, skipinitialspace=True))
run = max(int(r["run host ID"]) for r in R)
R = [r for r in R if int(r["run host ID"]) == run]
t0 = min(int(r["time[cycles since reset]"]) for r in R)
occ = collections.defaultdict(list)
for r in R:
    if r["type"] not in ("ZONE_START", "ZONE_END"):
        continue
    occ[(r["RISC processor type"], r["zone name"], r["type"], r["PCIe slot"], r["core_x"], r["core_y"])].append(
        (int(r["time[cycles since reset]"]) - t0) / M
    )
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for (risc, z, typ, *c), v in occ.items():
    v.sort()
    for i, t in enumerate(v):
        agg[(risc, z, i)][typ].append(t)
want = sys.argv[2].split(",") if len(sys.argv) > 2 else ["TRISC_0:SE-GU", "TRISC_0:SE-DOWNRS"]
for (risc, z, i), d in sorted(agg.items(), key=lambda kv: st.median(kv[1].get("ZONE_START", [0]))):
    if f"{risc}:{z}" in want and "ZONE_END" in d:
        s, e = st.median(d["ZONE_START"]), st.median(d["ZONE_END"])
        print(f"{risc} {z}#{i} {s:6.1f}->{e:6.1f} ({e-s:5.1f})")
