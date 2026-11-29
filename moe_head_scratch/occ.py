import csv, sys, collections, statistics as st

M = 1350.0
chip = sys.argv[2]
Z = sys.argv[3].split(",")
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
R = [r for r in rd if r["PCIe slot"] == chip]
run = max(int(r["run host ID"]) for r in R if r["zone name"] == "SE-GU")
R = [r for r in R if int(r["run host ID"]) == run]
t0 = min(int(r["time[cycles since reset]"]) for r in R)
occ = collections.defaultdict(list)
for r in R:
    if r["zone name"] in Z and r["type"] in ("ZONE_START", "ZONE_END"):
        occ[(r["zone name"], r["RISC processor type"], r["core_x"], r["core_y"], r["type"])].append(
            (int(r["time[cycles since reset]"]) - t0) / M
        )
agg = collections.defaultdict(list)
for (z, risc, x, y, t), v in occ.items():
    for i, tt in enumerate(sorted(v)):
        agg[(z, risc, i, t)].append(tt)
for z in Z:
    for risc in sorted(set(k[1] for k in agg if k[0] == z)):
        n = max(k[2] for k in agg if k[0] == z and k[1] == risc) + 1
        print(
            z,
            risc,
            " ".join(
                f"[{min(agg[(z,risc,i,'ZONE_START')]):.0f}-{max(agg[(z,risc,i,'ZONE_END')]):.0f}]"
                for i in range(min(n, 12))
            ),
        )
