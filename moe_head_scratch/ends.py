import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
R = list(csv.DictReader(f, skipinitialspace=True))
run = max(int(r["run host ID"]) for r in R)
R = [r for r in R if int(r["run host ID"]) == run]
t0 = min(int(r["time[cycles since reset]"]) for r in R)
end = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    if r["type"] == "ZONE_END" and r["zone name"].endswith("-KERNEL"):
        end[(r["core_x"], r["core_y"])][r["RISC processor type"]].append((int(r["time[cycles since reset]"]) - t0) / M)
grp = collections.defaultdict(list)
for (x, y), d in end.items():
    for risc, v in d.items():
        grp[(x, risc)].append(max(v))
for k in sorted(grp, key=lambda k: -st.median(grp[k]))[:14]:
    print(k, f"med {st.median(grp[k]):6.1f} max {max(grp[k]):6.1f} n={len(grp[k])}")
