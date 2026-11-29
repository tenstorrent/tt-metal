"""Zones' start / end (us from the op's start) on the last run, slowest chip by the given zone: python3 zones.py CSV ZONE [ZONE ...]"""
import csv, collections, statistics as st, sys

f = open(sys.argv[1])
next(f)
names = set(sys.argv[2:])
R = [r for r in csv.DictReader(f, skipinitialspace=True) if r["type"] in ("ZONE_START", "ZONE_END")]
run = max(int(r["run host ID"]) for r in R)
R = [r for r in R if int(r["run host ID"]) == run]
t0 = min(int(r["time[cycles since reset]"]) for r in R)
Z = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    if r["zone name"] in names:
        Z[(r["zone name"], r["RISC processor type"])][r["type"]].append(
            (int(r["time[cycles since reset]"]) - t0) / 1350
        )
for k, v in sorted(Z.items(), key=lambda kv: max(kv[1]["ZONE_END"] or [0])):
    s, e = v["ZONE_START"], v["ZONE_END"]
    print(
        f"  {k[0]:10s} {k[1]:7s} n {len(e):4d} start med {st.median(s):6.1f} max {max(s):6.1f}  end med {st.median(e):6.1f} max {max(e):6.1f}"
    )
