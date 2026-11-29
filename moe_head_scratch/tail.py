"""The op's last zones (the last run): python3 tail.py CSV"""
import csv, collections, sys

f = open(sys.argv[1])
next(f)
R = [r for r in csv.DictReader(f, skipinitialspace=True) if r["type"] in ("ZONE_START", "ZONE_END")]
run = max(int(r["run host ID"]) for r in R)
R = [r for r in R if int(r["run host ID"]) == run]
t0 = min(int(r["time[cycles since reset]"]) for r in R)
last = collections.defaultdict(int)
for r in R:
    if r["type"] == "ZONE_END":
        k = (r["zone name"], r["RISC processor type"])
        last[k] = max(last[k], int(r["time[cycles since reset]"]))
for k, t in sorted(last.items(), key=lambda kv: -kv[1])[:12]:
    print(f"  {(t - t0) / 1350:7.1f} us  {k[0]} {k[1]}")
