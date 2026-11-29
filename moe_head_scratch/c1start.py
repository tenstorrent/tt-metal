import csv, sys, collections

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
R = collections.defaultdict(list)
for r in rd:
    if r["RISC processor type"] == "TRISC_0" and r["zone name"] in ("SE-GU", "SE-DP", "SE-FN"):
        R[r["run host ID"]].append(r)
run = max(R, key=int)
rows = R[run]
t0 = min(int(r["time[cycles since reset]"]) for r in rows)
gu = collections.defaultdict(list)
last = collections.defaultdict(float)
for r in rows:
    t = (int(r["time[cycles since reset]"]) - t0) / M
    k = (r["core_x"], r["core_y"])
    if r["zone name"] == "SE-GU" and r["type"] == "ZONE_START":
        gu[k].append(t)
    if r["zone name"] in ("SE-DP", "SE-FN") and r["type"] == "ZONE_END" and t < 150 + 60:
        last[k] = max(last[k], t)
starts = sorted((sorted(v)[1], k) for k, v in gu.items() if len(v) > 1)
print("chunk1 GU start, latest 12 cores (x,y): start / last chunk-0 down-or-finish end")
for t, k in starts[-12:]:
    print(f"  {k}: {t:6.1f} / {last[k]:6.1f}")
import statistics as st

print("chunk-0 down/finish end: med", round(st.median(last.values()), 1), "max", round(max(last.values()), 1))
