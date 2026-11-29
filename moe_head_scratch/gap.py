"""Zones on one engine core (all RISCs) inside a window (us from head start, the chip's first kernel start)."""
import csv, sys, collections

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
X, Y, lo, hi = sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
rows = collections.defaultdict(list)
for r in rd:
    rows[r["run host ID"]].append(r)
run = max((k for k, v in rows.items() if any(r["zone name"] == "SE-GU" for r in v)), key=int)
R = rows[run]
chip = "15"
t0 = min(int(r["time[cycles since reset]"]) for r in R if r["PCIe slot"] == chip and r["zone name"].endswith("-KERNEL"))
open_ = {}
out = []
for r in sorted(
    (r for r in R if r["PCIe slot"] == chip and r["core_x"] == X and r["core_y"] == Y),
    key=lambda r: int(r["time[cycles since reset]"]),
):
    k = (r["RISC processor type"], r["zone name"])
    t = (int(r["time[cycles since reset]"]) - t0) / M
    if r["type"] == "ZONE_START":
        open_[k] = t
    elif r["type"] == "ZONE_END" and k in open_:
        s = open_.pop(k)
        if s < hi and t > lo:
            out.append((s, t, k))
for s, t, k in sorted(out):
    print(f"{k[0]:9s} {k[1]:22s} {s:7.1f} -> {t:7.1f} ({t-s:6.1f})")
