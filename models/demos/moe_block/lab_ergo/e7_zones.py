"""LAB E7: per-zone timeline of the fused norm from the device profiler log.
python3 e7_zones.py [profile_log_device.csv] [run index (default: the median-duration run)]
Per run (host id): each zone's per-core start / end relative to the earliest kernel start (us at 1.35 GHz), as
min / median / max over cores, and its duration median / max."""
import csv
import statistics as st
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler-chip2/.logs/profile_log_device.csv"
f = open(path)
hdr = f.readline()
mhz = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0]) if "CHIP_FREQ" in hdr else 1350.0
rows = list(csv.DictReader(f, skipinitialspace=True))
runs = defaultdict(lambda: defaultdict(dict))  # run -> (zone, core, risc) -> {start, end}
for r in rows:
    z = r["zone name"].strip()
    if not (z.startswith("E7_") or z.endswith("-KERNEL")):
        continue
    key = (z, (r["core_x"], r["core_y"]), r["RISC processor type"])
    d = runs[r["run host ID"]][key]
    t = int(r["time[cycles since reset]"])
    if r["type"].strip() == "ZONE_START":
        d.setdefault("start", t)
    else:
        d["end"] = t
ids = sorted(runs, key=int)
spans = []
for i in ids:
    ks = [v for (z, c, rs), v in runs[i].items() if z.endswith("-KERNEL") and "start" in v and "end" in v]
    t0, t1 = min(v["start"] for v in ks), max(v["end"] for v in ks)
    spans.append((t1 - t0, i, t0))
sel = sys.argv[2] if len(sys.argv) > 2 else None
print("runs: " + " ".join(f"{s / mhz * 1e3 / 1e3:.1f}" for s, _, _ in spans) + " us (kernel span)")
pick = sorted(spans)[len(spans) // 2] if sel is None else spans[int(sel)]
_, rid, t0 = pick
print(f"run {rid}: span {pick[0] / mhz:.2f} us")
by = defaultdict(list)
for (z, c, rs), v in runs[rid].items():
    if "start" in v and "end" in v:
        by[(z, rs)].append(((v["start"] - t0) / mhz, (v["end"] - t0) / mhz))
us = lambda x: f"{x:7.2f}"
print(f"{'zone':22} {'risc':7} {'n':>4}  start min/med/max          end min/med/max           dur med/max")
for (z, rs), L in sorted(by.items(), key=lambda kv: st.median(s for s, _ in kv[1])):
    s = [a for a, _ in L]
    e = [b for _, b in L]
    d = [b - a for a, b in L]
    print(f"{z:22} {rs:7} {len(L):4}  {us(min(s))}{us(st.median(s))}{us(max(s))}   {us(min(e))}{us(st.median(e))}{us(max(e))}   "
          f"{us(st.median(d))}{us(max(d))}")
