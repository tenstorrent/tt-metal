"""Summarize device-profiler zones: per (core,risc) total ns per zone, then p50/max over cores."""
import csv, sys, collections, statistics

f = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
freq = 1350.0
with open(f) as fh:
    hdr = fh.readline()
    if "CHIP_FREQ" in hdr:
        freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.reader(fh))
cols = [c.strip() for c in rows[0]]
ix = {c: i for i, c in enumerate(cols)}
open_ = {}
tot = collections.defaultdict(float)  # (zone,risc,core)->ns
kstart = {}
kend = {}
for r in rows[1:]:
    core = (r[ix["core_x"]].strip(), r[ix["core_y"]].strip())
    risc = r[ix["RISC processor type"]].strip()
    z = r[ix["zone name"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    ty = r[ix["type"]].strip()
    key = (core, risc, z)
    if ty == "ZONE_START":
        open_.setdefault(key, []).append(t)
    elif ty == "ZONE_END" and open_.get(key):
        s = open_[key].pop()
        tot[(z, risc, core)] += (t - s) / freq * 1000
agg = collections.defaultdict(list)
for (z, risc, core), ns in tot.items():
    agg[(z, risc)].append(ns)
print(f"{'zone':32s} {'risc':7s} {'n':>4s} {'p50_us':>9s} {'max_us':>9s} {'min_us':>9s}")
for (z, risc), v in sorted(agg.items(), key=lambda kv: -max(kv[1])):
    print(f"{z:32s} {risc:7s} {len(v):4d} {statistics.median(v)/1000:9.2f} {max(v)/1000:9.2f} {min(v)/1000:9.2f}")
