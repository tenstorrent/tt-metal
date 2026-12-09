"""Per-run zone table from profile_log_device.csv: per zone (RISC, name) median over launches of
(max over cores of start rel. to the run's earliest FW start, duration median over cores). Usage: zone_table.py CSV"""
import csv, sys, statistics as st
from collections import defaultdict

rows = list(csv.reader(open(sys.argv[1])))[2:]
runs = defaultdict(list)
for r in rows:
    if len(r) < 12:
        continue
    runs[int(r[7])].append(r)
ids = sorted(runs)
# group runs by core count signature (case) in order
out = defaultdict(lambda: defaultdict(list))
case_of = {}
for rid in ids:
    ev = runs[rid]
    cores = sorted({(r[1], r[2]) for r in ev})
    key = len(cores)
    t0 = min(int(r[5]) for r in ev)
    st_ = {}
    per = defaultdict(list)  # (risc,name) -> list of (start, dur)
    for r in ev:
        k = (r[1], r[2], r[3], r[10])
        if r[11] == "ZONE_START":
            st_[k] = int(r[5])
        elif r[11] == "ZONE_END" and k in st_:
            per[(r[3] if "TRISC" not in r[3] else r[3], r[10])].append((st_[k] - t0, int(r[5]) - st_[k]))
    span = max(int(r[5]) for r in ev) - t0
    out[key]["_span"].append(span)
    for z, l in per.items():
        out[key][z + ("start_max",)].append(max(s for s, _ in l))
        out[key][z + ("start_min",)].append(min(s for s, _ in l))
        out[key][z + ("dur_med",)].append(st.median(d for _, d in l))
        out[key][z + ("end_max",)].append(max(s + d for s, d in l))
for key, d in out.items():
    print(
        f"== cores={key} runs={len(d['_span'])} span_med={st.median(d['_span'][1:]) if len(d['_span'])>1 else d['_span'][0]} cyc"
    )
    zs = sorted({k[:2] for k in d if k != "_span"})
    for z in zs:
        g = lambda s: st.median(d[z + (s,)][1:] or d[z + (s,)])
        print(
            f"  {z[0]:7s} {z[1]:16s} start[min..max] {g('start_min'):7.0f}..{g('start_max'):7.0f}  dur_med {g('dur_med'):6.0f}  end_max {g('end_max'):7.0f} cyc"
        )
