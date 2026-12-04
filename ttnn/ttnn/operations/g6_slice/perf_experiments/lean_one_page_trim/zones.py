"""zones.py <profile_log_device.csv>: per-launch zone breakdown of the lean / lean_one NCRISC kernel (launches 2..N of
the program that has G6_LEAN_READ_ISSUE zones). Medians over launches of: span, kernel-start skew, per-zone median/max
over cores, pre (kernel start -> read issue start), post (write barrier end -> kernel end). ns at 1.35 GHz."""
import csv, sys, statistics as st
from collections import defaultdict

ev = defaultdict(lambda: defaultdict(dict))
with open(sys.argv[1]) as f:
    next(f)
    r = csv.reader(f)
    next(r)
    for row in r:
        x, y, risc, t, run, zone, typ = (
            int(row[1]),
            int(row[2]),
            row[3].strip(),
            int(row[5]),
            int(row[7]),
            row[10].strip(),
            row[11].strip(),
        )
        d = ev[run][(x, y, risc)].setdefault(zone, [None, None])
        d[0 if typ == "ZONE_START" else 1] = t
runs = sorted(r for r in ev if any("G6_LEAN_READ_ISSUE" in z for z in ev[r].values()))
agg = defaultdict(list)
for run in runs[1:]:
    cores = {k: v for k, v in ev[run].items() if k[2] == "NCRISC" and "G6_LEAN_READ_ISSUE" in v}
    allk = [v[k[2] + "-KERNEL"] for k, v in ev[run].items() if (k[2] + "-KERNEL") in v]
    t0 = min(s for s, e in allk)
    t1 = max(e for s, e in allk)
    agg["span"].append(t1 - t0)
    agg["kstart_skew"].append(max(v["NCRISC-KERNEL"][0] for v in cores.values()) - t0)
    agg["kend_min"].append(min(v["NCRISC-KERNEL"][1] for v in cores.values()) - t0)
    zones = sorted({z for v in cores.values() for z in v if z.startswith("G6_")})
    for z in zones:
        ds = [v[z][1] - v[z][0] for v in cores.values() if z in v]
        agg[z + "_med"].append(st.median(ds))
        agg[z + "_max"].append(max(ds))
    agg["pre_med"].append(st.median(v["G6_LEAN_READ_ISSUE"][0] - v["NCRISC-KERNEL"][0] for v in cores.values()))
    agg["post_med"].append(st.median(v["NCRISC-KERNEL"][1] - v["G6_LEAN_WRITE_BARRIER"][1] for v in cores.values()))
print("runs", len(runs))
for k, v in agg.items():
    print(f"{k:28s} {st.median(v)/1.35:8.0f} ns  ({st.median(v):.0f} cyc)")
