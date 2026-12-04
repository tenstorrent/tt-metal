"""launches.py <profile_log_device.csv>: one line per launch of the lean program: span, NCRISC kernel-start skew,
slowest core (its start, read-barrier, write-barrier, end), and per-swapped-group stats. cycles."""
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
for run in runs:
    cores = {k: v for k, v in ev[run].items() if k[2] == "NCRISC" and "G6_LEAN_READ_ISSUE" in v}
    allk = [v[k[2] + "-KERNEL"] for k, v in ev[run].items() if (k[2] + "-KERNEL") in v]
    t0 = min(s for s, e in allk)
    t1 = max(e for s, e in allk)
    ks = sorted(v["NCRISC-KERNEL"][0] - t0 for v in cores.values())
    last = max(cores.items(), key=lambda kv: kv[1]["NCRISC-KERNEL"][1])
    lv = last[1]
    rb = lambda v: v["G6_LEAN_READ_BARRIER"][1] - v["G6_LEAN_READ_BARRIER"][0]
    wb = lambda v: v["G6_LEAN_WRITE_BARRIER"][1] - v["G6_LEAN_WRITE_BARRIER"][0]
    rbs = sorted(rb(v) for v in cores.values())
    wbs = sorted(wb(v) for v in cores.values())
    print(
        f"run {run}: span {t1-t0} nstart min/med/max {ks[0]}/{ks[len(ks)//2]}/{ks[-1]} | last core {last[0][:2]} "
        f"start {lv['NCRISC-KERNEL'][0]-t0} rb {rb(lv)} wb {wb(lv)} end {lv['NCRISC-KERNEL'][1]-t0} | rb med/max {rbs[len(rbs)//2]}/{rbs[-1]} wb med/max {wbs[len(wbs)//2]}/{wbs[-1]}"
    )
