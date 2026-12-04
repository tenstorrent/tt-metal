# span.py <profile_log_device.csv>: per-core span summary over launches 2.. (cycles).
# core span = last kernel end - first kernel start on that core (both RISCs); N/B = NCRISC / BRISC
# kernel span alone. Prints medians over launches of: mean core span, max core span, mean N span,
# mean B span, and the whole-launch span (first start to last end over all cores).
import csv, sys, statistics
from collections import defaultdict

rows = list(csv.reader(open(sys.argv[1])))[2:]
ev = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # run -> (x,y,risc) -> typ -> [t]
for r in rows:
    if r[10].endswith("-KERNEL"):
        ev[int(r[7])][(int(r[1]), int(r[2]), r[3])][r[11]].append(int(r[5]))
runs = sorted(ev)[1:]
mean_core, max_core, mean_n, mean_b, launch = [], [], [], [], []
for run in runs:
    per_core = defaultdict(lambda: [1 << 62, 0])
    n_sp, b_sp = [], []
    for (x, y, risc), d in ev[run].items():
        s, e = min(d["ZONE_START"]), max(d["ZONE_END"])
        pc = per_core[(x, y)]
        pc[0] = min(pc[0], s)
        pc[1] = max(pc[1], e)
        (n_sp if risc.startswith("N") else b_sp).append(e - s)
    spans = [e - s for s, e in per_core.values()]
    mean_core.append(statistics.mean(spans))
    max_core.append(max(spans))
    mean_n.append(statistics.mean(n_sp))
    mean_b.append(statistics.mean(b_sp))
    launch.append(max(e for _, e in per_core.values()) - min(s for s, _ in per_core.values()))
m = statistics.median
print(
    f"core_span_mean={m(mean_core):.0f} core_span_max={m(max_core):.0f} "
    f"N_span={m(mean_n):.0f} B_span={m(mean_b):.0f} launch_cyc={m(launch):.0f}"
)
