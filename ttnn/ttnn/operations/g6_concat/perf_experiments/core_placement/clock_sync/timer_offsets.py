# timer_offsets.py <run_left_first profile_log_device.csv> <run_right_first profile_log_device.csv> [h]
# Per-core timer offset (cycles, up to one constant) from the two clock_sync runs: the SYNC zone of a core
# is T + lat(c) + off(c); the second multicast of a run lands D later on its whole rectangle, so the mean
# of the two runs (left first, right first) cancels D. lat(c) = h * NoC0 hops from the master at physical
# (1,2) (h=0 ignores it). Writes timer_offsets_h<h>.json {"x,y" physical: off} and prints the estimated
# TRUE start grid (KERNEL start - off), whose spread is the real start skew.
import csv, json, statistics, sys
from collections import defaultdict


def grids(path):
    rows = list(csv.reader(open(path)))[2:]
    ks = defaultdict(dict)
    ss = defaultdict(dict)
    for r in rows:
        if r[11] != "ZONE_START":
            continue
        run, c, t = int(r[7]), (int(r[1]), int(r[2])), int(r[5])
        d = ks if r[10] == "NCRISC-KERNEL" else ss if r[10] == "SYNC" else None
        if d is not None:
            d[run][c] = min(t, d[run].get(c, t))
    runs = sorted(ss)[1:]

    def med(d):
        rel = defaultdict(list)
        for run in runs:
            t0 = min(d[run].values())
            for c, t in d[run].items():
                rel[c].append(t - t0)
        return {c: statistics.median(v) for c, v in rel.items()}

    return med(ks), med(ss)


k1, s1 = grids(sys.argv[1])
k2, s2 = grids(sys.argv[2])
h = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
M = (1, 2)
for s in (s1, s2):  # the master's SYNC is not an arrival: take the core below it, one hop back
    s[M] = s[(1, 3)] - h
lat = {c: h * (abs(c[0] - M[0]) + abs(c[1] - M[1])) for c in s1}
off = {c: (s1[c] + s2[c]) / 2 - lat[c] for c in s1}
m = min(off.values())
off = {c: v - m for c, v in off.items()}
ks = {c: (k1[c] + k2[c]) / 2 for c in k1}
true = {c: ks[c] - off[c] for c in ks}
m = min(true.values())
true = {c: v - m for c, v in true.items()}
xs = sorted({c[0] for c in off})
ys = sorted({c[1] for c in off})
for title, g in (
    ("timer offset", off),
    ("TRUE start (KERNEL start - timer offset)", true),
    ("profiled KERNEL start", {c: v - min(ks.values()) for c, v in ks.items()}),
):
    print(f"{title} (h={h:g}): spread {max(g.values()) - min(g.values()):.0f}")
    print("y\\x " + " ".join(f"{x:5d}" for x in xs))
    for y in ys:
        print(f"{y:3d} " + " ".join(f"{g[(x, y)]:5.0f}" for x in xs))
out = sys.argv[0].replace("timer_offsets.py", f"timer_offsets_h{h:g}.json")
json.dump({f"{x},{y}": v for (x, y), v in off.items()}, open(out, "w"), indent=0)
print("wrote", out)
