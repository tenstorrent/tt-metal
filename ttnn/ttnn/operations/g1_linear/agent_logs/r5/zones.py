"""Per-core zone timeline from profile_log_device.csv (last op only).
usage: zones.py <profile_log_device.csv> [zone ...]   prints per core: first start / last end (us from op start) per zone."""
import csv, sys, collections

path = sys.argv[1]
want = sys.argv[2:]
rows = []
with open(path) as f:
    f.readline()
    for r in csv.DictReader(f, skipinitialspace=True):
        rows.append(r)
# keep only the last run host ID
last = max(int(r["run host ID"]) for r in rows)
rows = [r for r in rows if int(r["run host ID"]) == last]
t0 = min(
    int(r["time[cycles since reset]"]) for r in rows if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
)
z = collections.defaultdict(lambda: [None, None, 0])
for r in rows:
    key = (int(r["core_x"]), int(r["core_y"]), r["zone name"])
    t = (int(r["time[cycles since reset]"]) - t0) / 1350.0
    e = z[key]
    if r["type"] == "ZONE_START":
        e[0] = t if e[0] is None else min(e[0], t)
        e[2] += 1
    else:
        e[1] = t if e[1] is None else max(e[1], t)
names = want or sorted({k[2] for k in z})
cores = sorted({(k[0], k[1]) for k in z}, key=lambda c: (c[1], c[0]))
for name in names:
    print(f"== {name}: end us (grid y rows, x cols)")
    ys = sorted({c[1] for c in cores})
    xs = sorted({c[0] for c in cores})
    ends = []
    for y in ys:
        line = []
        for x in xs:
            e = z.get((x, y, name))
            line.append(f"{e[1]:5.1f}" if e and e[1] is not None else "  -  ")
            if e and e[1] is not None:
                ends.append(e[1])
        print(f"y{y:2d} " + " ".join(line))
    if ends:
        ends.sort()
        print(f"   min {ends[0]:.1f} med {ends[len(ends)//2]:.1f} max {ends[-1]:.1f}")
