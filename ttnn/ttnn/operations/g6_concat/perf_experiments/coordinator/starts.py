# starts.py <profile_log_device.csv>: per launch-median, kernel start (min over RISCs) of each core, as a grid
import csv, sys, statistics
from collections import defaultdict

rows = list(csv.reader(open(sys.argv[1])))[2:]
st = defaultdict(lambda: defaultdict(list))  # run -> core -> starts
en = defaultdict(lambda: defaultdict(list))
for r in rows:
    if r[10].endswith("-KERNEL"):
        (st if r[11] == "ZONE_START" else en)[int(r[7])][(int(r[1]), int(r[2]))].append(int(r[5]))
runs = sorted(st)[1:]
rel = defaultdict(list)
span = defaultdict(list)
for run in runs:
    t0 = min(min(v) for v in st[run].values())
    for c, v in st[run].items():
        rel[c].append(min(v) - t0)
        span[c].append(max(en[run][c]) - min(v))
xs = sorted({c[0] for c in rel})
ys = sorted({c[1] for c in rel})
print("start (median over launches, cycles) | per-core span median")
print("y\\x " + " ".join(f"{x:5d}" for x in xs))
for y in ys:
    print(
        f"{y:3d} "
        + " ".join(f"{statistics.median(rel[(x,y)]):5.0f}" if (x, y) in rel else "    ." for x in xs)
        + "   | "
        + " ".join(f"{statistics.median(span[(x,y)]):5.0f}" if (x, y) in span else "    ." for x in xs)
    )
