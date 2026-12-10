"""corestat.py <profile_log_device.csv>: per launch, per core: kernel end relative to the launch's earliest kernel start (ns);
prints the median over launches 2..N of each core's end, and the slowest cores."""
import csv, sys, statistics, collections

f = open(sys.argv[1])
next(f)
rows = list(csv.DictReader(f, skipinitialspace=True))
st, en = {}, {}
for r in rows:
    if not r["zone name"].endswith("-KERNEL"):
        continue
    k = (int(r["run host ID"]), int(r["core_x"]), int(r["core_y"]), r["RISC processor type"])
    t = int(r["time[cycles since reset]"])
    (st if r["type"] == "ZONE_START" else en)[k] = t
runs = sorted({k[0] for k in st})[1:]
ends = collections.defaultdict(list)
starts = collections.defaultdict(list)
for run in runs:
    t0 = min(v for k, v in st.items() if k[0] == run)
    per = collections.defaultdict(list)
    for k, v in en.items():
        if k[0] == run:
            per[(k[1], k[2])].append((v - t0) / 1.35)
            starts[(k[1], k[2])].append((st[k] - t0) / 1.35)
    for c, v in per.items():
        ends[c].append(max(v))
med = {c: statistics.median(v) for c, v in ends.items()}
s = sorted(med.items(), key=lambda x: -x[1])
print(
    "cores",
    len(s),
    "max end",
    round(s[0][1]),
    "median end",
    round(statistics.median(med.values())),
    "median start",
    round(statistics.median([statistics.median(v) for v in starts.values()])),
    "max start",
    round(max(statistics.median(v) for v in starts.values())),
)
print("slowest:", [(c, round(v)) for c, v in s[:12]])
print("fastest:", [(c, round(v)) for c, v in s[-5:]])
