# span_table.py <tsv>...: per row of run.sh TSVs, kernel median ns and per-core span (cycles) from the
# run's profile_log_device.csv: median over cores and max over cores of the per-core span (latest
# kernel end minus earliest kernel start on that core, median over launches 2..), and the start skew.
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def spans(dev_csv):
    rows = list(csv.reader(open(dev_csv)))[2:]
    st = defaultdict(lambda: defaultdict(list))
    en = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r[10].endswith("-KERNEL"):
            (st if r[11] == "ZONE_START" else en)[int(r[7])][(int(r[1]), int(r[2]))].append(int(r[5]))
    runs = sorted(st)[1:]
    span = defaultdict(list)
    rel = defaultdict(list)
    for run in runs:
        t0 = min(min(v) for v in st[run].values())
        for c, v in st[run].items():
            span[c].append(max(en[run][c]) - min(v))
            rel[c].append(min(v) - t0)
    per_core = [statistics.median(v) for v in span.values()]
    skew = max(statistics.median(v) for v in rel.values())
    return statistics.median(per_core), max(per_core), skew


for tsv in sys.argv[1:]:
    for line in open(tsv):
        f = line.rstrip("\n").split("\t")
        if len(f) < 6 or not f[5].endswith(".csv"):
            continue
        med = [x for x in f[4].split() if x.startswith("median=")]
        dev = Path(f[5]).parent / "profile_log_device.csv"
        try:
            m, mx, sk = spans(dev)
            print(f"{f[0]:20s} {med[0] if med else '-':14s} span_med={m:6.0f} span_max={mx:6.0f} skew={sk:5.0f}")
        except Exception as e:  # noqa: BLE001
            print(f"{f[0]:20s} {med[0] if med else '-':14s} span: {e}")
