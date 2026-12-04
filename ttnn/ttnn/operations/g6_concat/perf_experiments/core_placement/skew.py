# skew.py <profile_log_device.csv>: median over launches 2.. of the kernel start skew (max - min of each
# core's earliest *-KERNEL zone start, cycles), of the core span max (longest core start->end) and of the
# whole duration (max end - min start, cycles). One line: skew=.. span_max=.. dur=.. cores=..
import csv, statistics, sys
from collections import defaultdict

rows = list(csv.reader(open(sys.argv[1])))[2:]
st = defaultdict(lambda: defaultdict(list))
en = defaultdict(lambda: defaultdict(list))
for r in rows:
    if r[10].endswith("-KERNEL"):
        (st if r[11] == "ZONE_START" else en)[int(r[7])][(int(r[1]), int(r[2]))].append(int(r[5]))
sk, sp, du, nc = [], [], [], 0
for run in sorted(st)[1:]:
    s = {c: min(v) for c, v in st[run].items()}
    e = {c: max(v) for c, v in en[run].items()}
    sk.append(max(s.values()) - min(s.values()))
    sp.append(max(e[c] - s[c] for c in s))
    du.append(max(e.values()) - min(s.values()))
    nc = len(s)
print(
    f"skew={statistics.median(sk):.0f} span_max={statistics.median(sp):.0f} dur={statistics.median(du):.0f} cores={nc}"
)
