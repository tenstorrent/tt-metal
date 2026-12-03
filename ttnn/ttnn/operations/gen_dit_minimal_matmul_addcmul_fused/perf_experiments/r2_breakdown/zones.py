"""Host-only: per-zone durations from a profile_log_device.csv. For every (RISC, zone): total per core (sum of all
occurrences), reported min / p50 / max over cores in us. Also the kernel span per RISC (first to last marker)."""
import csv
import sys
from collections import defaultdict
from statistics import median

FREQ = 1350.0
open_ = {}
tot = defaultdict(lambda: defaultdict(float))  # (risc, zone) -> core -> us
cnt = defaultdict(lambda: defaultdict(int))
span = defaultdict(lambda: [1 << 62, 0])
with open(sys.argv[1]) as f:
    next(f)
    rd = csv.reader(f)
    next(rd)
    for row in rd:
        if len(row) < 12:
            continue
        risc, zone, typ = row[3].strip(), row[10].strip(), row[11].strip()
        core = (row[1].strip(), row[2].strip())
        t = int(row[5])
        s = span[(risc, core)]
        s[0] = min(s[0], t)
        s[1] = max(s[1], t)
        key = (core, risc, zone)
        if typ == "ZONE_START":
            open_.setdefault(key, []).append(t)
        elif typ == "ZONE_END" and open_.get(key):
            t0 = open_[key].pop()
            tot[(risc, zone)][core] += (t - t0) / FREQ
            cnt[(risc, zone)][core] += 1
for risc, zone in sorted(tot):
    v = sorted(tot[(risc, zone)].values())
    c = sorted(cnt[(risc, zone)].values())
    print(
        f"{risc:8s} {zone:22s} cores={len(v):3d} n/core={c[len(c)//2]:5d}  min={v[0]:8.1f} p50={median(v):8.1f} max={v[-1]:8.1f} us"
    )
by = defaultdict(list)
for (risc, core), (a, b) in span.items():
    by[risc].append((b - a) / FREQ)
for risc in sorted(by):
    v = sorted(by[risc])
    print(f"SPAN {risc:8s} min={v[0]:.1f} p50={median(v):.1f} max={v[-1]:.1f} us")
