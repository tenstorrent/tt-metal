# Per-core zone timeline of one program (run host id) of a device profiler CSV.
# usage: core_timeline.py <profile_log_device.csv> <run_id> [n_slowest]
import csv, sys
from collections import defaultdict

path, run, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3
rows = defaultdict(list)
with open(path) as f:
    next(f)
    r = csv.reader(f)
    next(r)
    for row in r:
        if len(row) < 12 or row[7].strip() != run:
            continue
        x, y, risc, t, name, typ = (
            int(row[1]),
            int(row[2]),
            row[3].strip(),
            int(row[5]),
            row[10].strip(),
            row[11].strip(),
        )
        rows[(x, y)].append((t, risc, name, typ))
spans = {}
for core, ev in rows.items():
    ks = [t for t, risc, name, typ in ev if name.endswith("-KERNEL") and typ == "ZONE_START"]
    ke = [t for t, risc, name, typ in ev if name.endswith("-KERNEL") and typ == "ZONE_END"]
    if ks and ke:
        spans[core] = (min(ks), max(ke))
t0 = min(s for s, e in spans.values())
order = sorted(spans, key=lambda c: spans[c][1] - t0, reverse=True)
for core in order[:n] + order[len(order) // 2 : len(order) // 2 + 1]:
    s, e = spans[core]
    print(f"core {core}: start +{s - t0} end +{e - t0} span {e - s}")
    open_ = {}
    for t, risc, name, typ in sorted(rows[core]):
        if "FW" in name or name.endswith("-KERNEL") or typ not in ("ZONE_START", "ZONE_END"):
            continue
        key = (risc, name)
        if typ == "ZONE_START":
            open_[key] = t
        elif key in open_:
            st = open_.pop(key)
            print(f"   {risc:8s} {name:28s} {st - s:6d} .. {t - s:6d}  ({t - st})")
