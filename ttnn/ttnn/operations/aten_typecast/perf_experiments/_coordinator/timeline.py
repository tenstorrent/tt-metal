"""Per-core event timeline (Perf 2): timeline.py <op_index> [device_log] — for one op (by order in the log), every
zone's START / END relative to that core's earliest kernel-start marker, median (and max) over cores, in ns, sorted.
Requires the profile_log_device.csv of the run (generated/profiler/.logs/ holds the newest run only)."""
import csv, statistics, sys
from collections import defaultdict

idx = int(sys.argv[1])
dev = sys.argv[2] if len(sys.argv) > 2 else "generated/profiler/.logs/profile_log_device.csv"
with open(dev) as f:
    hdr = f.readline()
    freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rd = csv.reader(f)
    next(rd)
    ev = defaultdict(list)  # op -> [(core, risc, name, typ, t)]
    order = []
    for r in rd:
        op = r[7].strip()
        if op not in ev:
            order.append(op)
        ev[op].append(((r[1].strip(), r[2].strip()), r[3].strip(), r[10].strip(), r[11].strip(), int(r[5])))
op = order[idx]
per_core = defaultdict(dict)
t0 = {}
for core, risc, name, typ, t in ev[op]:
    key = f"{risc}:{name}:{'S' if typ == 'ZONE_START' else 'E'}"
    per_core[core].setdefault(key, t)  # first occurrence
    if name.endswith("-FW") and typ == "ZONE_START":
        pass
for core, d in per_core.items():
    starts = [t for k, t in d.items() if k.endswith("KERNEL:S")]
    t0[core] = min(starts) if starts else min(d.values())
g0 = min(t0.values())
keys = defaultdict(list)
for core, d in per_core.items():
    for k, t in d.items():
        keys[k].append((t - t0[core]) / freq * 1000)
    keys["~core_start_vs_first_core"].append((t0[core] - g0) / freq * 1000)
print(f"op {op}: {len(per_core)} cores")
for k, v in sorted(keys.items(), key=lambda kv: statistics.median(kv[1])):
    if "-FW" in k:
        continue
    print(f"  {k:40s} p50={statistics.median(v):8.0f} max={max(v):8.0f} min={min(v):8.0f}")
