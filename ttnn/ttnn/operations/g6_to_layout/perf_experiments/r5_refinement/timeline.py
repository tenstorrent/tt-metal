# timeline.py <run id> [bucket cycles]: per time bucket, blocks whose reads / writes ended in it and active cores
# (from the stage zones of a G6_TO_LAYOUT_STAGE_ZONES=1 capture, generated/profiler/.logs/profile_log_device.csv).
import collections, csv, sys

run = sys.argv[1]
bucket = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
f = open("generated/profiler/.logs/profile_log_device.csv")
next(f)
r = csv.reader(f)
next(r)
ev = collections.defaultdict(list)
t0 = None
for x in r:
    if x[7].strip() != run:
        continue
    t = int(x[5])
    t0 = t if t0 is None else min(t0, t)
    ev[((int(x[1]), int(x[2])), x[3].strip(), x[10].strip())].append((t, x[11].strip()))
ends = collections.Counter()
wends = collections.Counter()
last = {}
for (core, risc, z), e in ev.items():
    for t, typ in e:
        if typ != "ZONE_END":
            continue
        b = (t - t0) // bucket
        if risc == "NCRISC" and z in ("load_block", "load_rows_block"):
            ends[b] += 1
        if risc == "BRISC" and z in ("store_block", "store_tiles_block"):
            wends[b] += 1
        if risc == "BRISC" and z.startswith("g6_"):
            last[core] = t - t0
for b in range(max(list(ends) + list(wends)) + 1):
    active = sum(1 for v in last.values() if v >= b * bucket)
    print(f"{b * bucket:8d} reads_done={ends[b]:4d} writes_done={wends[b]:4d} cores_active={active}")
