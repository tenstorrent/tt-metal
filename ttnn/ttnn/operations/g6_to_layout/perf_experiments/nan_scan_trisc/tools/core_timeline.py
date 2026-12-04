# nan_scan_trisc: per-core zone timeline (cycles from the core's first kernel start) of one run host id.
#   python3 core_timeline.py <profile_log_device.csv> <run_id|last> x,y [x,y ...]
import csv, sys, collections

path, run, cores = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = []
with open(path) as f:
    next(f)
    r = csv.reader(f)
    hdr = next(r)
    for row in r:
        rows.append(row)
runs = sorted({int(x[7]) for x in rows if x[7].strip().isdigit()})
if run == "last":
    cnt = collections.Counter(int(x[7]) for x in rows if x[7].strip().isdigit())
    run_id = max(r for r in runs if cnt[r] > 1000)
else:
    run_id = int(run)
want = {tuple(int(v) for v in c.split(",")) for c in cores}
by = collections.defaultdict(list)
for x in rows:
    if not x[7].strip().isdigit() or int(x[7]) != run_id:
        continue
    key = (int(x[1]), int(x[2]))
    if key not in want:
        continue
    by[key].append((int(x[5]), x[3].strip(), x[10].strip(), x[11].strip()))
for key in sorted(by):
    ev = sorted(by[key])
    t0 = min(t for t, risc, name, typ in ev if name.endswith("-KERNEL") and typ == "ZONE_START")
    print(f"== core {key} run {run_id}")
    stack = collections.defaultdict(list)
    out = []
    for t, risc, name, typ in ev:
        if typ == "ZONE_START":
            stack[(risc, name)].append(t)
        elif typ == "ZONE_END" and stack[(risc, name)]:
            s = stack[(risc, name)].pop()
            out.append((s - t0, t - t0, risc, name))
    for s, e, risc, name in sorted(out):
        if name.endswith("-FW"):
            continue
        print(f"  {risc:8s} {name:28s} {s:6d} {e:6d} ({e - s})")
