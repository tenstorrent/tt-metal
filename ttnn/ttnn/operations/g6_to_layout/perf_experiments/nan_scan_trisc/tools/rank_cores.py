# nan_scan_trisc: per program run (>= 100 cores) of a device profile: kernel span and the slowest cores
# (end of each RISC's kernel, cycles from the run's first kernel start).
#   python3 rank_cores.py <profile_log_device.csv> [top=5] [runs: all | comma list of indexes into the big runs]
import csv, sys, collections

path = sys.argv[1]
top = int(sys.argv[2]) if len(sys.argv) > 2 else 5
sel = sys.argv[3] if len(sys.argv) > 3 else "all"
ev = collections.defaultdict(lambda: collections.defaultdict(dict))
with open(path) as f:
    next(f)
    r = csv.reader(f)
    next(r)
    for x in r:
        if not x[7].strip().isdigit():
            continue
        name = x[10].strip()
        if not name.endswith("-KERNEL"):
            continue
        run = int(x[7])
        core = (int(x[1]), int(x[2]))
        risc = x[3].strip()
        t = int(x[5])
        d = ev[run][core]
        if x[11].strip() == "ZONE_START":
            d.setdefault(risc + "_s", t)
        else:
            d[risc + "_e"] = t
big = [run for run in sorted(ev) if len(ev[run]) >= 100]
if sel != "all":
    big = [big[int(i)] for i in sel.split(",")]
for run in big:
    cores = ev[run]
    t0 = min(v for d in cores.values() for k, v in d.items() if k.endswith("_s"))
    ends = {c: max(v for k, v in d.items() if k.endswith("_e")) - t0 for c, d in cores.items()}
    span = max(ends.values())
    print(f"run {run}: cores {len(cores)} span {span} cyc ({span / 1.35:.0f} ns)")
    for c in sorted(ends, key=ends.get, reverse=True)[:top]:
        d = cores[c]
        g = lambda r: d.get(r + "_e", 0) - t0
        print(f"   core {c}: BR {g('BRISC')} NC {g('NCRISC')} T0 {g('TRISC_0')} T1 {g('TRISC_1')} T2 {g('TRISC_2')}")
