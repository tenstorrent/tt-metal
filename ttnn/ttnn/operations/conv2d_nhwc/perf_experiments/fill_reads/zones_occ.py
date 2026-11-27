"""Per-occurrence zone stats: for each (risc, zone, k-th occurrence on a core): start (rel. to the core's
earliest kernel start across RISCs) and duration, p50/max over cores. usage: zones_occ.py profile_log_device.csv"""
import csv, sys, collections, statistics

path = sys.argv[1]
f = open(path)
first = f.readline()
freq = 1350.0
rows = list(csv.reader(f))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
starts = collections.defaultdict(list)
occ = collections.defaultdict(list)
t0 = {}
for r in rows[1:]:
    core = (r[ix["core_x"]].strip(), r[ix["core_y"]].strip())
    risc = r[ix["RISC processor type"]].strip()
    name = r[ix["zone name"]].strip()
    typ = r[ix["type"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    if name.endswith("-KERNEL") and typ == "ZONE_START":
        t0[core] = min(t0.get(core, t), t)
    k = (core, risc, name)
    if typ == "ZONE_START":
        starts[k].append(t)
    elif typ == "ZONE_END" and starts[k]:
        s = starts[k].pop()
        occ[k].append((s, t - s))
g = collections.defaultdict(lambda: ([], []))
gmin = min(t0.values())
for (core, risc, name), lst in occ.items():
    for i, (s, d) in enumerate(sorted(lst)):
        g[(risc, name, i)][0].append((s - gmin) / freq)
        g[(risc, name, i)][1].append(d / freq)
for (risc, name, i), (ss, ds) in sorted(g.items()):
    if "FW" in name or i > 3:
        continue
    print(
        f"{risc:8s} {name:24s} #{i} n={len(ds):4d} start p50={statistics.median(ss):8.2f} max={max(ss):8.2f} | dur p50={statistics.median(ds):8.2f} max={max(ds):8.2f} us"
    )
