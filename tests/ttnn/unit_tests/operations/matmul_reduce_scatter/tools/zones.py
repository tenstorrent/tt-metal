"""Per-chip zone breakdown of the last matmul_reduce_scatter run in profile_log_device.csv (Perf 1 tool).
usage: python3 zones.py [profile_log_device.csv]"""
import csv, sys, collections, statistics as st

path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
rows = []
with open(path) as f:
    next(f)
    r = csv.reader(f)
    hdr = [h.strip() for h in next(r)]
    for row in r:
        rows.append(row)
I = {h: i for i, h in enumerate(hdr)}
runs = collections.defaultdict(set)
for row in rows:
    runs[int(row[I["PCIe slot"]])].add(int(row[I["run host ID"]]))
for dev in sorted(runs):
    last = max(runs[dev])
    ev = [x for x in rows if int(x[I["PCIe slot"]]) == dev and int(x[I["run host ID"]]) == last]
    open_ = {}
    durs = collections.defaultdict(list)  # (zone, risc) -> list of (core, start, dur)
    for x in ev:
        key = (x[I["core_x"]], x[I["core_y"]], x[I["RISC processor type"]], x[I["zone name"]])
        t = int(x[I["time[cycles since reset]"]])
        if x[I["type"]] == "ZONE_START":
            open_.setdefault(key, []).append(t)
        elif x[I["type"]] == "ZONE_END" and open_.get(key):
            s = open_[key].pop()
            durs[(x[I["zone name"]], x[I["RISC processor type"]])].append(((key[0], key[1]), s, t - s))
    ks = [s for (z, r), v in durs.items() if z.endswith("-KERNEL") for (_, s, _) in v]
    t0 = min(ks)
    t1 = max(s + d for (z, r), v in durs.items() if z.endswith("-KERNEL") for (_, s, d) in v)
    print(f"== device {dev} run {last}: kernel span {(t1 - t0) / 1350:.1f} us")
    for (z, risc), v in sorted(durs.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        per_core = collections.defaultdict(int)
        for c, s, d in v:
            per_core[c] += d
        tot = list(per_core.values())
        first = min(s for _, s, _ in v) - t0
        last_end = max(s + d for _, s, d in v) - t0
        print(
            f"  {risc:7s} {z:16s} n={len(v):5d} cores={len(per_core):3d} per-core sum us: mean {st.mean(tot)/1350:7.1f} "
            f"max {max(tot)/1350:7.1f}  window [{first/1350:6.1f}, {last_end/1350:6.1f}] us"
        )
