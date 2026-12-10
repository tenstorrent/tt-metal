"""rd_a_load / rd_w_load per device from the last run in profile_log_device.csv: window [first start, last end] and
per-core summed time (max / mean over cores with the zone). usage: python3 zones_a.py [csv]"""
import collections, csv, sys

path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
with open(path) as f:
    next(f)
    r = csv.reader(f)
    hdr = [h.strip() for h in next(r)]
    rows = list(r)
I = {h: i for i, h in enumerate(hdr)}
runs = collections.defaultdict(set)
for x in rows:
    runs[int(x[I["PCIe slot"]])].add(int(x[I["run host ID"]]))
for dev in sorted(runs):
    last = max(runs[dev])
    ev = [x for x in rows if int(x[I["PCIe slot"]]) == dev and int(x[I["run host ID"]]) == last]
    op, d = {}, collections.defaultdict(list)
    for x in ev:
        k = (x[I["core_x"]], x[I["core_y"]], x[I["RISC processor type"]], x[I["zone name"]])
        t = int(x[I["time[cycles since reset]"]])
        if x[I["type"]] == "ZONE_START":
            op.setdefault(k, []).append(t)
        elif x[I["type"]] == "ZONE_END" and op.get(k):
            s = op[k].pop()
            d[k[3]].append(((k[0], k[1]), s, t - s))
    t0 = min(s for z, v in d.items() if z.endswith("-KERNEL") for _, s, _ in v)
    t1 = max(s + dd for z, v in d.items() if z.endswith("-KERNEL") for _, s, dd in v)
    out = [f"dev{dev} span {(t1 - t0) / 1350:6.1f}"]
    for z in ("rd_a_load", "rd_w_load"):
        v = d.get(z, [])
        if not v:
            continue
        pc = collections.defaultdict(int)
        for c, s, dd in v:
            pc[c] += dd
        top = sorted(pc.values())
        w0 = (min(s for _, s, _ in v) - t0) / 1350
        w1 = (max(s + dd for _, s, dd in v) - t0) / 1350
        out.append(
            f"{z} win [{w0:5.1f},{w1:6.1f}] core-sum max {top[-1] / 1350:6.1f} mean {sum(top) / len(top) / 1350:6.1f} n={len(top)}"
        )
    print("  ".join(out))
