"""Per port core: ps_unit / pr_unit windows of the last run per device (profile_log_device.csv). usage: port_zones.py csv"""
import collections, csv, sys

path = sys.argv[1]
rows = []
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
    open_, per = {}, collections.defaultdict(list)
    for x in ev:
        key = (int(x[I["core_x"]]), int(x[I["core_y"]]), x[I["RISC processor type"]].strip(), x[I["zone name"]].strip())
        t = int(x[I["time[cycles since reset]"]])
        if x[I["type"]].strip() == "ZONE_START":
            open_.setdefault(key, []).append(t)
        elif x[I["type"]].strip() == "ZONE_END" and open_.get(key):
            per[key].append((open_[key].pop(), t))
    t0 = min(s for k, v in per.items() if k[3].endswith("-KERNEL") for s, _ in v)
    t1 = max(e for k, v in per.items() if k[3].endswith("-KERNEL") for _, e in v)
    print(f"== dev {dev}: span {(t1 - t0) / 1350:.1f} us")
    for k in sorted(per):
        if k[3] in ("ps_unit", "pr_unit", "ps_fence", "ps_close"):
            v = per[k]
            busy = sum(e - s for s, e in v)
            print(
                f"   core ({k[0]:2d},{k[1]:2d}) {k[2]:6s} {k[3]:9s} n={len(v):3d} window [{(min(s for s,_ in v)-t0)/1350:6.1f},{(max(e for _,e in v)-t0)/1350:6.1f}] us busy {busy/1350:6.1f}"
            )
