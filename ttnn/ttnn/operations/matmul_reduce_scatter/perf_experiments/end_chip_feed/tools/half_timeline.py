"""Per chip, per half: item k windows (TRISC_2 c_item: min start / max end), A load window, gate wait; per port unit
windows. usage: python3 half_timeline.py csv [devices]"""
import csv, sys, collections

path = sys.argv[1]
want = set(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else None
with open(path) as f:
    next(f)
    r = csv.reader(f)
    hdr = [h.strip() for h in next(r)]
    rows = list(r)
I = {h: i for i, h in enumerate(hdr)}
runs = collections.defaultdict(set)
for x in rows:
    runs[int(x[I["PCIe slot"]])].add(int(x[I["run host ID"]]))
US = 1350.0
for dev in sorted(runs):
    if want and dev not in want:
        continue
    last = max(runs[dev])
    ev = [x for x in rows if int(x[I["PCIe slot"]]) == dev and int(x[I["run host ID"]]) == last]
    ev.sort(key=lambda x: int(x[I["time[cycles since reset]"]]))
    open_ = {}
    zones = collections.defaultdict(list)
    for x in ev:
        core = (int(x[I["core_x"]]), int(x[I["core_y"]]))
        key = (core, x[I["RISC processor type"]], x[I["zone name"]])
        t = int(x[I["time[cycles since reset]"]])
        if x[I["type"]] == "ZONE_START":
            open_.setdefault(key, []).append(t)
        elif x[I["type"]] == "ZONE_END" and open_.get(key):
            zones[key].append((open_[key].pop(), t))
    t0 = min(s for (c, r_, z), v in zones.items() if z.endswith("-KERNEL") for s, _ in v)
    tend = max(e for (c, r_, z), v in zones.items() if z.endswith("-KERNEL") for _, e in v)
    mm = sorted({c for (c, r_, z) in zones if z == "c_item"}, key=lambda c: (c[1], c[0]))
    ys = sorted({c[1] for c in mm})
    half_of = {c: (0 if ys.index(c[1]) < len(ys) // 2 else 1) for c in mm}
    nports = len({c for (c, r_, z) in zones if z == "ps_unit"})
    print(f"== device {dev}: span {(tend - t0) / US:.1f} us, port cores {nports}")
    T = lambda t: (t - t0) / US
    for h in (0, 1):
        for risc, z in (("TRISC_2", "c_item"), ("NCRISC", "rd_a_load"), ("NCRISC", "rd_w_load"), ("NCRISC", "rd_gate")):
            per = collections.defaultdict(list)
            for (c, r_, zz), v in zones.items():
                if r_ == risc and zz == z and half_of.get(c) == h:
                    for k, se in enumerate(v):
                        per[k].append(se)
            if not per:
                continue
            ks = sorted(per)[:10]
            line = " ".join(
                f"{k}:[{T(min(s for s, _ in per[k])):5.1f},{T(max(e for _, e in per[k])):5.1f}]" for k in ks
            )
            print(f"  h{h} {risc:7s} {z:10s} {line}")
    for (c, r_, zz), v in sorted(zones.items()):
        if zz in ("ps_unit", "pr_unit", "ps_fence"):
            print(f"  port {c} {r_:6s} {zz:8s} " + " ".join(f"[{T(s):5.1f},{T(e):5.1f}]" for s, e in v))
