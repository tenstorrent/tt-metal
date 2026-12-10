"""Per-chip timeline of one profiled call: per item ordinal, across matmul cores, the c_item / c_arr_wait /
rd_*_load windows (min start, max end, us from the chip's first kernel start) and per port core the unit windows.
usage: python3 timeline.py profile_log_device.csv [devices]"""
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
    zones = collections.defaultdict(list)  # (core, risc, zone) -> [(s, e)] in order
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
    print(f"== device {dev}: span {(tend - t0) / US:.1f} us")
    # per item ordinal (matmul cores: c_item on TRISC_0 / TRISC_2)
    for risc, z in (
        ("TRISC_1", "c_item"),
        ("TRISC_2", "c_item"),
        ("TRISC_0", "c_arr_wait"),
        ("NCRISC", "rd_w_load"),
        ("NCRISC", "rd_a_load"),
        ("BRISC", "wr_store"),
    ):
        per = collections.defaultdict(list)
        for (c, r_, zz), v in zones.items():
            if r_ == risc and zz == z and len(v) >= 1:
                for k, (s, e) in enumerate(v):
                    per[k].append((s, e))
        if not per:
            continue
        line = " ".join(
            f"{k}:[{(min(s for s, _ in v) - t0) / US:5.1f},{(max(e for _, e in v) - t0) / US:5.1f}]"
            for k, v in sorted(per.items())
        )
        print(f"  {risc:7s} {z:12s} {line}")
    for (c, r_, zz), v in sorted(zones.items()):
        if zz in ("ps_unit", "pr_unit", "ps_fence"):
            print(
                f"  port {c} {r_:6s} {zz:8s} " + " ".join(f"[{(s - t0) / US:5.1f},{(e - t0) / US:5.1f}]" for s, e in v)
            )
