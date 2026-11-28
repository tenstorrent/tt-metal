"""Per-core zone instance timeline for the N latest cores (last op). usage: core_tl.py <profile_log_device.csv> [N] [x,y ...]"""
import csv, sys, collections

p = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2
want = [tuple(map(int, a.split(","))) for a in sys.argv[3:]]
f = open(p)
f.readline()
rows = list(csv.DictReader(f, skipinitialspace=True))
last = max(int(r["run host ID"]) for r in rows)
rows = [r for r in rows if int(r["run host ID"]) == last]
t0 = min(
    int(r["time[cycles since reset]"]) for r in rows if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
)
ev = collections.defaultdict(list)
for r in rows:
    c = (int(r["core_x"]), int(r["core_y"]))
    ev[c].append(
        ((int(r["time[cycles since reset]"]) - t0) / 1350, r["RISC processor type"], r["zone name"], r["type"])
    )
kend = {c: max(t for t, _, z, ty in e if z.endswith("KERNEL")) for c, e in ev.items()}
cores = want or sorted(kend, key=lambda c: -kend[c])[:n]
for c in cores:
    print(f"== core {c} end {kend[c]:.1f}")
    open_ = {}
    for t, risc, z, ty in sorted(ev[c]):
        if z.endswith("FW") or z.endswith("KERNEL"):
            continue
        k = (risc, z)
        if ty == "ZONE_START":
            open_[k] = t
        elif k in open_:
            s = open_.pop(k)
            if z.startswith(("rd_barrier", "cmp_", "wr_a_wait", "wr_write", "rd_reserve")):
                print(f"  {risc:6s} {z:20s} {s:6.1f} -> {t:6.1f}")
