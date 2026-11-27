"""Slowest cores: per-core zone timeline (start offset + duration, us). usage: zones_core.py [csv] [n_slowest]"""
import csv, sys, collections

path = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "-" else "generated/profiler/.logs/profile_log_device.csv"
nslow = int(sys.argv[2]) if len(sys.argv) > 2 else 4
f = open(path)
first = f.readline()
freq = 1350.0
if "CHIP_FREQ" in first:
    freq = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
rows = list(csv.reader(f))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
ev = collections.defaultdict(list)
for r in rows[1:]:
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc = r[ix["RISC processor type"]].strip()
    ev[core].append((int(r[ix["time[cycles since reset]"]]), risc, r[ix["type"]].strip(), r[ix["zone name"]].strip()))
t0 = min(t for L in ev.values() for t, *_ in L)
end = {c: max(t for t, *_ in L) for c, L in ev.items()}
order = sorted(end, key=lambda c: end[c])
print(
    "fastest",
    order[0],
    (end[order[0]] - t0) / freq,
    "median",
    order[len(order) // 2],
    (end[order[len(order) // 2]] - t0) / freq,
)
if nslow == 0:
    print(f"core_end_us p50 {(end[order[len(order)//2]]-t0)/freq:.1f} max {(end[order[-1]]-t0)/freq:.1f}")
    sys.exit(0)
for c in order[-nslow:] + [order[len(order) // 2]]:
    L = sorted(ev[c])
    st = collections.defaultdict(list)
    out = collections.defaultdict(list)
    for t, risc, typ, name in L:
        if typ == "ZONE_START":
            st[(risc, name)].append(t)
        elif typ == "ZONE_END" and st[(risc, name)]:
            s = st[(risc, name)].pop()
            out[(risc, name)].append(f"@{(s-t0)/freq:.1f}+{(t-s)/freq:.1f}")
    print(f"core {c} end {(end[c]-t0)/freq:.1f}")
    for (risc, name), v in sorted(out.items()):
        if name.endswith("-FW") or name.endswith("-KERNEL") or risc in ("TRISC_1", "TRISC_2"):
            continue
        print(f"   {risc:7s} {name:22s} {' '.join(v)}")
