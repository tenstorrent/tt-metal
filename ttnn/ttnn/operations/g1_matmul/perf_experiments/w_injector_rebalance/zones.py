"""Refinement 6 perf tooling: per-zone summary of the LONGEST program in profile_log_device.csv.
usage: python3 r6_zones.py [csv] [--cores x,y;x,y]  -> per (risc, zone): cores, execs/core, per-core sum p50/max,
first start / last end relative to the program start (us at the CSV's clock)."""
import csv, sys, collections, statistics

path = (
    sys.argv[1]
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--")
    else "generated/profiler/.logs/profile_log_device.csv"
)
lines = open(path).read().splitlines()
mhz = float(lines[0].split("CHIP_FREQ[MHz]:")[1].split(",")[0])
rows = list(csv.reader(lines[1:]))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
by_run = collections.defaultdict(list)
for r in rows[1:]:
    by_run[r[ix["run host ID"]].strip()].append(r)


def span(rs):
    t = [int(r[ix["time[cycles since reset]"]]) for r in rs]
    return max(t) - min(t)


run = max(by_run, key=lambda k: span(by_run[k]))
rs = by_run[run]
t0 = min(int(r[ix["time[cycles since reset]"]]) for r in rs)
open_ = {}
acc = collections.defaultdict(lambda: collections.defaultdict(list))  # (risc, zone) -> core -> [(s,e)]
for r in rs:
    key = (
        r[ix["core_x"]].strip(),
        r[ix["core_y"]].strip(),
        r[ix["RISC processor type"]].strip(),
        r[ix["zone name"]].strip(),
    )
    t = int(r[ix["time[cycles since reset]"]]) - t0
    typ = r[ix["type"]].strip()
    if typ == "ZONE_START":
        open_.setdefault(key, []).append(t)
    elif typ == "ZONE_END" and open_.get(key):
        s = open_[key].pop()
        acc[(key[2], key[3])][(key[0], key[1])].append((s, t))
print(f"run {run}: span {span(rs)/mhz*1e-3:.2f} us  ({mhz} MHz)")
print(f"{'risc':7} {'zone':22} {'cores':>5} {'ex':>4} {'p50us':>7} {'maxus':>7} {'firstS':>7} {'lastE':>7} {'p50E':>7}")
for (risc, zone), cores in sorted(acc.items()):
    sums = [sum(e - s for s, e in v) / mhz for v in cores.values()]
    ends = [max(e for _, e in v) / mhz for v in cores.values()]
    starts = [min(s for s, _ in v) / mhz for v in cores.values()]
    ex = statistics.median(len(v) for v in cores.values())
    print(
        f"{risc:7} {zone[:22]:22} {len(cores):5d} {ex:4.0f} {statistics.median(sums):7.2f} {max(sums):7.2f} "
        f"{min(starts):7.2f} {max(ends):7.2f} {statistics.median(ends):7.2f}"
    )

# Per-core map of one (risc, zone): end time (us from program start), --map RISC:ZONE[:sum]
for a in sys.argv[1:]:
    if a.startswith("--map="):
        risc, zone, *mode = a[6:].split(":")
        cores = acc[(risc, zone)]
        xs = sorted({int(x) for x, _ in cores})
        ys = sorted({int(y) for _, y in cores})
        print(f"map {risc}:{zone} {'sum' if mode else 'end'} (rows y, cols x={xs})")
        for y in ys:
            vals = []
            for x in xs:
                v = cores.get((str(x), str(y)))
                if v is None:
                    vals.append("   -  ")
                else:
                    t = sum(e - s for s, e in v) if mode else max(e for _, e in v)
                    vals.append(f"{t / mhz:6.2f}")
            print(f"y={y:2d} " + " ".join(vals))

# Timeline of one core: --core=x,y  -> every zone instance (risc, zone, start, end) in start order
for a in sys.argv[1:]:
    if a.startswith("--core="):
        cx, cy = a[7:].split(",")
        ev = []
        for (risc, zone), cores in acc.items():
            for s, e in cores.get((cx, cy), []):
                ev.append((s, e, risc, zone))
        print(f"core ({cx},{cy}) timeline (us)")
        for s, e, risc, zone in sorted(ev):
            if zone.endswith("-FW"):
                continue
            print(f"  {risc:7} {zone:22} {s / mhz:7.2f} -> {e / mhz:7.2f}  ({(e - s) / mhz:5.2f})")

# Per-core map of the k-th instance end of a zone: --nth=RISC:ZONE:k
for a in sys.argv[1:]:
    if a.startswith("--nth="):
        risc, zone, k = a[6:].split(":")
        k = int(k)
        cores = acc[(risc, zone)]
        xs = sorted({int(x) for x, _ in cores})
        ys = sorted({int(y) for _, y in cores})
        print(f"map {risc}:{zone} end of instance {k}")
        for y in ys:
            vals = []
            for x in xs:
                v = sorted(cores.get((str(x), str(y)), []))
                vals.append(f"{v[k][1] / mhz:6.2f}" if len(v) > k else "   -  ")
            print(f"y={y:2d} " + " ".join(vals))
