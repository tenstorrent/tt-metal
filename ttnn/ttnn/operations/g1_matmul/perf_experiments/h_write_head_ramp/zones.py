"""Head-ramp view of the LONGEST program in a device zone log (profile_log_device.csv copy).
usage: python3 zones.py <csv>... -> per log: span; percentiles over cores of the first rd_barrier end, first cmp_matmul
end... first wr_write start; and the aggregate count of BRISC wr_write zone ENDS (row-group writes) per 1 us bin."""
import csv, sys, collections, statistics


def load(path):
    lines = open(path).read().splitlines()
    mhz = float(lines[0].split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.reader(lines[1:]))
    hdr = [h.strip() for h in rows[0]]
    ix = {h: i for i, h in enumerate(hdr)}
    by_run = collections.defaultdict(list)
    for r in rows[1:]:
        by_run[r[ix["run host ID"]].strip()].append(r)
    span = lambda rs: max(int(r[ix["time[cycles since reset]"]]) for r in rs) - min(
        int(r[ix["time[cycles since reset]"]]) for r in rs
    )
    run = max(by_run, key=lambda k: span(by_run[k]))
    rs = by_run[run]
    t0 = min(int(r[ix["time[cycles since reset]"]]) for r in rs)
    open_, acc = {}, collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rs:
        key = (
            r[ix["core_x"]].strip(),
            r[ix["core_y"]].strip(),
            r[ix["RISC processor type"]].strip(),
            r[ix["zone name"]].strip(),
        )
        t = (int(r[ix["time[cycles since reset]"]]) - t0) / mhz
        typ = r[ix["type"]].strip()
        if typ == "ZONE_START":
            open_.setdefault(key, []).append(t)
        elif typ == "ZONE_END" and open_.get(key):
            acc[(key[2], key[3])][(key[0], key[1])].append((open_[key].pop(), t))
    return span(rs) / mhz, acc


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p / 100 * len(v)))]


maps = [a[6:] for a in sys.argv[1:] if a.startswith("--map=")]
for path in [a for a in sys.argv[1:] if not a.startswith("--")]:
    sp, acc = load(path)
    print(f"== {path.split('/')[-1]}: span {sp:.2f} us")
    for risc, zone, which in [
        ("NCRISC", "rd_barrier", "firstE"),
        ("TRISC_0", "cmp_matmul", "firstS"),
        ("BRISC", "wr_wait_out", "firstE"),
        ("BRISC", "wr_write", "firstS"),
        ("NCRISC", "rd_split_write", "firstS"),
        ("BRISC", "wr_write", "lastE"),
        ("NCRISC", "rd_barrier", "lastE"),
    ]:
        cores = acc.get((risc, zone))
        if not cores:
            continue
        if which == "firstS":
            v = [min(s for s, _ in c) for c in cores.values()]
        elif which == "firstE":
            v = [min(e for _, e in c) for c in cores.values()]
        else:
            v = [max(e for _, e in c) for c in cores.values()]
        print(
            f"  {risc:7} {zone:16} {which}: p10 {pct(v,10):6.2f} p50 {pct(v,50):6.2f} p90 {pct(v,90):6.2f} "
            f"max {max(v):6.2f} (cores {len(v)})"
        )
    ends = collections.Counter()
    for z in [("BRISC", "wr_write"), ("NCRISC", "rd_split_write")]:
        for c in acc.get(z, {}).values():
            for s, e in c:
                ends[int(e)] += 1 if z[0] == "BRISC" else 0
    if ends:
        mx = max(ends)
        print("  wr_write ends / us: " + " ".join(f"{ends.get(i, 0)}" for i in range(mx + 1)))

    # --map=RISC:ZONE:firstS|firstE|lastE|sum  -> per-core grid of that statistic
    for m in maps:
        risc, zone, stat = m.split(":")
        cores = acc.get((risc, zone), {})
        f = {
            "firstS": lambda c: min(s for s, _ in c),
            "firstE": lambda c: min(e for _, e in c),
            "lastE": lambda c: max(e for _, e in c),
            "sum": lambda c: sum(e - s for s, e in c),
        }[stat]
        xs = sorted({int(x) for x, _ in cores})
        ys = sorted({int(y) for _, y in cores})
        print(f"  map {m} (x={xs})")
        for y in ys:
            print(
                f"   y={y:2d} "
                + " ".join(f"{f(cores[(str(x), str(y))]):6.2f}" if (str(x), str(y)) in cores else "   -  " for x in xs)
            )
