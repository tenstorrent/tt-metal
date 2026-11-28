"""core_spans.py CSV [--launch -1] : per-core kernel span grid (cycles) of one launch of a profile_log_device.csv.

Prints, for each RISC with a KERNEL zone, a grid indexed by the core's NoC0 (x, y) of: end of the kernel zone
relative to the earliest kernel start of that launch (the finishing time), plus the launch's span.
"""
import collections
import sys


def main():
    path = sys.argv[1]
    which = int(sys.argv[2]) if len(sys.argv) > 2 else -1
    starts = collections.defaultdict(dict)
    ends = collections.defaultdict(dict)
    with open(path) as f:
        next(f)
        next(f)
        for line in f:
            p = line.split(",")
            zone = p[10].strip()
            if not zone.endswith("-KERNEL"):
                continue
            run = int(p[7])
            key = (int(p[1]), int(p[2]), p[3].strip())
            t = int(p[5])
            if p[11].strip() == "ZONE_START":
                starts[run][key] = t
            else:
                ends[run][key] = t
    runs = sorted(starts)
    run = runs[which]
    t0 = min(starts[run].values())
    t1 = max(ends[run].values())
    print(f"run {run}  launches {len(runs)}  span {t1 - t0} cyc = {(t1 - t0) / 1.35:.0f} ns")
    riscs = sorted({k[2] for k in starts[run]})
    for risc in riscs:
        cores = {(x, y): ends[run][(x, y, r)] - t0 for (x, y, r) in starts[run] if r == risc}
        xs = sorted({c[0] for c in cores})
        ys = sorted({c[1] for c in cores})
        print(f"{risc}: kernel end (cycles after first start), rows = NoC0 y, cols = NoC0 x")
        print("     " + "".join(f"{x:>7}" for x in xs))
        for y in ys:
            print(f"{y:>4} " + "".join(f"{cores[(x, y)]:>7}" if (x, y) in cores else "      ." for x in xs))


if __name__ == "__main__":
    main()
