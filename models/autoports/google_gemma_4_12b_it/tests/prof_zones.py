"""Summarize device-profiler zones from a tracy run: per (run host id, zone): count, and over cores the max /
median of each core's summed duration (us at the CSV's chip frequency).

Usage: python tests/prof_zones.py <profile_log_device.csv> [zone-prefix]
"""
import collections
import statistics
import sys


def main():
    path = sys.argv[1]
    pre = sys.argv[2] if len(sys.argv) > 2 else ""
    with open(path) as f:
        head = f.readline()
        mhz = float(head.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        f.readline()
        starts = {}
        acc = collections.defaultdict(lambda: collections.defaultdict(float))  # (run, zone, risc) -> core -> cycles
        cnt = collections.Counter()
        span = collections.defaultdict(lambda: [1 << 62, 0])
        for line in f:
            c = line.split(",")
            if len(c) < 12:
                continue
            chip, x, y, risc, t, run, zone, typ = c[0], c[1], c[2], c[3], int(c[5]), c[7], c[10], c[11]
            if not zone.startswith(pre):
                continue
            key = (chip, x, y, risc, zone, run)
            if typ == "ZONE_START":
                starts[key] = t
            elif typ == "ZONE_END" and key in starts:
                d = t - starts.pop(key)
                acc[(run, zone, risc)][(chip, x, y)] += d
                cnt[(run, zone, risc)] += 1
                sp = span[(run, chip)]
                sp[0] = min(sp[0], t - d)
                sp[1] = max(sp[1], t)
    runs = sorted({k[0] for k in acc}, key=int)
    for r in runs:
        sp = [v[1] - v[0] for k, v in span.items() if k[0] == r]
        print(f"run {r}: zone span {max(sp)/mhz:.1f} us")
        for k in sorted(k for k in acc if k[0] == r):
            v = list(acc[k].values())
            print(
                f"  {k[1]:10s} {k[2]:7s} n={cnt[k]:4d} cores={len(v):3d} max {max(v)/mhz:8.1f} "
                f"median {statistics.median(v)/mhz:8.1f} us"
            )


if __name__ == "__main__":
    main()
