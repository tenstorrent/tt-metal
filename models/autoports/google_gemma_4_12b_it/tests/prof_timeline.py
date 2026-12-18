"""Timeline of programs from a device-profiler log (tracy -r -p run): per program run (run host id, trace id counter)
on one chip: first FW start and last FW end over cores, core count, and the gap to the previous program.

Usage: python tests/prof_timeline.py <profile_log_device.csv> [chip (default: first)] [traced-only 0/1 (default 1)]
"""
import collections
import sys


def main():
    path = sys.argv[1]
    want = sys.argv[2] if len(sys.argv) > 2 else None
    traced = (sys.argv[3] if len(sys.argv) > 3 else "1") == "1"
    with open(path) as f:
        mhz = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        f.readline()
        span = {}
        cores = collections.defaultdict(set)
        for line in f:
            c = line.split(",")
            if len(c) < 12 or not c[10].endswith("-FW"):
                continue
            chip = c[0]
            if want is None:
                want = chip
            if chip != want or (traced and not c[8]):
                continue
            key = (c[7], c[8], c[9])
            t = int(c[5])
            s = span.setdefault(key, [1 << 62, 0])
            if c[11] == "ZONE_START":
                s[0] = min(s[0], t)
            else:
                s[1] = max(s[1], t)
            cores[key].add((c[1], c[2]))
    rows = sorted((v[0], v[1], k) for k, v in span.items() if v[1])
    prev = None
    tot_gap = 0.0
    for a, b, k in rows:
        gap = (a - prev) / mhz if prev is not None else 0.0
        tot_gap += max(gap, 0)
        print(
            f"run {k[0]:>6} trace {k[1]:>3}/{k[2]:>4} cores {len(cores[k]):>3} start {(a - rows[0][0]) / mhz:9.1f} "
            f"dur {(b - a) / mhz:8.1f} gap {gap:7.1f}"
        )
        prev = b
    print(
        f"programs {len(rows)}  first start -> last end {(rows[-1][1] - rows[0][0]) / mhz:.1f} us  sum of gaps {tot_gap:.1f} us"
    )


if __name__ == "__main__":
    main()
