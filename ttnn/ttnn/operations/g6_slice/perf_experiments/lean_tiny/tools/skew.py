"""skew.py <profile_log_device.csv> [zone_suffix]: per core, kernel start / end (ns @1350 MHz) relative to the
launch's earliest kernel start, median over launches 2..N. tools/ has no __init__.py: never imported by ttnn."""
import collections
import csv
import statistics
import sys


def main():
    path = sys.argv[1]
    suffix = sys.argv[2] if len(sys.argv) > 2 else "-KERNEL"
    lines = open(path).read().splitlines()[1:]
    rows = list(csv.reader(lines))
    hdr = [h.strip() for h in rows[0]]
    ix = {h: i for i, h in enumerate(hdr)}
    ev = collections.defaultdict(dict)  # run -> (core, risc, zone) -> [start, end]
    for r in rows[1:]:
        zone = r[ix["zone name"]].strip()
        if not zone.endswith(suffix):
            continue
        key = ((int(r[ix["core_x"]]), int(r[ix["core_y"]])), r[ix["RISC processor type"]].strip(), zone)
        run = int(r[ix["run host ID"]])
        t = int(r[ix["time[cycles since reset]"]])
        slot = ev[run].setdefault(key, [None, None])
        if r[ix["type"]].strip() == "ZONE_START":
            slot[0] = t
        else:
            slot[1] = t
    runs = sorted(ev)[1:]
    per = collections.defaultdict(lambda: ([], []))
    spans = []
    for run in runs:
        t0 = min(v[0] for v in ev[run].values())
        t1 = max(v[1] for v in ev[run].values())
        spans.append((t1 - t0) / 1.35)
        for key, (s, e) in ev[run].items():
            per[key][0].append((s - t0) / 1.35)
            per[key][1].append((e - t0) / 1.35)
    print(f"launches={len(runs)} span_median_ns={statistics.median(spans):.0f}")
    for key in sorted(per, key=lambda k: statistics.median(per[k][0])):
        s, e = per[key]
        print(
            f"{key[0]!s:10s} {key[1]:7s} start={statistics.median(s):7.0f} end={statistics.median(e):7.0f} dur={statistics.median(e)-statistics.median(s):6.0f}"
        )


if __name__ == "__main__":
    main()
