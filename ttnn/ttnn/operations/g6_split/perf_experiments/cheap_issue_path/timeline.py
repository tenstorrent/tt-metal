"""Per-core BRISC/NCRISC kernel timeline from a profiled bench run (perf idea C, experiment tool).

usage: python3 timeline.py <profile_log_device.csv> <bench stdout log>
For each impl block (BENCH_LAUNCHES line, launches 2..N), prints the median over launches of every
core's NCRISC/BRISC kernel start and end in ns, relative to the program's first kernel start.
"""

import collections
import csv
import re
import statistics
import sys

FREQ_GHZ = 1.35


def main(dev_csv, log):
    blocks = []
    for line in open(log):
        m = re.search(r"BENCH_LAUNCHES case=\S+ impl=(\S+) .*first_op=(\d+) last_op=(\d+)", line)
        if m:
            blocks.append((m.group(1), int(m.group(2)), int(m.group(3))))
    ev = collections.defaultdict(dict)  # op -> {(x,y,zone,type): cycles}
    with open(dev_csv) as f:
        next(f)
        for row in csv.DictReader(f, skipinitialspace=True):
            zone = row["zone name"]
            if not zone.endswith("-KERNEL"):
                continue
            op = int(row["run host ID"]) >> 10
            key = (int(row["core_x"]), int(row["core_y"]), zone.split("-")[0], row["type"])
            ev[op][key] = int(row["time[cycles since reset]"])
    for impl, first, last in blocks:
        per = collections.defaultdict(list)
        ends = []
        for op in range(first + 1, last + 1):  # launch 1 is outside the timed block
            e = ev.get(op)
            if not e:
                continue
            t0 = min(v for k, v in e.items() if k[3] == "ZONE_START")
            t1 = max(v for k, v in e.items() if k[3] == "ZONE_END")
            ends.append((t1 - t0) / FREQ_GHZ)
            for k, v in e.items():
                per[k[:3] + (k[3][5:],)].append((v - t0) / FREQ_GHZ)
        print(f"== {impl}: span median {statistics.median(ends):.0f} ns over {len(ends)} launches")
        cores = sorted({k[:2] for k in per})
        for c in cores:
            cells = []
            for risc in ("NCRISC", "BRISC"):
                s = per.get(c + (risc, "START"))
                t = per.get(c + (risc, "END"))
                if s and t:
                    cells.append(f"{risc[:2]} {statistics.median(s):4.0f}-{statistics.median(t):4.0f}")
            print(f"   core {c}: " + "  ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
