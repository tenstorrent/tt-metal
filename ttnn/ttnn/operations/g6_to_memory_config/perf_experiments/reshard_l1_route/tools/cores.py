#!/usr/bin/env python3
"""cores.py LOG_OR_CSV [--run N] : per-core kernel start offset and duration (cycles) of one launch.

LOG_OR_CSV: a run.sh log (the report dir is taken from its PROFILER CSV line) or a profile_log_device.csv.
Prints, for the median-span launch among launches 2.., every core's kernel start (relative to the earliest
kernel start of that launch) and duration, per RISC, plus the span.
"""
import collections
import csv
import statistics
import sys
from pathlib import Path

arg = Path(sys.argv[1])
if arg.suffix == ".log":
    line = [l for l in arg.read_text(errors="replace").splitlines() if "PROFILER CSV" in l][-1]
    arg = Path(line.split()[-1]).parent / "profile_log_device.csv"
rows = list(csv.reader(open(arg)))[2:]
zones = collections.defaultdict(dict)  # (run, x, y, risc) -> {start, end}
for r in rows:
    run, x, y, risc, t, name, typ = (
        int(r[7]),
        int(r[1]),
        int(r[2]),
        r[3].strip(),
        int(r[5]),
        r[10].strip(),
        r[11].strip(),
    )
    if not name.endswith("-KERNEL"):
        continue
    zones[(run, x, y, risc)]["start" if typ == "ZONE_START" else "end"] = t
runs = sorted({k[0] for k in zones})
spans = {}
for run in runs:
    ks = [k for k in zones if k[0] == run]
    s0 = min(zones[k]["start"] for k in ks)
    e1 = max(zones[k]["end"] for k in ks)
    spans[run] = e1 - s0
later = runs[1:] or runs
med_run = sorted(later, key=lambda r: spans[r])[len(later) // 2]
print(
    "spans (cyc):",
    [spans[r] for r in runs],
    "median run",
    med_run,
    "span",
    spans[med_run],
    f"= {spans[med_run]/1.35:.0f} ns",
)
ks = sorted([k for k in zones if k[0] == med_run], key=lambda k: (k[2], k[1], k[3]))
s0 = min(zones[k]["start"] for k in ks)
for k in ks:
    z = zones[k]
    print(
        f"  phys ({k[1]:2d},{k[2]:2d}) {k[3]:6s} start +{z['start'] - s0:5d}  dur {z['end'] - z['start']:5d}  end +{z['end'] - s0:5d}"
    )
