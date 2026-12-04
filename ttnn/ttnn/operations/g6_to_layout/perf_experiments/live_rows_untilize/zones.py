# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""zones.py <profile_log_device.csv> [skip_first=1]: stage-zone table of one G6_TO_LAYOUT_STAGE_ZONES=1 run.

Per (RISC, zone): median duration in cycles over cores and launches (launch 1 skipped), and the median
start / end relative to the earliest *-KERNEL zone start of that core and launch (the kernel's t = 0).
"""
import csv
import statistics
import sys
from collections import defaultdict

path = sys.argv[1]
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 1
rows = []
with open(path, newline="") as f:
    next(f)  # ARCH line
    reader = csv.reader(f)
    header = [h.strip() for h in next(reader)]
    col = {h: i for i, h in enumerate(header)}
    for r in reader:
        if len(r) < len(header):
            continue
        rows.append(
            (
                int(r[col["run host ID"]]),
                (int(r[col["core_x"]]), int(r[col["core_y"]])),
                r[col["RISC processor type"]].strip(),
                r[col["zone name"]].strip(),
                r[col["type"]].strip(),
                int(r[col["time[cycles since reset]"]]),
            )
        )
runs = sorted({r[0] for r in rows})[skip:]
keep = set(runs)
starts = {}
spans = defaultdict(list)  # (risc, zone) -> [(run, core, start, end)]
for run, core, risc, zone, kind, t in rows:
    if run not in keep:
        continue
    key = (run, core, risc, zone)
    if kind == "ZONE_START":
        starts[key] = t
    elif kind == "ZONE_END" and key in starts:
        spans[(risc, zone)].append((run, core, starts.pop(key), t))
t0 = {}
for (risc, zone), items in spans.items():
    if zone.endswith("-KERNEL"):
        for run, core, s, e in items:
            t0[(run, core)] = min(t0.get((run, core), s), s)
print(f"# {path}: launches {len(runs)} (skip {skip}); cycles at 1350 MHz; rel = from the core's first *-KERNEL start")
print(f"{'RISC':<7} {'zone':<26} {'n':>4} {'dur_med':>8} {'start_rel':>9} {'end_rel':>8}")
order = ["BRISC", "NCRISC", "TRISC_0", "TRISC_1", "TRISC_2"]
for risc, zone in sorted(spans, key=lambda k: (order.index(k[0]) if k[0] in order else 9, k[1])):
    if zone.endswith("-FW"):
        continue
    items = spans[(risc, zone)]
    dur = statistics.median(e - s for _, _, s, e in items)
    rel_s = statistics.median(s - t0[(run, core)] for run, core, s, _ in items if (run, core) in t0)
    rel_e = statistics.median(e - t0[(run, core)] for run, core, _, e in items if (run, core) in t0)
    print(f"{risc:<7} {zone:<26} {len(items):>4} {dur:>8.0f} {rel_s:>9.0f} {rel_e:>8.0f}")
