# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Parse generated/profiler/.logs/profile_log_device.csv: per (chip, core, zone) mean duration (us) over the run's
programs, for the LAG-* zones and the kernel span (*-KERNEL). Usage: python perf_zones.py [csv]"""

import collections
import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
rows = list(csv.reader(open(path)))[2:]
open_ = {}
dur = collections.defaultdict(list)
for r in rows:
    chip, x, y, risc, name, typ, run = r[0], r[1], r[2], r[3], r[10], r[11], r[7]
    if not (name.startswith("LAG-") or name.endswith("-KERNEL")):
        continue
    key = (chip, x, y, risc, name, run)
    t = int(r[5])
    if typ == "ZONE_START":
        open_[key] = t
    elif typ == "ZONE_END" and key in open_:
        dur[(chip, f"{x},{y}", risc, name)].append((t - open_.pop(key)) / 1350.0)
for k in sorted(dur):
    v = dur[k][1:] or dur[k]  # drop the first (cold) call
    print(f"chip {k[0]} core {k[1]:6s} {k[2]:6s} {k[3]:22s} mean {sum(v)/len(v):8.2f} us  n={len(v)}")
