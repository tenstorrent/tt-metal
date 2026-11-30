#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-op, per-zone, per-RISC duration (max over cores, us) from profile_log_device.csv.
usage: zones.py <profile_log_device.csv> [run-index...]  (run index = order of run host IDs)"""
import csv, sys
from collections import defaultdict

path = sys.argv[1]
f = open(path)
hdr = f.readline()
mhz = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
rd = csv.reader(f)
cols = [c.strip() for c in next(rd)]
ix = {c: i for i, c in enumerate(cols)}
starts = {}
dur = defaultdict(lambda: defaultdict(float))  # (run, zone, risc) -> core -> cycles
runs = []
for r in rd:
    run, zone, typ = r[ix["run host ID"]].strip(), r[ix["zone name"]].strip(), r[ix["type"]].strip()
    core = (r[ix["core_x"]].strip(), r[ix["core_y"]].strip())
    risc = r[ix["RISC processor type"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    if run not in runs:
        runs.append(run)
    key = (run, zone, risc, core)
    if typ == "ZONE_START":
        starts[key] = t
    elif typ == "ZONE_END" and key in starts:
        dur[(run, zone, risc)][core] += t - starts.pop(key)
sel = [int(a) for a in sys.argv[2:]] or range(len(runs))
for i in sel:
    run = runs[i]
    print(f"--- run {i} (host id {run})")
    rows = sorted(((z, r, max(d.values()) / mhz) for (ru, z, r), d in dur.items() if ru == run), key=lambda x: (x[1], -x[2]))
    for z, r, us in rows:
        if "FW" in z:
            continue
        print(f"  {r:7s} {z:24s} {us:9.2f}")
