# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Per-zone critical path of one moe_front launch from the device profiler CSV (``profile_log_device.csv``): for every zone name the
earliest start / latest end over all cores, relative to the earliest FW start of the LAST launch (the CSV holds all launches read
since the last clear: the last run id is used).  usage: prof_zones.py <csv> [freq_mhz=1350]"""

import csv
import sys
from collections import defaultdict

path = sys.argv[1]
mhz = float(sys.argv[2]) if len(sys.argv) > 2 else 1350.0
rows = []
with open(path) as f:
    f.readline()  # ARCH / freq line
    rd = csv.reader(f, skipinitialspace=True)
    hdr = next(rd)
    col = {h.strip(): i for i, h in enumerate(hdr)}
    for r in rd:
        if len(r) < len(hdr):
            continue
        rows.append(r)
zi, ti, ci = col["zone name"], col["time[cycles since reset]"], col["type"]
runi = col.get("run host ID")
xi, yi, ri = col["core_x"], col["core_y"], col["RISC processor type"]
ours = {int(r[runi]) for r in rows if r[zi].strip() in ("wd_x", "ww_weights")}  # launches of this program
last = max(ours) if ours else max(int(r[runi]) for r in rows)
sel = [r for r in rows if int(r[runi]) == last]
t0 = min(int(r[ti]) for r in sel)
open_ = {}
spans = defaultdict(list)  # zone -> [(start, end, core, risc)]
for r in sorted(sel, key=lambda r: int(r[ti])):
    key = (r[xi], r[yi], r[ri], r[zi])
    if "BEGIN" in r[ci] or "START" in r[ci]:
        open_[key] = int(r[ti])
    elif "END" in r[ci] and key in open_:
        spans[r[zi]].append((open_.pop(key), int(r[ti]), (r[xi], r[yi]), r[ri]))
us = lambda c: (c - t0) / mhz  # noqa: E731
print(f"run id {last}, {len(sel)} events, t0 = earliest event; times in us from t0 (freq {mhz} MHz)")
print(
    f"{'zone':26s} {'n':>4s} {'first start':>11s} {'last start':>10s} {'first end':>9s} {'last end':>9s} {'med dur':>8s} {'max dur':>8s}"
)
for z, sp in sorted(spans.items(), key=lambda kv: min(s[0] for s in kv[1])):
    d = sorted((e - s) / mhz for s, e, _c, _r in sp)
    print(
        f"{z:26s} {len(sp):4d} {us(min(s[0] for s in sp)):11.2f} {us(max(s[0] for s in sp)):10.2f} "
        f"{us(min(s[1] for s in sp)):9.2f} {us(max(s[1] for s in sp)):9.2f} {d[len(d)//2]:8.2f} {d[-1]:8.2f}"
    )

if len(sys.argv) > 3 and sys.argv[3].startswith(
    "--cores"
):  # --cores x,y;x,y  (profiler = physical NoC coordinates): every span of those cores
    for cc in sys.argv[3].split("=", 1)[1].split(";"):
        cx, cy = cc.split(",")
        print(f"--- core {cx},{cy}")
        rowsc = [(s_, e_, z, r_) for z, sp in spans.items() for s_, e_, c_, r_ in sp if c_ == (cx, cy)]
        for s_, e_, z, r_ in sorted(rowsc):
            print(f"  {us(s_):7.2f} {us(e_):7.2f} {(e_ - s_) / mhz:6.2f}  {r_:8s} {z}")
