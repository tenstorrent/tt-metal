#!/usr/bin/env python3
"""Producer / consumer / own-read role of every sparse_ring_sdpa worker core, from the program factory's rules
(sparse_ring_sdpa_program_factory.cpp: Q blocks split row-major over the grid ~:1373, groups ~:1591, producer = lowest
core index ~:1615; a core whose Q blocks span two heads joins no group).

Usage: core_roles.py --heads 14 --q-blocks-per-head 470 --grid 7x9 --phys-x 1,2,3,4,6,7,8 --phys-y 1,2,3,4,5,7,8,9,10
       [--check CORE_TABLE] [--json OUT]
Defaults are WH 4x8 at UC6 15 s (rows/device 30080 -> 470 Q blocks of 64 rows; 14 local heads; 7x9 SDPA grid).
--phys-x/--phys-y map logical worker x/y to NOC0 coordinates (WH: column 5 is DRAM, row 6 ethernet). For another arch,
read them from the profile CSV's core_x/core_y of the compute cores, or from mesh_device.worker_core_from_logical_core."""
import argparse
import json
import re

ap = argparse.ArgumentParser()
ap.add_argument("--heads", type=int, default=14)
ap.add_argument("--q-blocks-per-head", type=int, default=470)
ap.add_argument("--grid", default="7x9")
ap.add_argument("--phys-x", default="1,2,3,4,6,7,8")
ap.add_argument("--phys-y", default="1,2,3,4,5,7,8,9,10")
ap.add_argument("--check", help="per-core table printed by analyze_sum_profile.py, to compare roles")
ap.add_argument("--json")
a = ap.parse_args()
GX, GY = (int(v) for v in a.grid.split("x"))
PX = [int(v) for v in a.phys_x.split(",")]
PY = [int(v) for v in a.phys_y.split(",")]
N, cores = a.heads * a.q_blocks_per_head, GX * GY
base, extra = divmod(N, cores)
info, start = [], 0
for i in range(cores):
    c = base + (1 if i < extra else 0)
    info.append(
        dict(
            i=i,
            lx=i % GX,
            ly=i // GX,
            phys=[PX[i % GX], PY[i // GX]],
            start=start,
            count=c,
            h0=start // a.q_blocks_per_head,
            h1=(start + c - 1) // a.q_blocks_per_head,
            head=None,
            role="-",
        )
    )
    start += c
groups = {}
for d in info:
    if d["h0"] == d["h1"]:
        groups.setdefault(d["h0"], []).append(d["i"])
for h, m in groups.items():
    for i in m:
        info[i]["head"] = h
        info[i]["role"] = "-" if len(m) < 2 else ("P" if i == min(m) else "C")
for y in range(GY):
    print(
        " ".join(
            f"{info[y * GX + x]['role']}{'' if info[y * GX + x]['head'] is None else info[y * GX + x]['head']:<3}"
            for x in range(GX)
        )
    )
if a.check:
    want = {}
    for line in open(a.check):
        m = re.match(r"\s*\((\d+),\s*(\d+)\)\s+(producer|consumer|own-read)", line)
        if m:
            want[(int(m[1]), int(m[2]))] = {"producer": "P", "consumer": "C", "own-read": "-"}[m[3]]
    bad = [d for d in info if want.get(tuple(d["phys"])) != d["role"]]
    print(f"checked {len(want)} profiled cores: {len(bad)} mismatches")
if a.json:
    json.dump(info, open(a.json, "w"), indent=1)
