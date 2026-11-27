#!/usr/bin/env python3
"""t806: FF up's zone table with the math thread's un-zoned calls zoned (prof791.py's zones.json of each profile
item of a fetched exabox run), ms per call (median over chips), one column per item, and what is left in no zone.

Usage: sum806.py [run folder ...]   (default: every /home/smarton/fasth3/data/exabox/exa-ff1z-t806-*)   prints markdown
"""
import glob
import json
import os
import sys

X = "/home/smarton/fasth3/data/exabox"
BLOCKS = 50
# Six own sum slots per thread (SUM_COUNT 8: 16 overflows the TRISC firmware). Not zoned in this set, so left in
# "in no zone": the Dst acquire before each matmul (0.037 ms per call in task #791's run 2).
MATH = ("MM-STARTUP_ms", "MM-BLOCK-INIT_ms", "MM-MATH-ISSUE_ms", "MM-COMMIT_ms", "MM-SWIGLU-ALL_ms")
UNPACK = ("MM-IN0-WAIT_ms", "MM-IN1-WAIT_ms", "MM-PARTIALS-WAIT_ms", "MM-UNPACK-ISSUE_ms")
PACK = ("MM-OUT-RESERVE_ms", "MM-DST-WAIT_ms", "MM-PACK_ms", "MM-SWIGLU-DST-WAIT_ms", "MM-SWIGLU-PACK_ms")
HEAD = ("op_ms", "mm_TRISC_1_kernel_ms", "MM-MATH-MAIN_ms")

runs = sys.argv[1:] or sorted(glob.glob(f"{X}/exa-ff1z-t806-*"))
cols = {}  # item folder name -> zones
for run in runs:
    for f in sorted(glob.glob(f"{run}/profile_*/zones.json")):
        d = json.load(open(f))
        z = {k: v["median"] for k, v in d["zones"].items() if k.endswith("_ms")}
        meta = json.load(open(os.path.join(os.path.dirname(f), "profile.json")))
        z["_cores"], z["_base"], z["_wall"] = d["matmul_cores_per_chip"], meta["base"], meta["wall_ms"]
        cols[os.path.basename(os.path.dirname(f))[len("profile_") :]] = z
if not cols:
    sys.exit("no zones.json found")


def row(label, values, digits=3):
    print(f"| {label} | " + " | ".join("" if v is None else f"{v:.{digits}f}" for v in values) + " |")


def rows(keys):
    for k in keys:
        if any(k in z for z in cols.values()):
            row(k[: -len("_ms")], [z.get(k) for z in cols.values()])


def left(z, total, keys):
    return z[total] - sum(z.get(k, 0.0) for k in keys) if total in z else None


print("| ms per call | " + " | ".join(cols) + " |")
print("|---" * (len(cols) + 1) + "|")
rows(HEAD)
rows(MATH)
row("math thread, in no zone (inside kernel_main)", [left(z, "MM-MATH-MAIN_ms", MATH) for z in cols.values()])
row("the same, ms per step (50 calls)", [(left(z, "MM-MATH-MAIN_ms", MATH) or 0) * BLOCKS for z in cols.values()], 1)
row("math thread, outside kernel_main", [left(z, "mm_TRISC_1_kernel_ms", ("MM-MATH-MAIN_ms",)) if "MM-MATH-MAIN_ms" in z else None
    for z in cols.values()])  # fmt: skip
rows(("mm_TRISC_0_kernel_ms", "MM-UNPACK-MAIN_ms", "CB-COMPUTE-WAIT-FRONT@TRISC_0_ms") + UNPACK)
rows(("mm_TRISC_2_kernel_ms", "MM-PACK-MAIN_ms", "CB-COMPUTE-RESERVE-BACK@TRISC_2_ms") + PACK)
shown = set(HEAD + MATH + UNPACK + PACK) | {"mm_TRISC_0_kernel_ms", "MM-UNPACK-MAIN_ms", "mm_TRISC_2_kernel_ms",
    "MM-PACK-MAIN_ms", "CB-COMPUTE-WAIT-FRONT@TRISC_0_ms", "CB-COMPUTE-RESERVE-BACK@TRISC_2_ms"}  # fmt: skip
rows(sorted({k for z in cols.values() for k in z if k.endswith("_ms")} - shown))
for name, z in cols.items():
    print(f"- {name}: blocking {z['_base']}, matmul cores per chip {z['_cores']}, host wall per call {z['_wall']} ms")
