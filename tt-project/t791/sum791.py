#!/usr/bin/env python3
"""t791: one summary of every finished unit: the zone table per op (prof791.py's zones.json) and the single-op arm
timings (test_t791_ops.py's jsonl), from blx04 (data/t791/prof_<snap>/) and the fetched exabox run folders.

Usage: sum791.py [snapshot]   (default p2)   prints markdown
"""
import glob
import json
import os
import sys

R = "/home/smarton/fasth3/data/t791"
X = "/home/smarton/fasth3/data/exabox"
SNAP = sys.argv[1] if len(sys.argv) > 1 else "p2"
BLOCKS = 50
ROWS = ("op_ms", "math_kernel_ms", "MM-MATH-ISSUE_ms", "MM-DST-ACQUIRE_ms", "MM-ADDCMUL-PHASE@TRISC_1_ms",
        "CB-COMPUTE-WAIT-FRONT@TRISC_0_ms", "MM-IN0-WAIT_ms", "MM-IN1-WAIT_ms", "MM-PARTIALS-WAIT_ms",
        "MM-ADDEND-WAIT_ms", "CB-COMPUTE-RESERVE-BACK@TRISC_2_ms", "MM-OUT-RESERVE_ms", "MM-DST-WAIT_ms",
        "MM-ADDCMUL-PHASE@TRISC_2_ms", "MM-SWIGLU-ACQUIRE_ms", "MM-SWIGLU-COPY_ms", "MM-SWIGLU-SILU_ms",
        "MM-SWIGLU-MUL_ms", "MM-SWIGLU-DST-WAIT_ms", "MM-SWIGLU-PACK_ms")  # fmt: skip

profiles = {}  # (op, rows, box) -> folder
for d in sorted(glob.glob(f"{R}/prof_{SNAP}/*_table")):
    op, rows = os.path.basename(d)[: -len("_table")].rsplit("_", 1)
    profiles[(op, rows, "blx04")] = d
for d in sorted(glob.glob(f"{X}/exa-ops*-t791-*/profile_*")):
    op, rows = os.path.basename(d)[len("profile_") :].rsplit("_", 1)
    profiles[(op, rows, "exabox")] = d
cols = []
for (op, rows, box), d in sorted(profiles.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    if os.path.exists(f"{d}/zones.json") and os.path.exists(f"{d}/ops.complete"):
        meta = json.load(open(f"{d}/profile.json")) if os.path.exists(f"{d}/profile.json") else {}
        cols.append((f"{op} {rows} {box}", json.load(open(f"{d}/zones.json")), meta))
    else:
        print(f"- not finished: {op} {rows} {box} ({d})")
print(f"\n## Zones, ms per call: median (min-max) over chips x calls; one step has {BLOCKS} calls\n")
print("| zone | " + " | ".join(c[0] for c in cols) + " |")
print("|---|" + "---|" * len(cols))
cell = lambda z: f"{z['median']:.3f} ({z['min']:.3f}-{z['max']:.3f})" if z else "-"
for name in ROWS:
    print(f"| {name[:-3]} | " + " | ".join(cell(c[1]["zones"].get(name)) for c in cols) + " |")
print("| matmul cores per chip | " + " | ".join(str(c[1]["matmul_cores_per_chip"]) for c in cols) + " |")
print("| host wall per call | " + " | ".join(str(c[2].get("wall_ms", "-")) for c in cols) + " |")
print("| base config | " + " | ".join(str(c[2].get("base", "-")) for c in cols) + " |")

print("\n## Single-op arm timings (ms per call, best of the rounds; saved = table HiFi2 minus the arm, per step)\n")
for path in sorted(glob.glob(f"{X}/exa-ops*-t791-*/ops_*/ops_*.jsonl") + glob.glob(f"{R}/ops_{SNAP}/*/ops_*.jsonl")):
    recs = [json.loads(line) for line in open(path) if line.strip()]
    done = [r for r in recs if "ms" in r]
    errors = [r for r in recs if "error" in r]
    complete = os.path.exists(os.path.dirname(path) + "/ops.complete")
    print(f"### {os.path.basename(path)[:-6]} ({'complete' if complete else 'not complete'}, {path})")
    table = {r["fid"]: r["ms"] for r in done if r["key"] is None}
    for fid, ms in table.items():
        host = next(r["host_ms"] for r in done if r["key"] is None and r["fid"] == fid)
        print(f"- table {fid}: {ms} ms (host returns after {host} ms)")
    ref = table.get("ref_hifi2", table.get("hifi2"))  # a variant op times today's op in the same job
    for fid in ("hifi2", "lofi"):
        pinned = sorted((r for r in done if r["key"] is not None and r["fid"] == fid), key=lambda r: r["ms"])
        for r in pinned[:3]:
            saved = f", saves {(ref - r['ms']) * BLOCKS:.1f} ms per step" if ref else ""
            print(f"- pinned {fid} {r['key']}: {r['ms']} ms{saved}")
        if fid == "lofi" and ref and "lofi" in table:
            print(f"- table lofi saves {(ref - table['lofi']) * BLOCKS:.1f} ms per step")
    print(f"- candidates timed {len(done)}, failed {len(errors)}" + (f": {errors[0]['error'][:160]}" if errors else ""))
