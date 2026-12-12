#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""1.0 (A) vs 2.0 (B) device kernel cycles of one compare spec under the ttsim-perf timing model (ESTIMATED cycles).

Usage: ttsim_op_cycles.py --spec SPEC.json --out OUT.json [--define K=V ...] [--repeats 5] [--shape N,C,H,W]
       ttsim_op_cycles.py --case FILE.py:FUNC --out OUT.json [--repeats 5] [--cwd DIR]   (kernel level: timing.py
       kernel, a real ttnn op with the 2.0 switch flipped; the case must launch exactly one program per call)
--cwd runs timing.py there instead of in TT_METAL_HOME: kernel paths resolve against the cwd first, so a directory
holding only tt_metal/tt-llk/llk2/kernels/<kernel>.cpp times another version of that kernel (cycles are deterministic
across processes, so two versions can be compared run by run).
Run under the perf model with the worktree as TT_METAL_HOME:
  tools/llk2_regen/ttsim_env.sh bh_perf -- python tools/llk2_regen/ttsim_op_cycles.py --spec ... --out ...

Runs timing/timing.py op (--no-reset, --iters 1, one warmup per side; A B A B ...), whose ns columns overflow under
ttsim, then reads the profiler's cpp_device_perf_report.csv ($TT_METAL_HOME/generated/profiler/.logs/, rewritten by
each process) and takes DEVICE KERNEL END CYCLE - START CYCLE per program, in launch order: warmup A, warmup B, then
alternating samples. --define adds a define to both sides (e.g. a timing-only kernel variant); --shape replaces
every streamed input's shape. Writes the per-side cycles, medians and diff % ((B - A) / A, negative = B faster).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--spec")
    ap.add_argument("--case")
    ap.add_argument("--out", required=True)
    ap.add_argument("--define", action="append", default=[])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--shape")
    ap.add_argument("--cwd")
    a = ap.parse_args()

    if bool(a.spec) == bool(a.case):
        ap.error("give one of --spec and --case")
    spec = json.loads(Path(a.spec).read_text()) if a.spec else {"name": a.case, "a": {}, "b": {}, "inputs": []}
    for d in a.define:
        k, _, v = d.partition("=")
        for side in ("a", "b"):
            spec[side].setdefault("defines", {})[k] = v or "1"
    if a.shape:
        shape = [int(x) for x in a.shape.split(",")]
        for inp in spec["inputs"]:
            if inp.get("role") != "tile":
                inp["shape"] = shape
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    home = Path(os.environ.get("TT_METAL_HOME", HERE.parents[1]))
    report = home / "generated" / "profiler" / ".logs" / "cpp_device_perf_report.csv"
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        sp = Path(tmp) / "spec.json"
        sp.write_text(json.dumps(spec))
        cmd = [sys.executable, str(HERE / "timing" / "timing.py")]
        cmd += ["kernel", "--case", a.case] if a.case else ["op", "--spec", str(sp)]
        cmd += ["--out", str(Path(tmp) / "t.json")]
        cmd += ["--no-reset", "--iters", "1", "--warmup", "1", "--repeats", str(a.repeats)]
        with open(out.with_suffix(".log"), "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=a.cwd or home)
        if rc != 0:
            print(f"timing.py failed (rc={rc}); see {out.with_suffix('.log')}")
            return rc
        shutil.copy(report, out.with_suffix(".report.csv"))
    rows = list(csv.reader(open(out.with_suffix(".report.csv"))))
    h = rows[0]
    s, e = h.index("DEVICE KERNEL START CYCLE"), h.index("DEVICE KERNEL END CYCLE")
    cycles = [int(r[e]) - int(r[s]) for r in rows[1:]]
    want = 2 + 2 * a.repeats
    if len(cycles) != want:
        print(f"expected {want} programs in the report, found {len(cycles)}")
        return 1
    ca, cb = cycles[2::2], cycles[3::2]
    ma, mb = statistics.median(ca), statistics.median(cb)
    res = {
        "spec": a.spec,
        "case": a.case,
        "defines": a.define,
        "shape": a.shape,
        "estimated": "ttsim-perf timing model (bh_perf), not silicon",
        "a_cycles": ca,
        "b_cycles": cb,
        "a_median": ma,
        "b_median": mb,
        "diff_pct": (mb - ma) / ma * 100.0,
    }
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"{spec['name']} {a.define}: A {ma:.0f} B {mb:.0f} cycles, diff {res['diff_pct']:+.2f}% (estimated)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
