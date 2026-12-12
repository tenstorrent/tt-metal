#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""1.0 (A) vs 2.0 (B) device kernel cycles of one kernel-level case under the ttsim-perf timing model (ESTIMATED).

Usage: ttsim_case_cycles.py --case FILE.py:FUNC --out OUT.json [--op-code SUBSTR] [--repeats 5] [--mesh RxC --fabric F]
Run under the perf model with the worktree as TT_METAL_HOME (bh_x4_perf for a 2x2 mesh):
  tools/llk2_regen/ttsim_env.sh bh_x4_perf -- python tools/llk2_regen/ttsim_case_cycles.py --case ... --mesh 2x2 ...

The case-file twin of ttsim_op_cycles.py: runs timing/timing.py kernel (--no-reset, --iters 1, one warmup per side;
A B A B ...), then reads the profiler's cpp_device_perf_report.csv ($TT_METAL_HOME/generated/profiler/.logs/) and
takes DEVICE KERNEL END CYCLE - START CYCLE of every program whose OP CODE contains --op-code. On a mesh one launch
is one program per device: a launch's cycles are the max over its devices (rows grouped by GLOBAL CALL COUNT).
Launch order: warmup A, warmup B, then alternating samples. Writes per-side cycles, medians and diff %
((B - A) / A, negative = B faster).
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
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--op-code", default="")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--mesh")
    ap.add_argument("--fabric")
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    home = Path(os.environ.get("TT_METAL_HOME", HERE.parents[1]))
    report = home / "generated" / "profiler" / ".logs" / "cpp_device_perf_report.csv"
    if report.exists():
        report.unlink()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        cmd = [sys.executable, str(HERE / "timing" / "timing.py"), "kernel", "--case", a.case]
        cmd += ["--out", str(Path(tmp) / "t.json"), "--no-reset", "--iters", "1", "--warmup", "1"]
        cmd += ["--repeats", str(a.repeats)]
        if a.mesh:
            cmd += ["--mesh", a.mesh]
        if a.fabric:
            cmd += ["--fabric", a.fabric]
        with open(out.with_suffix(".log"), "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=home)
        if rc != 0:
            print(f"timing.py failed (rc={rc}); see {out.with_suffix('.log')}")
            return rc
        shutil.copy(report, out.with_suffix(".report.csv"))
    rows = list(csv.reader(open(out.with_suffix(".report.csv"))))
    h = [c.strip() for c in rows[0]]
    s, e = h.index("DEVICE KERNEL START CYCLE"), h.index("DEVICE KERNEL END CYCLE")
    oc = h.index("OP CODE") if "OP CODE" in h else None
    gc = h.index("GLOBAL CALL COUNT") if "GLOBAL CALL COUNT" in h else None
    launches: OrderedDict = OrderedDict()
    for i, r in enumerate(rows[1:]):
        if oc is not None and a.op_code not in r[oc]:
            continue
        key = r[gc] if (gc is not None and a.mesh) else i
        launches.setdefault(key, []).append(int(r[e]) - int(r[s]))
    cycles = [max(v) for v in launches.values()]
    want = 2 + 2 * a.repeats
    if len(cycles) != want:
        print(f"expected {want} launches in the report, found {len(cycles)} (rows grouped: {len(launches)})")
        return 1
    ca, cb = cycles[2::2], cycles[3::2]
    ma, mb = statistics.median(ca), statistics.median(cb)
    res = {
        "case": a.case,
        "mesh": a.mesh,
        "estimated": "ttsim-perf timing model, not silicon",
        "simulator": os.environ.get("TT_METAL_SIMULATOR"),
        "compiler": os.environ.get("REGEN_COMPILER"),
        "a_cycles": ca,
        "b_cycles": cb,
        "a_median": ma,
        "b_median": mb,
        "diff_pct": (mb - ma) / ma * 100.0,
        "devices_per_launch": sorted({len(v) for v in launches.values()}),
    }
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"{a.case}: A {ma:.0f} B {mb:.0f} cycles, diff {res['diff_pct']:+.2f}% (estimated)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
