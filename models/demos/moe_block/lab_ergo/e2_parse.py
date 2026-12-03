# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""LAB E2: map an ops_perf_results CSV's generic ops to results/e2_runlog.jsonl (same order), print per-row cost.

python models/demos/moe_block/lab_ergo/e2_parse.py <csv> [runlog] [--freq-ghz 1.35]
Per variant: median DEVICE KERNEL DURATION of the timed calls (i >= 1) at each R, and the slope between the
smallest and largest R = ns a row (fixed launch / setup cost removed).
"""
import csv
import json
import statistics
import sys
from collections import defaultdict

args = [a for a in sys.argv[1:] if not a.startswith("--")]
freq = 1.35
if "--freq-ghz" in sys.argv:
    freq = float(sys.argv[sys.argv.index("--freq-ghz") + 1])
path = args[0]
log = args[1] if len(args) > 1 else "models/demos/moe_block/lab_ergo/results/e2_runlog.jsonl"
rows = [r for r in csv.DictReader(open(path)) if "Generic" in r.get("OP CODE", "") or "generic" in r.get("OP CODE", "")]
recs = [json.loads(l) for l in open(log) if '"i"' in l]
print(f"{len(rows)} generic ops in the CSV, {len(recs)} calls in the log")
assert len(rows) == len(recs), "CSV and runlog disagree: clear the runlog before a profiled run"
dur = defaultdict(lambda: defaultdict(list))
for r, rec in zip(rows, recs):
    if rec["i"] >= 1:
        dur[rec["name"]][rec["R"]].append(float(r["DEVICE KERNEL DURATION [ns]"]))
for name, byr in dur.items():
    rs = sorted(byr)
    med = {R: statistics.median(v) for R, v in byr.items()}
    spread = {R: (max(v) - min(v)) / statistics.median(v) for R, v in byr.items()}
    line = "  ".join(f"R={R}: {med[R] / 1000:.1f} us (n={len(byr[R])}, spread {spread[R] * 100:.1f}%)" for R in rs)
    if len(rs) >= 2:
        ns = (med[rs[-1]] - med[rs[0]]) / (rs[-1] - rs[0])
        line += f"  => {ns:.1f} ns/row = {ns * freq:.0f} cycles/row"
    print(f"{name:24s} {line}")
