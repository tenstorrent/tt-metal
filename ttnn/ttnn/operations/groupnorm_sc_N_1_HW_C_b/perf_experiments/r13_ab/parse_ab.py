#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pair the GenericOp rows of a _r13_perf_ab.py profiler CSV (base, r13 per case, case order) with case names.
usage: parse_ab.py <ops_perf_results.csv> <case>[,<case>...]"""
import csv, sys

rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("DEVICE KERNEL DURATION [ns]", "").strip()
        and "Generic" in r.get("OP CODE", "")]
cases = sys.argv[2].split(",")
assert len(rows) == 2 * len(cases), (len(rows), len(cases))
worst = 0.0
for i, c in enumerate(cases):
    b = float(rows[2 * i]["DEVICE KERNEL DURATION [ns]"])
    r = float(rows[2 * i + 1]["DEVICE KERNEL DURATION [ns]"])
    d = (r / b - 1) * 100
    if not c.startswith("lm_"):
        worst = max(worst, d)
    print(f"{c:28s} {b:>12,.0f} {r:>12,.0f} {d:+6.2f}%")
print(f"worst perf-case delta {worst:+.2f}%")
