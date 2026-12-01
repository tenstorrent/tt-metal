#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Group the GenericOp rows of a _r13_perf_ab.py profiler CSV run with R13_AB_EXTRA (k variants per case: base,
extras..., r13; case order) and print each variant's delta vs base.
usage: parse_abn.py <ops_perf_results.csv> <k> <case>[,<case>...] [<variant names, comma-separated>] [<reps>]
reps (R13_AB_REPS): each case holds reps x k rows (the variant sequence repeated); each variant's median is used."""
import csv, statistics, sys

rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("DEVICE KERNEL DURATION [ns]", "").strip()
        and "Generic" in r.get("OP CODE", "")]
k = int(sys.argv[2])
cases = sys.argv[3].split(",")
names = sys.argv[4].split(",") if len(sys.argv) > 4 else [f"v{i}" for i in range(k)]
reps = int(sys.argv[5]) if len(sys.argv) > 5 else 1
assert len(rows) == reps * k * len(cases), (len(rows), reps, k, len(cases))
worst = [0.0] * k
print(f"{'case':28s} " + " ".join(f"{n:>12s}" for n in names) + "  " + " ".join(f"{n + ' vs ' + names[0]:>18s}" for n in names[1:]))
for i, c in enumerate(cases):
    t = [
        statistics.median(float(rows[reps * k * i + r * k + j]["DEVICE KERNEL DURATION [ns]"]) for r in range(reps))
        for j in range(k)
    ]
    d = [(x / t[0] - 1) * 100 for x in t]
    if not c.startswith("lm_"):
        worst = [max(w, x) for w, x in zip(worst, d)]
    print(f"{c:28s} " + " ".join(f"{x:>12,.0f}" for x in t) + "  " + " ".join(f"{x:>+17.2f}%" for x in d[1:]))
print("worst perf-case delta vs base: " + ", ".join(f"{n} {w:+.2f}%" for n, w in zip(names[1:], worst[1:])))
