# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Median DEVICE KERNEL DURATION per (case, route) from an ops_perf_results CSV of test_g6_arange_ab_stock.py."""
import csv
import statistics
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
cur, acc = None, {}
for r in rows:
    code = r.get("OP CODE", "")
    if r.get("OP TYPE", "") == "signpost":
        cur = code if code.startswith("ab:") and code != "ab:end" else None
        continue
    if cur is None:
        continue
    d = r.get("DEVICE KERNEL DURATION [ns]", "")
    if d:
        acc.setdefault(cur, []).append((code, float(d)))
cases = {}
for k, v in acc.items():
    _, case, route = k.split(":")
    cases.setdefault(case, {})[route] = (statistics.median(x for _, x in v), len(v), sorted({c for c, _ in v}))
for case, routes in cases.items():
    s = routes.get("stock")
    g = routes.get("g6")
    line = f"{case:16s}"
    for name, r in (("stock", s), ("g6", g)):
        line += f"  {name}={r[0]:>10.0f} (n={r[1]}, {','.join(r[2])})" if r else f"  {name}=   -- no program"
    if s and g:
        line += f"  ratio g6/stock={g[0] / s[0]:.3f}"
    print(line)
