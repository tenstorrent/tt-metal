# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Summarise test_g6_split_ab_stock.py's profiler CSV: median device kernel ns per call, stock vs g6_split.

usage: python3 ab_stock_report.py <ops_perf_results.csv or generated/profiler/.logs/cpp_device_perf_report.csv>
"""

import csv
import statistics
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from test_g6_split_ab_stock import AB_CASES, N_LAUNCHES  # noqa: E402

DUR = "DEVICE KERNEL DURATION [ns]"


def main(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:  # ops_perf_results*.csv says "OP CODE", cpp_device_perf_report.csv "OP NAME"
        r.setdefault("OP CODE", r.get("OP NAME", ""))
    rows = [r for r in rows if r.get(DUR) not in (None, "", "0")]
    i = 0
    print(f"{'case':18s} {'stock ns':>10s} {'progs':>5s} {'g6 ns':>10s} {'g6/stock':>8s}")
    for case in AB_CASES:
        name = case[0]
        stock_rows = []
        while i < len(rows) and "GenericOp" not in rows[i]["OP CODE"]:
            stock_rows.append(rows[i])
            i += 1
        ours = []
        while i < len(rows) and "GenericOp" in rows[i]["OP CODE"] and len(ours) < N_LAUNCHES:
            ours.append(float(rows[i][DUR]))
            i += 1
        per_call = len(stock_rows) // N_LAUNCHES if stock_rows else 0
        stock_calls = []
        for c in range(N_LAUNCHES):
            chunk = stock_rows[c * per_call : (c + 1) * per_call]
            if chunk:
                stock_calls.append(sum(float(r[DUR]) for r in chunk))
        s = statistics.median(stock_calls) if stock_calls else float("nan")
        o = statistics.median(ours) if ours else float("nan")
        ops = sorted({r["OP CODE"] for r in stock_rows})
        print(
            f"{name:18s} {s:10.0f} {per_call:5d} {o:10.0f} {o / s if s == s and s else float('nan'):8.2f}  {','.join(ops)}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
