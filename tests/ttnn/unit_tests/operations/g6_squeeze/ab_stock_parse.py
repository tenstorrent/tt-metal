# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Parse the profiler CSV of test_g6_squeeze_ab_stock.py.

Per case: stock check launch (k device ops), op check launch (1 GenericOp), N stock launches (N*k
ops), N op launches. A stock launch's device time is the sum of its k ops (stock may chain several,
e.g. typecast -> reshape -> fill_pad -> typecast for bfloat8_b). Prints the median per side."""
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(__file__))
from test_g6_squeeze_ab_stock import CASES, N_LAUNCH  # noqa: E402

GEN = "GenericOpDeviceOperation"
rows = list(csv.DictReader(open(sys.argv[1])))
ids = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CASES)
ns = lambda r: float(r["DEVICE KERNEL DURATION [ns]"])
i = 0
print(f"{'case':32s} {'stock ns':>10s} {'op ns':>10s} {'op/stock':>8s} stock_ops_per_call")
for cid in ids:
    k = 0
    while rows[i + k]["OP CODE"] != GEN:
        k += 1
    i += k + 1  # stock check + op check
    stock = [sum(ns(r) for r in rows[i + j * k : i + (j + 1) * k]) for j in range(N_LAUNCH)]
    i += N_LAUNCH * k
    op = [ns(r) for r in rows[i : i + N_LAUNCH]]
    assert all(r["OP CODE"] == GEN for r in rows[i : i + N_LAUNCH]), cid
    i += N_LAUNCH
    ms, mo = statistics.median(stock), statistics.median(op)
    print(f"{cid:32s} {ms:10.0f} {mo:10.0f} {mo / ms:8.3f} {k}")
