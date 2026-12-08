# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""med.py <ops_perf_results.csv> <pytest log>: per test (blocks of SR_LAUNCHES GenericOp launches, in
order), the median DEVICE KERNEL DURATION of launches 2..N, labelled by the test's SRS line."""

import csv
import re
import statistics
import sys

N = 12
rows = [r for r in csv.DictReader(open(sys.argv[1])) if "GenericOp" in r["OP CODE"]]
# the live SRS line of each test is followed by its PASSED marker (captured-output repeats are not)
labels = [m.group(1).strip() for m in re.finditer(r"(SRS case=[^\n]*)\nPASSED", open(sys.argv[2]).read())]
blocks = [rows[i : i + N] for i in range(0, len(rows), N)]
if len(blocks) != len(labels):
    print(f"WARNING: {len(blocks)} blocks vs {len(labels)} labels")
for lab, b in zip(labels, blocks):
    d = [float(r["DEVICE KERNEL DURATION [ns]"]) for r in b[1:]]
    cores = b[0]["CORE COUNT"]
    print(
        f"  {lab}  -> median {statistics.median(d):.0f} ns (min {min(d):.0f}, max {max(d):.0f}, n={len(d)}, csv cores={cores})"
    )
