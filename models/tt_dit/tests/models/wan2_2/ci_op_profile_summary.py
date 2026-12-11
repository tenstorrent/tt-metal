# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# CI EXPERIMENT BRANCH ONLY (not for merge): device time per op of a profiled run, from the newest
# ops_perf_results*.csv under a folder. Prints one table: op, calls and device-kernel time per device, share.
# With --copy-to DIR, also writes the CSV gzipped to DIR (e.g. under generated/test_reports/, which CI uploads).
# Usage: python ci_op_profile_summary.py <profiler output folder> <label> [--copy-to DIR]

import csv
import gzip
import shutil
import sys
from collections import defaultdict
from pathlib import Path

args = sys.argv[1:]
copy_to = None
if "--copy-to" in args:
    i = args.index("--copy-to")
    copy_to = Path(args[i + 1])
    del args[i : i + 2]
if len(args) != 2:
    sys.exit("usage: ci_op_profile_summary.py <profiler output folder> <label> [--copy-to DIR]")
folder, label = Path(args[0]), args[1]
reports = sorted(folder.rglob("ops_perf_results*.csv"), key=lambda p: p.stat().st_mtime)
if not reports:
    sys.exit(f"no ops_perf_results*.csv under {folder}")
report = reports[-1]
if copy_to is not None:
    copy_to.mkdir(parents=True, exist_ok=True)
    dest = copy_to / f"{report.name}.gz"
    with report.open("rb") as src, gzip.open(dest, "wb") as dst:
        shutil.copyfileobj(src, dst)
    print(f"OP_PROFILE {label} copied {report} to {dest}")
time_ns, calls, devices, rows = defaultdict(float), defaultdict(int), set(), 0
with report.open() as f:
    for row in csv.DictReader(f):
        rows += 1
        ns = row.get("DEVICE KERNEL DURATION [ns]", "").strip()
        if not ns:
            continue
        devices.add(row.get("DEVICE ID"))
        time_ns[row["OP CODE"]] += float(ns)
        calls[row["OP CODE"]] += 1
n = max(len(devices), 1)
total = sum(time_ns.values())
print(
    f"OP_PROFILE {label} report={report} rows={rows} timed_rows={sum(calls.values())} devices={n} "
    f"total_ms_per_device={total / n / 1e6:.3f}"
)
for op, ns in sorted(time_ns.items(), key=lambda kv: -kv[1]):
    print(
        f"OP_PROFILE {label} {op:<48} calls/dev={calls[op] / n:6.1f} ms/dev={ns / n / 1e6:9.3f} share={100 * ns / max(total, 1):5.1f}%"
    )
