# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Map the newest ops_perf_results CSV's device-op rows (in order) to launches.jsonl entries."""
import csv
import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parents[5]
path = (
    sys.argv[1]
    if len(sys.argv) > 1
    else max(glob.glob(str(REPO / "generated/profiler/reports/*/ops_perf_results*.csv")), key=os.path.getmtime)
)
rows = list(csv.DictReader(open(path)))
rows = [r for r in rows if r.get("DEVICE KERNEL DURATION [ns]", "").strip()]
sels = [json.loads(l)["sel"] for l in open(HERE / "launches.jsonl")]
print(path, len(rows), "rows,", len(sels), "launches")
for s, r in zip(sels, rows):
    print(f"{s:28s} {float(r['DEVICE KERNEL DURATION [ns]']):12.0f} ns  {r.get('OP CODE','')}")
