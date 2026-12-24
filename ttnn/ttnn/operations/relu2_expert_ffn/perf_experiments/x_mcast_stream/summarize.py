# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""python summarize.py <ops_perf_results.csv> [results.json]: map generic_op rows (in order) to the bench keys."""

import csv
import json
import sys
from pathlib import Path

M_BLK = 4
csv_path = sys.argv[1]
res = json.load(open(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent / "results.json"))
rows = [r for r in csv.DictReader(open(csv_path)) if "generic" in r.get("OP CODE", "").lower()]
seq = res["seq"]
if len(seq) == 2 * len(rows) and seq[: len(rows)] == seq[len(rows) :]:  # test module imported twice under tracy
    seq = seq[: len(rows)]
assert len(rows) == len(seq), f"{len(rows)} generic rows vs {len(seq)} keys"
perf = {}
for key, r in zip(seq, rows):
    if key.startswith("correct/"):
        continue
    perf.setdefault(key, []).append(float(r["DEVICE KERNEL DURATION [ns]"]))
for key, ns in perf.items():
    rounds = res["perf"][key]["rounds"]
    kb = int(key.split("/kb")[1].split("/")[0])
    med = sorted(ns)[len(ns) // 2]
    mb = rounds * M_BLK * kb * 2048
    print(
        f"{key:32s} rounds={rounds:4d} ns={[int(v) for v in ns]} per_round={med / rounds:7.0f} mcast_GBps={mb / med:6.1f}"
    )
