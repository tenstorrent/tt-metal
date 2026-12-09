# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pair test_gen_move_vs_stock.py's call labels with the profiler CSV and print medians.

Usage: python3 gen_move_vs_stock_report.py <ops_perf_results.csv> [labels.json]
Assumes every labelled call launched exactly one program (the bench's setups all give d != 0).
"""

import csv
import json
import os
import statistics
import sys


def main():
    csv_path = sys.argv[1]
    labels_path = (
        sys.argv[2]
        if len(sys.argv) > 2
        else os.path.join(os.environ.get("TT_METAL_HOME", "."), "generated", "gen_move_vs_stock_labels.json")
    )
    labels = json.load(open(labels_path))
    rows = [
        r for r in csv.DictReader(open(csv_path)) if r["OP CODE"] in ("MoveDeviceOperation", "GenericOpDeviceOperation")
    ]
    if len(rows) != len(labels):
        print(f"WARNING: {len(rows)} program rows vs {len(labels)} labelled calls")
    per = {}
    for (case, side), r in zip(labels, rows):
        if side.startswith("warm"):
            continue
        expect = "MoveDeviceOperation" if side == "stock" else "GenericOpDeviceOperation"
        assert r["OP CODE"] == expect, f"{case}/{side}: row is {r['OP CODE']}"
        per.setdefault(case, {}).setdefault(side, []).append(float(r["DEVICE KERNEL DURATION [ns]"]))
    print(f"{'case':28s} {'stock ns':>10s} {'g6 ns':>10s} {'g6/stock':>9s}")
    for case, d in per.items():
        s, g = statistics.median(d["stock"]), statistics.median(d["g6"])
        print(f"{case:28s} {s:10.0f} {g:10.0f} {g / s:9.2f}")


if __name__ == "__main__":
    main()
