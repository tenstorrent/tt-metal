# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pair test_bench's labels with the profiler CSV; print per-(case, variant) medians of launches 2..12.
Usage: python3 report.py <ops_perf_results.csv> [labels.json]"""
import csv
import json
import os
import statistics
import sys


def main():
    labels_path = (
        sys.argv[2]
        if len(sys.argv) > 2
        else os.path.join(os.environ.get("TT_METAL_HOME", "."), "generated", "owf_labels.json")
    )
    labels = json.load(open(labels_path))
    rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["OP CODE"] == "GenericOpDeviceOperation"]
    rows = rows[-len(labels) :]
    if len(rows) != len(labels):
        print(f"WARNING: {len(rows)} rows vs {len(labels)} labels")
    per = {}
    for (case, v), r in zip(labels, rows):
        if case == "warm":
            continue
        per.setdefault(case, {}).setdefault(v, []).append(float(r["DEVICE KERNEL DURATION [ns]"]))
    variants = []
    for d in per.values():
        for v in d:
            if v not in variants:
                variants.append(v)
    print(
        f"{'case':20s}" + "".join(f"{v:>10s}" for v in variants) + "   (median of launches 2..N; min-max of read/write)"
    )
    for case, d in per.items():
        meds = {v: statistics.median(xs[1:]) for v, xs in d.items()}
        line = f"{case:20s}" + "".join(f"{meds[v]:10.0f}" for v in variants)
        for v in ("read", "write"):
            if v in d:
                line += f"  {v}[{min(d[v][1:]):.0f}-{max(d[v][1:]):.0f}]"
        print(line)


if __name__ == "__main__":
    main()
