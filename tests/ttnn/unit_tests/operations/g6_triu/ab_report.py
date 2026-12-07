# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reduce a test_g6_triu_stock_ab.py profiler CSV: median per-launch device kernel time, stock vs ours.

Usage: python ab_report.py <ops_perf_results*.csv> [reps=11]"""

import csv
import statistics
import sys
from collections import OrderedDict


def main(path, reps=11):
    groups = OrderedDict()
    cur = None
    with open(path) as f:
        for row in csv.DictReader(f):
            if row.get("OP TYPE") == "signpost":
                cur = row["OP CODE"]
                if cur == "end":
                    cur = None
                else:
                    groups[cur] = []
                continue
            if cur is None:
                continue
            dur = row.get("DEVICE KERNEL DURATION [ns]") or ""
            groups[cur].append((row["OP CODE"], float(dur) if dur.strip() else 0.0))
    res = {}
    for key, ops in groups.items():
        if not ops:
            res[key] = (0.0, 0, "-")
            continue
        k = max(1, len(ops) // reps)
        per = [sum(d for _, d in ops[i : i + k]) for i in range(0, k * reps, k)]
        res[key] = (statistics.median(per), k, "+".join(sorted({o for o, _ in ops[:k]})))
    forms = OrderedDict()
    for key in res:
        side, form = key.split(":", 1)
        forms.setdefault(form, {})[side] = res[key]
    print(f"{'form':24s} {'stock ns':>10s} {'ops':>4s} {'ours ns':>10s} {'ops':>4s} {'ours/stock':>10s}  stock ops")
    for form, sides in forms.items():
        s = sides.get("stock", (float("nan"), 0, ""))
        o = sides.get("ours", (float("nan"), 0, ""))
        ratio = o[0] / s[0] if s[0] else float("nan")
        print(f"{form:24s} {s[0]:10.0f} {s[1]:4d} {o[0]:10.0f} {o[1]:4d} {ratio:10.3f}  {s[2]}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 11)
