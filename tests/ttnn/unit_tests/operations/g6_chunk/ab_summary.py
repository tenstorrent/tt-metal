# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Summarize test_g6_chunk_ab_bench.py's profiler CSV: per case, median device kernel time per
call (sum over the call's ops) of stock ttnn.chunk and of g6_chunk.

    python tests/ttnn/unit_tests/operations/g6_chunk/ab_summary.py <ops_perf_results.csv>
"""

import csv
import statistics
import sys

N_CALLS = 11


def main(path):
    rows = list(csv.DictReader(open(path)))
    groups, current = {}, None
    for row in rows:
        if row.get("OP TYPE") == "signpost":
            current = row["OP CODE"]
            groups[current] = []
            continue
        if current is not None:
            groups[current].append(row)
    print(f"{'case':22s} {'stock ops/call':>14s} {'stock us':>10s} {'g6 us':>10s} {'speedup':>8s}")
    for key in groups:
        case, who = key.split("|")
        if who != "stock":
            continue
        n_calls = int(case.split("#")[1]) if "#" in case else N_CALLS
        out = {}
        for w in ("stock", "g6"):
            ops = groups.get(f"{case}|{w}", [])
            per = max(1, len(ops) // n_calls)
            durs = [float(r["DEVICE KERNEL DURATION [ns]"] or 0) for r in ops]
            calls = [sum(durs[i : i + per]) for i in range(0, per * n_calls, per)]
            out[w] = (per, statistics.median(calls) / 1000 if calls else float("nan"))
        s_per, s_us = out["stock"]
        _, g_us = out["g6"]
        print(f"{case.split('#')[0]:22s} {s_per:14d} {s_us:10.2f} {g_us:10.2f} {s_us / g_us:8.2f}x")


if __name__ == "__main__":
    main(sys.argv[1])
