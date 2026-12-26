# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate GQA parallelism limits from the first d6654 Pro30 trace and HTTP usage."""

import argparse
import json
import struct
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np


def usage(path):
    with path.open() as records:
        for line in records:
            row = json.loads(line)
            if row["task"] == "probe":
                continue
            counts = row["usage"]
            yield row["timestamp"], row["elapsed"], counts["prompt_tokens"], counts["completion_tokens"]


def occupancy(snapshot, offset):
    out = snapshot / "swe30"
    queries = iter(sorted(usage(out / "replies.jsonl")))
    start, end = json.loads((out / "summary.json").read_text())["period_ns"]
    queue = next(queries, None)
    running = []
    hist = Counter()
    dropped = Counter()
    # d6654 event format. No request IDs were recorded on device.
    for t, _, tag, _, n, _ in struct.iter_unpack("<QIcBBB", (snapshot / "step_timing.bin").read_bytes()):
        if tag not in (b"D", b"H") or n not in (5, 6) or not start <= t < end:
            continue
        sec = offset + t * 1e-9
        while queue and queue[0] <= sec:
            running.append(queue)
            queue = next(queries, None)
        running = [item for item in running if item[0] + item[1] >= sec]
        if len(running) != n:
            dropped[n] += 1
            continue
        pages = [
            (prompt + int(output * (sec - begin) / elapsed)) // 128 + 1 for begin, elapsed, prompt, output in running
        ]
        hist[tuple(sorted(pages, reverse=True))] += 1
    return hist, dropped


@lru_cache(None)
def cost(pages, group):
    # Lane zero gets a contiguous set of stripes and the most pages.
    leaves = min(96, pages)
    span = 1
    while span * group < leaves:
        span *= 2
    return span * (pages // 96) + min(pages % 96, span)


def adaptive(pages):
    units = [1] * len(pages)
    free = 16 - len(pages)
    while free:
        eligible = [i for i, n in enumerate(units) if n <= free]
        if not eligible:
            break
        i = max(eligible, key=lambda i: pages[i] / units[i])
        free -= units[i]
        units[i] *= 2
    return [6 * u for u in units]


def estimate(hist, n):
    choices = [g for g in product((48, 24, 12, 6), repeat=n) if list(g) == sorted(g, reverse=True) and sum(g) == 96]
    data = [(p, count) for p, count in hist.items() if len(p) == n]
    total = sum(count for p, count in data)
    rows = np.array([p for p in hist.elements() if len(p) == n])
    print("Active", n, "matched", total)
    for q in (25, 50, 75):
        target = np.percentile(rows, q, axis=0)
        nearest = rows[np.argmin(((rows - target) ** 2).sum(1))]
        print("nearest", q, nearest.tolist())
    for bw in (350, 400, 512):
        stats = Counter()
        for pages, w in data:
            floor = sum(pages) * 65536 / (bw * 1000)

            def model(groups):
                return max(85 + 10.4 * max(cost(pi, g) for pi, g in zip(pages, groups)), 20 + floor)

            schedules = dict(
                padded=[6] * n, native=[12] * n, top24=[24] * (8 - n) + [12] * (2 * n - 8), adaptive=adaptive(pages)
            )
            stats["read"] += w * floor
            for name, groups in schedules.items():
                stats[name] += w * model(groups)
            stats["best"] += w * min(map(model, choices))
        print("GB/s", bw, "us", {k: round(v / total, 2) for k, v in stats.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument(
        "--offset", type=float, default=1798007372.9189377, help="d6654 host time.time minus perf_counter in seconds"
    )
    args = p.parse_args()
    windows, excluded = occupancy(args.snapshot, args.offset)
    print("Excluded", excluded)
    for nrows in (5, 6):
        estimate(windows, nrows)
