# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Use two measured Pro traces and thirty verifier timings to compare concurrency choices."""

import argparse
import heapq
import json
import math
from collections import defaultdict
from pathlib import Path


def requests(short):
    summary = json.loads((short / "audited_score.json").read_text())
    if summary["suite"] != "swe2":
        raise ValueError("Expected the fixed Pro smoke pair")
    records = defaultdict(list)
    with (short / "replies.jsonl").open() as log:
        for line in log:
            q = json.loads(line)
            if q["task"] == "probe":
                continue
            usage = q["usage"]
            records[int(q["task"])].append(
                (
                    q["timestamp"],
                    q["elapsed"],
                    usage["prompt_tokens"] - usage["prompt_tokens_details"]["cached_tokens"],
                    usage["completion_tokens"],
                )
            )
    assert set(records) == {0, 1}
    return [records[0], records[1]], 1 / summary["user_decode_tps"]


def model(data, verifiers, users, batch_ms, cadence, swap):
    records, solo = data
    # Keep the verifier order independent of which short workload runs first.
    pending = [(0.0, i, 0, 0) for i in range(users)]
    tasks = len(verifiers)
    next_task = users
    heapq.heapify(pending)
    finish = now = 0.0
    active = {}
    histogram = defaultdict(int)
    budget = 0

    def release(i, turn):
        nonlocal next_task, finish
        trace = records[(i + swap) % 2]
        if turn + 1 < len(trace):
            arrival, duration, _, _ = trace[turn]
            gap = max(0.0, trace[turn + 1][0] - arrival - duration)
            heapq.heappush(pending, (now + gap, i, turn + 1, 0))
        else:
            done = now + verifiers[i]
            finish = max(finish, done)
            if next_task < tasks:
                heapq.heappush(pending, (done, next_task, 0, 0))
                next_task += 1

    while pending or active:
        if not active:
            now = max(now, pending[0][0])
            budget = 0
        if pending and pending[0][0] <= now and not budget:
            _, i, turn, block = heapq.heappop(pending)
            _, duration, fresh, output = records[(i + swap) % 2][turn]
            # The solo TTFT covers all fresh prompt chunks and local serving overhead.
            chunks = max(1, math.ceil(fresh / 1024))
            now += max(0.001, duration - (output - 1) * solo) / chunks
            if block + 1 < chunks:
                heapq.heappush(pending, (now, i, turn, block + 1))
            elif output > 1:
                active[i] = turn, output - 1
            else:
                release(i, turn)
            budget = cadence
        if active:
            group = len(active)
            histogram[group] += 1
            now += solo if group == 1 else batch_ms / 1000
            budget = max(0, budget - 1)
            for i, (turn, left) in list(active.items()):
                if left > 1:
                    active[i] = turn, left - 1
                    continue
                del active[i]
                release(i, turn)
    mean = sum(k * v for k, v in histogram.items()) / max(1, sum(histogram.values()))
    return finish, mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short", type=Path)
    parser.add_argument("verifiers", type=Path, help="results.jsonl from oracles.py swe30")
    parser.add_argument("--users", nargs="+", type=int, choices=range(1, 17), default=[1, 3, 4, 6, 8])
    parser.add_argument("--batch-ms", nargs="+", type=float, default=[39.334, 31.784])
    parser.add_argument("--cadence", type=int, default=4)
    args = parser.parse_args()
    data = requests(args.short)
    with args.verifiers.open(encoding="utf-8") as stream:
        verifiers = list(map(json.loads, stream))
    assert [r["index"] for r in verifiers] == list(range(30))
    assert all(r["passed"] for r in verifiers)
    durations = [r["elapsed"] for r in verifiers]
    for batch_ms in args.batch_ms:
        for users in args.users:
            runs = [model(data, durations, users, batch_ms, args.cadence, swap) for swap in (0, 1)]
            print(
                f"bucket {batch_ms} ms, {users} users, wall s {[round(p[0]) for p in runs]}, mean occupancy {[round(p[1],2) for p in runs]}"
            )


if __name__ == "__main__":
    main()
