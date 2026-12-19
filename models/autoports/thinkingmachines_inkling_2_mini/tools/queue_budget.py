# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Project elapsed time by replaying recorded SWE lengths and non-generation waits. No scoring."""

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from heapq import heappop, heappush
from math import ceil, isclose
from pathlib import Path
from statistics import median

from ..tt.wide.lengths import EXTRA_WIDTHS, select
from .workload_budget import SERVED, Cost, workload

BASE = (32, 64, 128, 256, 512, 1024, 2048)
DENSE = tuple(sorted((*BASE, 96, 192, 384)))
SLOTS = tuple(sorted((*BASE, *EXTRA_WIDTHS)))
SMALL = tuple(w for w in SLOTS if w != 224)


def load(folder):
    path = folder / "replies.jsonl"
    jobs = workload(path)
    with path.open() as f:
        elapsed = [json.loads(line)["elapsed_s"] for line in f]
    trajectories = sorted(folder.glob("harbor/*/*/agent/trajectory.json"))
    gaps = []
    for job, trajectory in zip(jobs, trajectories, strict=True):
        with trajectory.open() as f:
            times = [datetime.fromisoformat(s["timestamp"]) for s in json.load(f)["steps"] if "timestamp" in s]
        if len(times) != len(job):
            raise ValueError("Need one completion time per model call")
        pause = [0.0]
        for i, (t, u) in enumerate(zip(times, times[1:]), 1):
            pause.append((u - t).total_seconds() - elapsed[i])
        if min(pause) < 0:
            raise ValueError("Overlapping calls within an agent trajectory")
        gaps.append(pause)
        elapsed = elapsed[len(job) :]
    return jobs, gaps


def prompt(cost, widths, end, start):
    duration = 0.0
    while start < end:
        width, valid = select(end - start, widths)
        duration += cost.fixed + width * (cost.slope + start * cost.history)
        start += valid
    return duration


@dataclass
class Work:
    index: int
    started: float
    turn: int = 0
    position: int = 0
    remaining: int = 0


def project(anchor, candidate, jobs, gaps, concurrency, widths, count):
    # Anchor to measured per-request TTFT and ITL. Attribute remaining
    # time equally to setup and grading, outside the agent deadline.
    ttft = sum(map(len, jobs)) * SERVED["ttft"]
    generation = sum(out - 1 for job in jobs for _, _, out in job) / SERVED["user"]
    overhead = (SERVED["wall"] - ttft - generation - sum(map(sum, gaps))) / len(jobs)
    if overhead < 0 or count < concurrency or min(count, concurrency) < 1:
        raise ValueError("Inconsistent calibration or concurrency")
    prompt_scale = ttft / sum(anchor.prompt(job) for job in jobs)
    decode_scale = generation / sum(anchor.decode(job, 1) for job in jobs)
    service = [[prompt_scale * prompt(candidate, widths, n, hits) for n, hits, _ in j] for j in jobs]
    waiting = [(0.0, i) for i in range(concurrency)]
    tasks = [Work(i % len(jobs), 0.0) for i in range(count)]
    active = {}
    spans = []
    clock = 0.0
    occupied = 0.0
    submitted = concurrency

    def retire(slot):
        nonlocal submitted
        task = tasks[slot]
        task.turn += 1
        if task.turn < len(jobs[task.index]):
            heappush(waiting, (clock + gaps[task.index][task.turn], slot))
        else:
            spans.append(clock - task.started)
            if submitted < count:
                tasks[submitted].started = clock + overhead
                heappush(waiting, (tasks[submitted].started, submitted))
                submitted += 1

    while waiting or active:
        if waiting and not active:
            clock = max(clock, waiting[0][0])
        if waiting and waiting[0][0] <= clock:
            # Serialize uncached prefixes. Existing decoders wait while
            # a prompt is running. Its last logit yields the first token.
            _, slot = heappop(waiting)
            t = tasks[slot]
            n, _, out = jobs[t.index][t.turn]
            t.position, t.remaining = n, out - 1
            clock += service[t.index][t.turn]
            if t.remaining:
                active[slot] = t
            else:
                retire(slot)
            continue
        # Each decode step advances all concurrent users together.
        # Charge the cost of the longest context at the next bucket.
        # The measured model is affine in position so a run of steps
        # can be integrated exactly at the midpoint of the interval.
        bucket = next(b for b in candidate.batches if b >= len(active))
        length = max(t.position for t in active.values())
        steps = min(t.remaining for t in active.values())

        def duration(n):
            return n * decode_scale * candidate.step(bucket, length + (n - 1) / 2)

        if waiting and duration(steps) + clock > waiting[0][0]:
            lo, hi = 1, steps
            while lo < hi:
                mid = (lo + hi) // 2
                if duration(mid) + clock < waiting[0][0]:
                    lo = mid + 1
                else:
                    hi = mid
            steps = hi
        dt = duration(steps)
        clock += dt
        occupied += dt * len(active)
        for slot, task in list(active.items()):
            task.position += steps
            task.remaining -= steps
            if not task.remaining:
                del active[slot]
                retire(slot)
    assert len(spans) == count
    return {
        "concurrency": concurrency,
        "widths": len(widths),
        "tasks": count,
        "hours": (clock + overhead) / 3600,
        "users_mean": occupied / clock,
        "median_s": median(spans),
        "p90_s": sorted(spans)[ceil(0.9 * count) - 1],
        "over_3000s": sum(x > 3000 for x in spans),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="SWE short directory with completed trajectories")
    cli.add_argument("anchor", type=Path, help="6b2e9b058ab history timing")
    cli.add_argument("candidate", type=Path)
    args = cli.parse_args()
    smoke, waits = load(args.folder)
    base, trial = Cost(args.anchor), Cost(args.candidate)
    control = project(base, base, smoke, waits, 1, BASE, 2)
    assert isclose(control["hours"] * 3600, SERVED["wall"], abs_tol=1e-6)
    for b in trial.batches:
        for w in (BASE, DENSE, SMALL, SLOTS):
            result = project(base, trial, smoke, waits, b, w, 100)
            print(json.dumps({k: round(v, 3) for k, v in result.items()}))
