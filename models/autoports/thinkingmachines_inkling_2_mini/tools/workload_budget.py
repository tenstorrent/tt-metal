# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Translate measured history costs to saturated SWE workloads on the first two smoke trajectories."""

import argparse
import json
from pathlib import Path

from .decode_report import parse

# The 4b7a2a12817 nonstreaming run included setup, tools and verification.
SERVED = dict(wall=1465.22, ttft=1.8611, user=77.23)


def workload(path):
    """Only use usage counters. Enforce the order and size of the calibration run."""
    rows = []
    with path.open() as f:
        for raw in f:
            u = json.loads(raw)["usage"]
            n, hits, out = u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"], u["completion_tokens"]
            if not (0 <= hits < n and out > 0):
                raise ValueError("Inconsistent usage")
            rows.append((n, hits, out))
    jobs = rows[:64], rows[64:]
    totals = tuple(map(sum, zip(*rows)))
    if totals != (6482810, 6312320, 58152) or len(rows) != 139:
        raise ValueError("Expected the measured two-task smoke run")
    for job, generated in zip(jobs, (37844, 20308), strict=True):
        if job[0][1] or sum(r[2] for r in job) != generated:
            raise ValueError("Unexpected trajectory order")
    return jobs


def launches(start, end):
    while start < end:
        remaining = end - start
        width = next(w for w in (2048, 1024, 512, 256, 128, 64, 32) if w - 32 < remaining)
        yield start, width
        start += min(remaining, width)


class Cost:
    def __init__(self, path):
        with path.open() as f:
            self.points = parse(f)
        chunks = {}
        with path.open() as f:
            for line in f:
                if line.startswith("prefix "):
                    _, start, end, seconds = line.split()
                    if int(end) <= 32768:
                        chunks[int(start), int(end)] = float(seconds)
        self.batches = sorted(b for b, n in self.points if n == 32768)
        # Estimate launch cost and a context-independent per-token term.
        # Fit the latter through the first 128- and 2048-token launches.
        self.slope = (chunks[0, 2048] - chunks[0, 128]) / 1920
        self.fixed = chunks[0, 128] - 128 * self.slope
        self.history = (chunks[30720, 32768] - chunks[0, 2048]) / (2048 * 30720)
        if min(self.fixed, self.slope, self.history) < 0:
            raise ValueError("Negative timing coefficient")

    def prompt(self, job):
        return sum(
            self.fixed + w * (self.slope + start * self.history) for n, hits, _ in job for start, w in launches(hits, n)
        )

    def step(self, batch, context):
        # Use the measured change in the attention component only. Expert
        # union sizes change with the sampled text, independently of context.
        mid, far = self.points[batch, 4096], self.points[batch, 32768]
        slope = (far["stages_ms"]["attention"] - mid["stages_ms"]["attention"]) / (32768 - 4096)
        if slope < 0:
            raise ValueError("Unexpected decrease in measured attention time")
        return (far["point"][0] + slope * (context - 32768)) / 1000

    def decode(self, job, batch):
        return sum((out - 1) * self.step(batch, n + (out - 2) / 2) for n, _, out in job)


def estimate(anchor, candidate, jobs):
    calls = sum(map(len, jobs))
    decode = (sum(r[2] for job in jobs for r in job) - calls) / SERVED["user"]
    prompt = calls * SERVED["ttft"]
    overhead = (SERVED["wall"] - prompt - decode) / len(jobs)
    prompt_scale = prompt / sum(anchor.prompt(job) for job in jobs)
    decode_scale = decode / sum(anchor.decode(job, 1) for job in jobs)
    for batch in candidate.batches:
        service = []
        for job in jobs:
            prefill = batch * candidate.prompt(job) * prompt_scale
            generation = candidate.decode(job, batch) * decode_scale
            service.append((prefill, generation, prefill + generation + overhead))
        # Independent replicas, synchronized prompt arrivals, no overlap
        # with tools. One task's deadline is never extended by batching.
        yield {
            "concurrency": batch,
            "prompt_s": [round(t[0], 2) for t in service],
            "decode_s": [round(t[1], 2) for t in service],
            "task_s": [round(t[2], 2) for t in service],
            "approx_100_h": round(sum(t[2] for t in service) * 50 / (3600 * batch), 2),
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("replies", type=Path)
    cli.add_argument("anchor", type=Path, help="6b2e9b058ab real-history log")
    cli.add_argument("candidate", type=Path)
    args = cli.parse_args()
    for point in estimate(Cost(args.anchor), Cost(args.candidate), workload(args.replies)):
        print(json.dumps(point))
