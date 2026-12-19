# SPDX-License-Identifier: Apache-2.0
"""Estimate a decode share from the observed wall intervals in a standard HTTP sweep.

A first-order queue model for simultaneous equal-length prompts spanning whole
chunks. Excludes preemption, prefix hits, request skew and scheduler overhead.
Estimate decode from consecutive launches of the same width. Chunked prefill
can queue asynchronously until the last prompt chunk. Charge each complete
prompt the measured solo TTFT rather than using individual enqueue times.
"""

import argparse
import json
from pathlib import Path
from statistics import fmean, median


def observe(directory):
    points = list(map(json.loads, (directory / "sweep.jsonl").read_text().splitlines()))
    prompt = {p["length"]: p["mean_ttft_s"] for p in points if p["users"] == 1}
    steps = list(map(json.loads, (directory / "steps.jsonl").read_text().splitlines()))
    times = {}
    for left, right in zip(steps, steps[1:]):
        if left["step"] == right["step"] == "decode" and left["active"] == right["active"]:
            times.setdefault(left["bucket"], []).append((right["start_ns"] - left["start_ns"]) * 1e-9)
    return prompt, {k: median(v) for k, v in times.items()}


def simulate(requests, prefill, decode, runtime, *, finish_burst=False, cold_finish=False):
    """Model requests given as (arrival_s, chunks, cold_s, output_tokens) in arrival order."""
    if not requests or prefill < 1 or decode < 1:
        raise ValueError("Empty burst or invalid phase length")
    if any(a < 0 or c < 1 or t <= 0 or n < 2 for a, c, t, n in requests):
        raise ValueError("Invalid request")
    if any(a[0] > b[0] for a, b in zip(requests, requests[1:])):
        raise ValueError("Requests must be ordered by arrival")
    active = {}
    now = 0.0
    completions = {}
    index = completed = prompts = decodes = 0
    gap = 0.0
    while index < len(requests) or active:
        if not active:
            now = max(now, requests[index][0])
        pending = index < len(requests) and requests[index][0] <= now
        if pending and (not active or prompts < prefill):
            arrival, chunks, cost, outputs = requests[index]
            now += cost / chunks
            prompts += 1
            decodes = 0
            completed += 1
            if chunks == completed:
                active[index] = (now, now, outputs - 1)
                index += 1
                completed = 0
            continue
        allowance = decode
        if finish_burst and pending and (completed or cold_finish) and len(active) == 1:
            if prefill != 1:
                raise ValueError("A finish burst requires a single prefill per interval")
            budget = min(96 if completed else 128, (requests[index][1] - completed) * decode)
            left = next(iter(active.values()))[2]
            if left + decodes <= budget:
                allowance = max(decode, left + decodes)
        if not pending:
            prompts = decodes = 0
        elif decodes + 1 >= allowance:
            prompts = decodes = 0
        else:
            decodes += 1
        now += runtime[1 << (len(active) - 1).bit_length()]
        for i, (first, last, left) in list(active.items()):
            gap = max(gap, now - last)
            if left == 1:
                completions[i] = (first, now)
                del active[i]
            else:
                active[i] = (first, now, left - 1)
    return dict(
        ttft_s=fmean(first - requests[i][0] for i, (first, last) in completions.items()),
        user_tps=sum(r[3] - 1 for r in requests) / sum(last - first for first, last in completions.values()),
        elapsed_s=now - requests[0][0],
        worst_gap_s=gap,
        completion_s=fmean(last - requests[i][0] for i, (first, last) in completions.items()),
    )


def predict(users, chunks, outputs, prefill, decode, solo, runtime):
    metrics = simulate([(0, chunks, solo, outputs)] * users, prefill, decode, runtime)
    return metrics["ttft_s"], metrics["user_tps"], metrics["elapsed_s"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--outputs", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--spacing", type=float, default=0.0, help="Delay between arriving requests in seconds")
    parser.add_argument("--finish-burst", action="store_true", help="Model lone-response advancement at 1:16")
    args = parser.parse_args()
    if min(args.outputs) < 2:
        parser.error("Need at least one token after prefill")
    solo, runtime = observe(args.job)
    print("seconds per decode by bucket", runtime)
    print("input output prefill:decode ttft_s user_tps elapsed_s worst_gap_s completion_s")
    for length in (4096, 32768):
        for output in [*args.outputs, None]:
            requests = [
                (i * args.spacing, length // 4096, solo[length], output or args.outputs[i % len(args.outputs)])
                for i in range(16)
            ]
            if args.finish_burst:
                for finish in (False, True):
                    times = simulate(requests, 1, 16, runtime, finish_burst=finish).values()
                    print(length, output or "mixed", "finish" if finish else "base", *(round(v, 2) for v in times))
                times = simulate(requests, 1, 16, runtime, finish_burst=True, cold_finish=True).values()
                print(length, output or "mixed", "cold", *(round(v, 2) for v in times))
                continue
            for p, d in [(2, 1), (1, 4), (1, 8), (1, 12), (1, 16), (1, 24), (1, 32)]:
                times = simulate(requests, p, d, runtime).values()
                print(length, output or "mixed", f"{p}:{d}", *(round(v, 2) for v in times))


if __name__ == "__main__":
    main()
