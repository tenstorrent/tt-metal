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


def predict(users, chunks, outputs, prefill, decode, solo, runtime):
    remaining = users * chunks
    active = []
    now = 0.0
    completions = []
    run = 0
    while remaining or active:
        if remaining and (not active or run < prefill):
            now += solo / chunks
            remaining -= 1
            run += 1
            if remaining % chunks == 0:
                active.append((now, outputs - 1))
            continue
        run = 0
        n = min(decode, min(count for _, count in active))
        now += n * runtime[1 << (len(active) - 1).bit_length()]
        completions.extend((start, now) for start, count in active if count == n)
        active = [(start, count - n) for start, count in active if count > n]
    return (
        fmean(start for start, end in completions),
        (outputs - 1) / fmean(end - start for start, end in completions),
        now,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--outputs", type=int, nargs="+", default=[128, 512, 2048])
    args = parser.parse_args()
    if min(args.outputs) < 2:
        parser.error("Need at least one token after prefill")
    solo, runtime = observe(args.job)
    print("seconds per decode by bucket", runtime)
    print("input output prefill:decode ttft_s user_tps elapsed_s")
    for length in (4096, 32768):
        for output in args.outputs:
            for p, d in [(2, 1), (1, 4), (1, 8), (1, 12), (1, 16), (1, 24), (1, 32)]:
                times = predict(16, length // 4096, output, p, d, solo[length], runtime)
                print(length, output, f"{p}:{d}", *(round(v, 2) for v in times))


if __name__ == "__main__":
    main()
