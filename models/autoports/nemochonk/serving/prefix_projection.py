# SPDX-License-Identifier: Apache-2.0
"""Project prefix policies from one serial SWE run and measured extension latencies."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..tt.prefix.cache import PrefixCache
from .session import Tokens


def times(paths):
    table = {}
    for name in paths:
        r = json.loads(name.read_text())
        table.setdefault(r["prefix"], {})[r["rows"]] = r["seconds"]
    return table


def estimate(segments, sizes, costs, tiny):
    """Apply the model's physical bucket rounding to each independent launch."""
    elapsed = 0.0
    buckets = Counter()
    for start, end in segments:
        if end - start <= 4 and (tiny or not start):
            elapsed += (end - start) * (tiny or 0.00925)
            buckets[1] += end - start
            continue
        for pos in range(start, end, sizes[-1]):
            count = min(end - pos, sizes[-1])
            size = next(x for x in sizes if x >= count)
            buckets[size] += 1
            # Interpolate across measured sizes, then across prefix lengths.
            # No extrapolation beyond the shortest and longest prefixes.
            prefixes = sorted(costs)
            y = []
            for prefix in prefixes:
                measured = sorted(costs[prefix])
                if not measured[0] <= size <= measured[-1]:
                    raise ValueError(f"Missing latency coverage for {size} rows")
                y.append(np.interp(size, measured, [costs[prefix][x] for x in measured]))
            elapsed += float(np.interp(pos, prefixes, y))
    return elapsed, buckets


def segments(cache, prompt, start, chunk):
    result = []
    while start < len(prompt):
        end = min(start + chunk, len(prompt))
        if cache:
            boundary = cache.boundary(end, end == len(prompt))
            if start < boundary <= end:
                cache.save(0, prompt[:boundary])
                result.append((start, boundary))
                start = boundary
        if start < end:
            result.append((start, end))
        start = end
    return result


def replay(turns, sizes, costs, *, mode, chunk, slots, tiny):
    """Replay real scheduler/slot logic without simulating eviction of physical KV."""
    store = SimpleNamespace(capacity=slots, copy=lambda *args, **kwargs: None)
    cache = None
    if mode != "cold":
        cache = PrefixCache(store, tail="tail" in mode, generated="generated" in mode)
    turn_rows = []
    buckets = Counter()
    for row in turns:
        prompt = torch.tensor(row["prompt"], dtype=torch.int32)
        ids = Tokens(prompt)
        start = cache.clip(ids, len(ids)) if cache else 0
        if start:
            cache.restore(0, prompt[:start])
        ops = segments(cache, prompt, start, chunk)
        estimate_s, sizes_used = estimate(ops, sizes, costs, tiny)
        buckets.update(sizes_used)
        turn_rows.append(dict(prompt=len(prompt), restored=start, physical=dict(sizes_used), prefill_s=estimate_s))
        if cache:
            if cache.generated:
                cache.begin(0, prompt)
                for pos, token in enumerate(row["outputs"][0][:-1], start=len(prompt)):
                    cache.consume(0, pos, token, sampled=False)
            cache.release(0)
        del ids
    return dict(
        restored=sum(t["restored"] for t in turn_rows),
        processed=sum(t["prompt"] - t["restored"] for t in turn_rows),
        saves=cache.saved if cache else 0,
        generated=cache.generated_saved if cache else 0,
        physical=dict(buckets),
        prefill_s=sum(t["prefill_s"] for t in turn_rows),
        turns=turn_rows,
    )


def project(job, options):
    turns = [json.loads(line) for line in (job / "token-ids.jsonl").read_text().splitlines()]
    stats = json.loads((job / "accounting.json").read_text())
    seconds = (stats["end_ns"] - stats["start_ns"]) / 1e9
    result = {m: replay(turns, mode=m, **options) for m in ("cold", "prompt", "generated", "generated-tail")}
    if (
        result["prompt"]["restored"] != stats["restored_prompt_tokens"]
        or result["prompt"]["processed"] != stats["computed_prompt_tokens"]
    ):
        raise ValueError("This is not a serial prompt-only job with the replayed KV and slot availability")
    for name, row in result.items():
        baseline = result["prompt"]
        saved = baseline["prefill_s"] - row["prefill_s"]
        row.update(
            saved_s=saved,
            share_of_wall=saved / seconds,
            improved_turns=sum(
                b["restored"] < a["restored"] for a, b in zip(row["turns"], baseline["turns"], strict=True)
            ),
        )
        print(job.name, name, {k: v for k, v in row.items() if k != "turns"}, flush=True)
    return dict(job=job.name, observed_wall_s=seconds, policies=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", type=Path)
    parser.add_argument("--suffix", nargs="+", type=Path, required=True, help="tt.suffix JSON files")
    parser.add_argument("--sizes", nargs="+", type=int, default=[128, 256, 512])
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--slots", type=int, default=16)
    parser.add_argument("--tiny-ms", type=float, default=0, help="legacy B1 split tails only, ms per token")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.chunk <= 0 or args.chunk % 32 or args.slots < 1 or min(args.sizes) < 1:
        parser.error("Require a positive whole-page chunk, slot count and sizes")
    options = dict(
        sizes=sorted(set(args.sizes)),
        costs=times(args.suffix),
        chunk=args.chunk,
        slots=args.slots,
        tiny=args.tiny_ms / 1000,
    )
    result = dict(options=options, runs=[project(job, options) for job in args.jobs])
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
