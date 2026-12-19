# SPDX-License-Identifier: Apache-2.0
"""Exercise all usable extended-context KV pages with a ragged B16 HTTP wave."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import torch

from ..eval.common import collect_metrics, counter_delta, dump
from ..tt.cache_size import BLOCK
from .analyze import lines
from .check_long import difference, request
from .check_preemption import PREEMPTIONS
from .check_prefix import reset
from .check_server import server
from .launch import options
from .profiles import EXTENDED
from .sweep import step_counts

OUTPUT = 129


def prompts(source):
    """A near-limit first request, then equal shares of the remaining pages."""
    n = EXTENDED.users
    width, remainder = divmod(EXTENDED.kv - EXTENDED.context, n - 1)
    if remainder or width % BLOCK or len(source) < EXTENDED.context:
        raise ValueError("A complete context and equal whole-page lanes are required")
    result = []
    heads = set()
    for i, size in enumerate([EXTENDED.context] + [width] * (n - 1)):
        start = i * 31
        ids = source[start : start + size - OUTPUT]
        if len(ids) != size - OUTPUT or tuple(ids[:BLOCK]) in heads:
            raise ValueError("Insufficient distinct prompt prefixes")
        result.append(ids)
        heads.add(tuple(ids[:BLOCK]))
    assert sum(len(ids) + OUTPUT for ids in result) == EXTENDED.kv
    return result


def verify(cold, warm, stats, peak, preemptions):
    assert len(cold) == len(warm) == EXTENDED.users
    total = expected = 0
    for i, (a, b) in enumerate(zip(cold, warm, strict=True)):
        count = a["prompt_length"]
        total += count
        restored = (count - 1) // BLOCK * BLOCK
        expected += restored
        assert a["cached"] == 0 and b["cached"] == restored, (i, a["cached"], b["cached"], restored)
        assert len(a["tokens"]) == OUTPUT and count == b["prompt_length"]
        error = difference(b, a)
        if error:
            raise AssertionError((i, error))
    assert max(a["prompt_length"] for a in cold) + OUTPUT == EXTENDED.context
    assert total + len(cold) * OUTPUT == EXTENDED.kv
    assert peak == EXTENDED.users and stats["decode_buckets"][EXTENDED.users] > 0
    assert preemptions == 0 and stats["restored_prompt_tokens"] == expected
    assert stats["computed_prompt_tokens"] == 2 * total - expected
    assert stats["device_first_tokens"] == 2 * len(cold)
    assert stats["resident_steps"] and stats["host_steps"] == stats["host_first_tokens"] == 0


def run(base, stats, batch):
    reset(base)
    before = collect_metrics(base, Path("capacity.before.txt"))
    cold = []
    for i, ids in enumerate(batch):
        row = request(base, ids, OUTPUT, 600)
        cold.append(row)
        print("cold", i, len(ids), row["cached"], (row["end_ns"] - row["start_ns"]) / 1e9, flush=True)
        dump(Path("cold.json"), cold)
    gate = Barrier(len(batch), timeout=60)

    def send(ids):
        gate.wait()
        return request(base, ids, OUTPUT, 600)

    with ThreadPoolExecutor(len(batch)) as pool:
        warm = list(pool.map(send, batch))
    dump(Path("warm.json"), warm)
    after = collect_metrics(base, Path("capacity.after.txt"))
    preemptions = counter_delta(before, after, PREEMPTIONS)
    counts = step_counts(stats)
    peak = max(r["active"] for r in lines(stats) if r["step"] == "decode")
    summary = dict(peak=peak, stats=counts, preemptions=preemptions)
    print("capacity", summary, flush=True)
    dump(Path("capacity.json"), summary)
    verify(cold, warm, counts, peak, preemptions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goldens", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prefix-reserve", action="store_true")
    parser.add_argument("--prefix-inline", action="store_true")
    parser.add_argument("--extended-scan", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    batch = prompts(torch.load(args.goldens / "tokens.pt", weights_only=True, map_location="cpu")["input_ids"].tolist())
    flags = EXTENDED.server() + ["--dev-mode", "--cache", str(args.cache.resolve())]
    if args.prefix_reserve:
        flags.append("--prefix-reserve")
    if args.prefix_inline:
        flags.append("--prefix-inline")
    if args.extended_scan:
        flags.append("--extended-scan")
    options(flags)
    print(json.dumps(dict(flags=flags, lengths=list(map(len, batch)), output=OUTPUT)), flush=True)
    if not args.dry_run:
        stats = Path("steps.jsonl")
        with server(flags, ready_timeout=600, stats=stats) as base:
            run(base, stats, batch)


if __name__ == "__main__":
    main()
