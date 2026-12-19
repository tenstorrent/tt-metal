# SPDX-License-Identifier: Apache-2.0
"""Check turnover of recurrent prompt snapshots across independent recorded SWE turn sequences."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from ..eval.common import dump
from ..tt.cache_size import BLOCK, feature_flags, service_pool
from .analyze import lines
from .check_long import difference, request
from .check_prefix import reset
from .check_server import server
from .sweep import flags, settings, step_counts
from .trajectory import load_turns, options, overlap


def plan(turns, users, context, generate):
    """Separate diagnostic copies using extra leading start IDs. Lane zero is the original log."""
    waves = []
    for i, turn in enumerate(turns):
        prompt = turn["prompt"]
        wave = []
        for lane in range(users):
            tokens = [prompt[0]] * lane + prompt
            output = generate - (i + lane) % users
            if len(tokens) + output > context or output < 1:
                raise ValueError("Check context and output sizes")
            expected = 0
            if i:
                previous = waves[-1][lane][0]
                expected = len(previous) // BLOCK * BLOCK
                if not expected or overlap(previous, tokens) < expected:
                    raise ValueError("Recorded turns lack a reusable complete prompt page")
            wave.append((tokens, output, expected))
        if len({tuple(tokens[:BLOCK]) for tokens, _, _ in wave}) != users:
            raise ValueError("Diagnostic copies share a first page")
        waves.append(wave)
    return waves


def verify(waves, warm, cold):
    restored = 0
    for t, wave in enumerate(waves):
        for i, (_, count, expected) in enumerate(wave):
            a, b = warm[t][i], cold[t][i]
            if a["cached"] != expected or b["cached"] != 0:
                raise AssertionError((t, i, "cached", a["cached"], b["cached"], "expected", expected, 0))
            if len(a["tokens"]) != count or difference(a, b):
                raise AssertionError((t, i, "cold mismatch", difference(a, b)))
            restored += expected
    return restored


def probe(base, waves, args, stats):
    warm, cold = [], []
    reset(base)
    with ThreadPoolExecutor(args.users) as pool:
        for t, wave in enumerate(waves):
            gate = Barrier(args.users, timeout=60)

            def send(lane):
                prompt, count, _ = wave[lane]
                gate.wait()
                time.sleep(((lane * 3 + t) % args.users) * args.stagger_ms / 1000)
                return request(base, prompt, count, args.timeout)

            warm.append(list(pool.map(send, range(args.users))))
            print("wave", t, "cached", [r["cached"] for r in warm[-1]], flush=True)
            dump(Path("warm.json"), warm)
    counts = step_counts(stats)
    peak = max((r.get("active", 0) for r in lines(stats)), default=0)
    for wave in waves:
        # First pages differ, so each sequential call in this wave starts cold.
        reset(base)
        cold.append([request(base, p, n, args.timeout) for p, n, _ in wave])
        dump(Path("cold.json"), cold)
    restored = verify(waves, warm, cold)
    total = step_counts(stats)
    print("warm", counts, "peak", peak, "total", total, flush=True)
    dump(Path("turns.json"), dict(warm=counts, peak=peak, total=total))
    if peak < min(5, args.users) or counts["saved_snapshots"] <= args.prefix_slots:
        raise AssertionError("Insufficient concurrent decode or no snapshot turnover")
    if any(r.get("packed_groups") or r.get("replayed_generated") for r in lines(stats)):
        raise AssertionError("Unexpected prompt packing or generated-token replay")
    if (
        not counts["resident_steps"]
        or total["host_steps"]
        or total["host_first_tokens"]
        or total["restored_prompt_tokens"] != restored
    ):
        raise AssertionError("Unexpected sampling fallback or prefix count")
    expected = sum(len(p) for wave in waves for p, _, _ in wave)
    if (
        counts["computed_prompt_tokens"] != expected - restored
        or total["computed_prompt_tokens"] != 2 * expected - restored
    ):
        raise AssertionError("Unexpected prefill recomputation")


def server_flags(args):
    return [*flags(args), "--dev-mode", "--prefix-slots", str(args.prefix_slots), *feature_flags(args)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p, users=8, context=131072)
    options(p)
    p.add_argument("--prefix-slots", type=int, default=32)
    p.add_argument("--prefix-consumed", action="store_true")
    p.add_argument("--prefix-inline", action="store_true")
    p.add_argument("--prefix-reserve", action="store_true")
    p.add_argument("--generate", type=int, default=24)
    p.add_argument("--stagger-ms", type=int, default=7)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(chunk=2048, turn_count=5, kv_tokens=524288)
    args = p.parse_args()
    if not args.load_log or not 2 <= args.users <= 16 or args.stagger_ms < 0 or args.prefix_slots < 1:
        p.error("Select --load-log, 2–16 users, nonnegative stagger and prefix snapshots")
    service_pool(args).check_prefix(args.prefix_slots, args.chunk)
    turns = load_turns(args.load_log, args.task_id, args.turn_count)
    waves = plan(turns, args.users, args.context, args.generate)
    if len(waves) * args.users <= args.prefix_slots:
        p.error("Choose enough turns to exceed the snapshot capacity")
    launch = server_flags(args)
    print("launch", launch, flush=True)
    print(
        "warm and cold prompt rows",
        sum(len(x) * 2 for x in waves),
        "expected warm reuse",
        sum(s for w in waves for _, _, s in w),
        flush=True,
    )
    if args.dry_run:
        return
    stats = Path("steps.jsonl")
    with server(launch, ready_timeout=args.ready_timeout, stats=stats) as base:
        probe(base, waves, args, stats)


if __name__ == "__main__":
    main()
