# SPDX-License-Identifier: Apache-2.0
"""Force preemption after packed B8/B16 prefill and compare every ID with cold serial output."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import torch

from ..eval.common import collect_metrics, counter_delta, dump
from .check_model import complete
from .check_preemption import PREEMPTIONS
from .check_server import server
from .sweep import flags, make_prompt, settings, step_counts

LENGTHS = (97, 57, 64, 71, 89, 105, 119, 127, 49, 66, 93, 107, 75, 103, 123, 125)
GENERATE = 128


def coverage(path, offset):
    steps = step_counts(path, offset)
    with path.open() as f:
        f.seek(offset)
        rows = [r for r in map(json.loads, f) if r["step"] == "prefill"]
    return {
        **steps,
        "prefill": rows,
        "replay": sum(r.get("replayed_generated", 0) for r in rows),
        "groups": sum(r.get("packed_groups", 0) for r in rows),
    }


def verify(users, counters, preemptions):
    if not preemptions or not counters["replay"]:
        raise AssertionError("Missing preemption or generated-token replay")
    if not counters["groups"] or not counters["decode_buckets"].get(users):
        raise AssertionError("Missing packed prefill or full decode bucket")
    resumed = [r for r in counters["prefill"] if r.get("replayed_generated")]
    if not any(max(r["ends"]) > 128 for r in resumed):
        raise AssertionError("No resumed sequence crossed 128 tokens")
    if counters["host_steps"] or counters["host_first_tokens"]:
        raise AssertionError("Host sampling during a device-only probe")
    if counters["computed_prompt_tokens"] <= sum(LENGTHS[:users]) + counters["replay"]:
        raise AssertionError("No original prompt replay")


def exercise(base, users, source, stats, mode):
    prompts = [make_prompt(source, length, 1, i) for i, length in enumerate(LENGTHS[:users])]

    def ask(i):
        policy = dict(temperature=0, top_p=1, min_p=0)
        if mode == "seeded":
            policy.update(temperature=1, min_p=0.005, seed=2**61 + 11 + i)
        return complete(base, prompts[i], GENERATE, 300, **policy)

    cold = [ask(i) for i in range(users)]
    path = Path("wide-" + mode + ".json")
    data = dict(cold=cold, prompts=prompts, trials=[])
    dump(path, data)
    errors = []
    for attempt in range(2):
        barrier = Barrier(users, timeout=60)

        def simultaneous(i):
            barrier.wait()
            return ask(i)

        label = f"wide-{mode}-{attempt}"
        before = collect_metrics(base, Path(label + ".before.txt"))
        offset = stats.stat().st_size
        with ThreadPoolExecutor(users) as pool:
            concurrent = list(pool.map(simultaneous, range(users)))
        after = collect_metrics(base, Path(label + ".after.txt"))
        preemptions = counter_delta(before, after, PREEMPTIONS)
        counters = coverage(stats, offset)
        print(
            label,
            preemptions,
            "preemptions",
            counters["replay"],
            "replayed tokens",
            counters["groups"],
            "groups",
            counters["decode_buckets"],
            flush=True,
        )
        data["trials"].append(dict(concurrent=concurrent, preemptions=preemptions, **counters))
        dump(path, data)
        verify(users, counters, preemptions)
        for i, (actual, control) in enumerate(zip(concurrent, cold, strict=True)):
            delta = next((j for j, (a, b) in enumerate(zip(actual, control, strict=True)) if a != b), None)
            if delta is not None:
                errors.append((attempt, i, delta))
    if errors:
        raise AssertionError(("First differences against cold", errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goldens", type=Path)
    parser.add_argument("--mode", choices=("greedy", "seeded", "all"), default="greedy")
    settings(parser, users=16, context=1024)
    parser.set_defaults(chunk=2048, pack_prefill=4)
    args = parser.parse_args()
    if args.users not in (8, 16) or args.pack_prefill != 4 or args.context != 1024 or args.chunk != 2048:
        parser.error("Use 8 or 16 lanes, four-way packing, context 1024 and chunk 2048")
    if (
        args.kv_tokens not in (None, 128 * args.users)
        or args.device_prefill is False
        or args.seeded_sampling_policy != "auto"
    ):
        parser.error("Use the pressure pool and automatic device sampling")
    args.kv_tokens = 128 * args.users
    source = torch.load(args.goldens / "tokens.pt", weights_only=True)["input_ids"].flatten().tolist()
    stats = Path("steps.jsonl")
    with server(flags(args), ready_timeout=args.ready_timeout, stats=stats) as base:
        for mode in ["greedy", "seeded"] if args.mode == "all" else [args.mode]:
            exercise(base, args.users, source, stats, mode)


if __name__ == "__main__":
    main()
