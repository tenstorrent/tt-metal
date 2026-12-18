# SPDX-License-Identifier: Apache-2.0
"""Preempt one request after another user's longer prompt cached its exact generated IDs."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from ..eval.common import collect_metrics, counter_delta, dump
from .check_preemption import OUTPUT, PREEMPTIONS, await_decode, request, send
from .check_prefix import reset
from .check_server import server
from .sweep import flags, make_prompt, settings, step_counts

PROMPT = 383
SHARED = 448
ORIGINAL = 352


def verify(case, control):
    if not case["preemptions"] or not case["steps"]["decode_buckets"].get(2):
        raise AssertionError("No concurrent pressure at two users")
    spans = case["spans"]
    expected = SHARED if control else ORIGINAL
    if spans[:2] != [(ORIGINAL, PROMPT), (SHARED, SHARED + 1)]:
        raise AssertionError(("Expected both prompt hits", spans))
    if len(spans) != 3 or spans[2][0] != expected or not SHARED < spans[2][1] < PROMPT + OUTPUT:
        raise AssertionError(("Missing resumed hit crossing the prompt boundary", spans))
    if case["replay"] != spans[2][1] - max(PROMPT, expected):
        raise AssertionError("Wrong number of forced output IDs")


def run(base, source, stats, control):
    first = make_prompt(source, PROMPT, 0)
    reset(base)
    cold = send(base, request(first, "greedy", 0))
    if cold["cached"]:
        raise AssertionError("The cold baseline hit a cached prefix")
    second = first + cold["tokens"][: SHARED + 1 - PROMPT]
    reset(base)
    other = send(base, request(second, "greedy", 1))
    if other["cached"]:
        raise AssertionError("Second baseline hit a cached prefix")
    evidence = dict(control=control, original=cold, longer=other, trials=[])
    path = Path("resume-hit.json")
    dump(path, evidence)
    errors = []
    for trial in range(2):
        reset(base)
        send(base, request(first, "greedy", 0, 1))
        send(base, request(second, "greedy", 1, 1))
        offset = stats.stat().st_size
        before = collect_metrics(base, Path(f"clip-{trial}.before.txt"))
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(send, base, request(first, "greedy", 0))
            await_decode(stats, offset, a)
            b = pool.submit(send, base, request(second, "greedy", 1))
            rows = [a.result(), b.result()]
        after = collect_metrics(base, Path(f"clip-{trial}.after.txt"))
        with stats.open() as stream:
            stream.seek(offset)
            prefill = [item for item in map(json.loads, stream) if item["step"] == "prefill"]
        case = dict(
            preemptions=counter_delta(before, after, PREEMPTIONS),
            steps=step_counts(stats, offset),
            replay=sum(item.get("replayed_generated", 0) for item in prefill),
            spans=[(start, end) for item in prefill for start, end in zip(item["starts"], item["ends"], strict=True)],
        )
        print("Resume collision", trial, case, flush=True)
        case["rows"] = rows
        evidence["trials"].append(case)
        for i, (row, baseline) in enumerate(zip(rows, [cold, other], strict=True)):
            delta = next(
                (j for j, (a, b) in enumerate(zip(row["tokens"], baseline["tokens"], strict=True)) if a != b), None
            )
            if delta is not None:
                errors.append((trial, i, delta))
        evidence["differences"] = errors
        dump(path, evidence)
        verify(case, control)
    if errors:
        raise AssertionError(("Differences from cold", errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--no-resume-hit-cap", action="store_true", help="Development control, retain output assertions")
    settings(p, users=2, context=768)
    p.set_defaults(chunk=512, kv_tokens=768)
    args = p.parse_args()
    if (args.users, args.context, args.kv_tokens, args.chunk) != (2, 768, 768, 512):
        p.error("The collision probe uses two users, context and KV pool 768, chunk 512")
    source = torch.load(args.goldens / "tokens.pt", weights_only=True)["input_ids"].flatten().tolist()
    opts = [*flags(args), "--dev-mode", "--prefix-slots", "4"]
    if args.no_resume_hit_cap:
        opts.append("--no-resume-hit-cap")
    stats = Path("steps.jsonl")
    with server(opts, stats=stats, ready_timeout=args.ready_timeout) as base:
        run(base, source, stats, args.no_resume_hit_cap)


if __name__ == "__main__":
    main()
