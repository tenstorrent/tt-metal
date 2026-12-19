# SPDX-License-Identifier: Apache-2.0
"""Replay two recorded SWE traces over HTTP. This diagnostic only uses host sampling."""

import argparse
from pathlib import Path

from ..eval.common import TASKS, dump
from ..tt.cache_size import feature_flags, prefix_features, service_pool
from .check_long import request
from .check_server import server
from .sweep import flags, settings, step_counts
from .teacher import PLAN, VOCAB, filename
from .trajectory import digest, load_turns

LIMIT = 512
TURNS = 5


def records(root):
    for task in TASKS["swe"]["short"]:
        turns = load_turns(root, task["id"], TURNS)
        if len(turns) != TURNS:
            raise ValueError("Insufficient teacher turns")
        for index, turn in enumerate(turns):
            yield turn, dict(
                task=task["id"], turn=index, prompt_sha256=digest(turn["prompt"]), output=turn["output"][:LIMIT]
            )


def check_row(root, i, row, response):
    expected = row["output"]
    if response["tokens"] != expected or response["prompt_sha256"] != row["prompt_sha256"]:
        raise AssertionError(f"Teacher token IDs changed in request {i}")
    if filename(root, i).stat().st_size != len(expected) * VOCAB * 4:
        raise AssertionError(f"Incomplete or extra teacher rows in request {i}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    prefix_features(p, served=True)
    p.add_argument("--prefix-slots", type=int, required=True)
    p.add_argument("--load-log", type=Path, required=True)
    args = p.parse_args()
    service_pool(args).check_prefix(args.prefix_slots, args.chunk)
    counts, replies = capture_http(args, records(args.load_log))
    if not counts["restored_prompt_tokens"] or counts["restored_prompt_tokens"] != sum(r["cached"] for r in replies):
        raise AssertionError("Missing or inconsistent recurrent prefix reuse")


def capture_http(args, cases):
    launch = [*flags(args), *feature_flags(args)]
    if args.prefix_slots:
        launch += ["--prefix-slots", str(args.prefix_slots)]
    root, stats = Path.cwd(), Path("steps.jsonl")
    turns, plan = zip(*cases)
    dump(root / PLAN, plan)
    replies = []
    with server(launch, launcher="teacher_launch", ready_timeout=args.ready_timeout, stats=stats) as base:
        for i, (turn, row) in enumerate(zip(turns, plan, strict=True)):
            n = len(row["output"])
            result = request(base, turn["prompt"], n, 600)
            check_row(root, i, row, result)
            print("teacher", row["task"], row["turn"], "sampled", n, "cached", result["cached"], flush=True)
            replies.append(result)
            dump(root / "teacher_http.json", replies)
    counts = step_counts(stats)
    print("teacher counts", counts, flush=True)
    dump(root / "teacher_counts.json", counts)
    decode = sum(len(row["output"]) - 1 for row in plan)
    if (counts["host_steps"], counts["decode_steps"], counts["host_first_tokens"], counts["device_first_tokens"]) != (
        decode,
        decode,
        len(plan),
        0,
    ):
        raise AssertionError("Host sampler did not see exactly one distribution per recorded token")
    return counts, replies


if __name__ == "__main__":
    main()
