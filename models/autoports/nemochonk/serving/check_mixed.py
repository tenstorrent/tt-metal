# SPDX-License-Identifier: Apache-2.0
"""Check seeded full-vocab IDs through mixed prefill, decode, logprobs and host-only companions."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from ..eval.common import dump
from .check_preemption import await_decode, request, send
from .check_prefix import reset
from .check_server import server
from .sweep import flags, make_prompt, settings, step_counts


def scores(reply):
    values = reply["logprobs"]
    for token, value, top in zip(reply["tokens"], values["token_logprobs"], values["top_logprobs"], strict=True):
        if not math.isfinite(value) or value > 0 or top.get(f"token_id:{token}") != value:
            raise AssertionError("Invalid logprob for sampled token")
    return values["token_logprobs"]


def check_coverage(label, case, enabled):
    steps = case["steps"]
    if bool(case["draws"]) != (enabled and label in ("scored", "joined", "staggered")):
        raise AssertionError((label, "Unexpected mixed sampler routing", case["draws"]))
    if label == "solo":
        if steps["device_first_tokens"] != 1 or steps["host_steps"]:
            raise AssertionError("Solo draw must use the device")
    elif label == "scored":
        if steps["device_first_tokens"] != int(enabled) or steps["host_steps"] != steps["decode_steps"]:
            raise AssertionError("Solo logprobs require a scored forward at each position")
        if enabled and case["draws"] != {"prefill": 1, "decode": steps["decode_steps"]}:
            raise AssertionError("Missing reported mixed token IDs")
    elif label in ("joined", "staggered"):
        count = steps["decode_buckets"].get(2, 0)
        if count < 2 or steps["host_steps"] < count:
            raise AssertionError("Missing simultaneous host and eligible rows")
        if enabled and case["draws"].get("decode", 0) < count:
            raise AssertionError("Missing device draws during concurrent decode")
        if label == "staggered" and not 0 < steps["host_steps"] < steps["decode_steps"]:
            raise AssertionError("Missing transition between host and device")


def run(base, source, stats, enabled):
    target = request(make_prompt(source, 127, 1, 0), "seeded", 0, 96)
    scored = dict(target, logprobs=3, return_tokens_as_token_ids=True)
    companion = dict(
        request(make_prompt(source, 173, 1, 1), "mixed", 1, 32),
        return_tokens_as_token_ids=True,
        seed=89,
        temperature=0.9,
        top_k=97,
        top_p=0.9,
    )
    evidence = {}
    for label, bodies in (
        ("solo", [target]),
        ("scored", [scored]),
        ("companion", [companion]),
        ("joined", [companion, scored]),
        ("staggered", [target, companion]),
    ):
        reset(base)
        offset = stats.stat().st_size
        if len(bodies) == 1:
            rows = [send(base, bodies[0])]
        else:
            with ThreadPoolExecutor(2) as pool:
                first = pool.submit(send, base, bodies[0])
                await_decode(stats, offset, first)
                second = pool.submit(send, base, bodies[1])
                rows = [first.result(), second.result()]
        with stats.open() as stream:
            stream.seek(offset)
            draws = {}
            for row in map(json.loads, stream):
                if row.get("mixed_rows"):
                    phase = row["step"]
                    draws[phase] = draws.get(phase, 0) + len(row["mixed_rows"])
        evidence[label] = case = dict(rows=rows, steps=step_counts(stats, offset), draws=draws)
        dump(Path("mixed.json"), evidence)
        print(label, case["steps"], "mixed device draws", draws, flush=True)
        check_coverage(label, case, enabled)

    def row(name, i=0):
        return evidence[name]["rows"][i]

    ref = row("solo")["tokens"]
    for name, i in (("scored", 0), ("joined", 1), ("staggered", 0)):
        val = row(name, i)["tokens"]
        differences = [j for j, (a, b) in enumerate(zip(ref, val, strict=True)) if a != b]
        print("Differences from solo", name, len(differences), differences[:8], flush=True)
        if enabled and differences:
            raise AssertionError((name, differences[:8]))
    if scores(row("scored")) != scores(row("joined", 1)):
        raise AssertionError("Raw target scores changed with a companion")
    for name, i in (("joined", 0), ("staggered", 1)):
        left, right = row("companion"), row(name, i)
        if left["tokens"] != right["tokens"] or scores(left) != scores(right):
            raise AssertionError((name, "Host companion IDs or scores changed"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goldens", type=Path)
    parser.add_argument("--control", action="store_true", help="Measure divergence without enabling the opt-in")
    settings(parser, users=2, context=1024)
    parser.set_defaults(chunk=512, kv_tokens=2048)
    args = parser.parse_args()
    if (
        args.users != 2
        or args.kv_tokens != 2048
        or args.context != 1024
        or args.chunk != 512
        or args.device_prefill is False
        or args.seeded_sampling_policy != "auto"
    ):
        parser.error("Use two lanes, 2048 pooled tokens, context 1024, chunk 512 and automatic seed policy")
    if args.control:
        if args.device_seeded_companions:
            parser.error("--control conflicts with --device-seeded-companions")
        args.device_seeded_companions = False
    source = torch.load(args.goldens / "tokens.pt", weights_only=True)["input_ids"].flatten().tolist()
    opts = [*flags(args), "--dev-mode", "--prefix-slots", "4"]
    stats = Path("steps.jsonl")
    with server(opts, ready_timeout=args.ready_timeout, stats=stats) as base:
        run(base, source, stats, args.device_seeded_companions is not False)


if __name__ == "__main__":
    main()
