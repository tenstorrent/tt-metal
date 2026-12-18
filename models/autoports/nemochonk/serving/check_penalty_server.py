# SPDX-License-Identifier: Apache-2.0
"""Compare experimental device penalties to the same live server's vLLM sampler."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from ..eval.common import dump
from .api_diagnostics import send
from .check_server import server
from .launch import NAME
from .sweep import flags, settings, step_counts


def requests():
    prompts = [
        "List the letters of the alphabet, first forwards and then backwards. A B C",
        "Repeat this sequence eight times in a row. Red blue red blue red blue",
        "Count down from ninety-nine by three. 99, 96, 93,",
        "The digits in the expansion of pi start with 3.14159",
    ]
    penalties = [
        dict(presence_penalty=1.1),
        dict(frequency_penalty=0.9),
        dict(repetition_penalty=1.5),
        dict(presence_penalty=-0.7, frequency_penalty=0.25, repetition_penalty=0.8),
    ]
    return [
        dict(
            model=NAME,
            prompt=prompt,
            seed=2**61 + i,
            temperature=0.0,
            min_p=0.0,
            ignore_eos=True,
            return_token_ids=True,
            max_tokens=n,
            **extra,
        )
        for i, (prompt, n, extra) in enumerate(zip(prompts, (13, 34, 49, 67), penalties, strict=True))
    ]


def run(base, path, out):
    trials = {}

    def schedule(name, bodies):
        offset = path.stat().st_size
        barrier = Barrier(len(bodies))

        def call(body):
            barrier.wait(timeout=15)
            result = send(base, "completions", body)
            row = result["choices"][0]
            if len(row["token_ids"]) != body["max_tokens"]:
                raise ValueError(f"Short generation in {name}, id {result['id']}")
            return dict(body=body, id=result["id"], tokens=row["token_ids"])

        with ThreadPoolExecutor(len(bodies)) as pool:
            replies = list(pool.map(call, bodies))
        steps = step_counts(path, offset)
        trials[name] = dict(replies=replies, steps=steps)
        dump(out, trials)
        print(name, steps, flush=True)
        h = steps["host_steps"]
        n = steps["decode_steps"]
        any_host = any("logprobs" in b for b in bodies)
        all_host = all("logprobs" in b for b in bodies)
        if not n or (all_host and h != n) or (not any_host and h) or (any_host and not all_host and not 0 < h < n):
            raise ValueError(f"Expected host, resident and transition schedules, saw {steps} for {name}")
        if not all_host and not steps["resident_steps"]:
            raise ValueError(f"Missing resident sampler in {name}")
        return [r["tokens"] for r in replies]

    rows = requests()
    expected = [schedule(f"solo-host-{i}", [dict(row, logprobs=1)])[0] for i, row in enumerate(rows)]
    mixed = [dict(rows[0], logprobs=1), *rows[1:]]
    for label, bodies in (("device", rows), ("mixed", mixed)):
        got = schedule(label, bodies)
        for i, (a, b) in enumerate(zip(got, expected, strict=True)):
            if a != b:
                j = next(j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
                raise ValueError(f"{label} row {i} greedy mismatch at {j}: {a[j]} vs {b[j]}")
    seeded = dict(rows[1], temperature=1.0, min_p=0.005)
    first = schedule("seeded", [seeded])[0]
    if first != schedule("repeat", [seeded])[0]:
        raise ValueError("Repeated seeded request changed")
    other = schedule("other-seed", [dict(seeded, seed=seeded["seed"] + 1)])[0]
    if first == other:
        raise ValueError("Distinct seeds produced the same tokens")
    # This last comparison measures the effect of switching RNG implementations
    # midway. Uniform seeded replay across different sampler routes is not assumed.
    other = schedule("mixed-rng", [seeded, mixed[0]])[0]
    difference = next((i for i, (x, y) in enumerate(zip(first, other, strict=True)) if x != y), None)
    print("First changed seeded token under mixed host and device routing", difference, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p, users=4, context=4096)
    args = p.parse_args()
    if args.users < 4:
        p.error("Require at least four concurrent users")
    path = Path("steps.jsonl")
    with server([*flags(args), "--device-penalties"], ready_timeout=args.ready_timeout, stats=path) as base:
        run(base, path, Path("penalty-trials.json"))


if __name__ == "__main__":
    main()
