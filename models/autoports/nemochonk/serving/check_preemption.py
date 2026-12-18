# SPDX-License-Identifier: Apache-2.0
"""Force KV preemption in an APC session, or test explicit completion score IDs on a separate server."""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from ..eval.common import collect_metrics, counter_delta, dump
from ..tt.cache_size import BLOCK, CacheSize
from .check_prefix import reset
from .check_server import server
from .launch import NAME
from .sweep import flags, make_prompt, settings, step_counts

SIZES = (383, 399)
OUTPUT = 224
PREEMPTIONS = "vllm:num_preemptions_total"


def request(prompt, mode, i, count=OUTPUT):
    body = dict(
        model=NAME,
        prompt=prompt,
        temperature=0,
        top_p=1,
        min_p=0,
        max_tokens=count,
        ignore_eos=True,
        return_token_ids=True,
    )
    if mode == "seeded":
        body.update(seed=2**61 + 11 + i, temperature=1, min_p=0.005)
    if mode == "mixed" and i == 1:
        body.update(frequency_penalty=0.2, presence_penalty=0.25, repetition_penalty=1.05, logprobs=2)
    return body


def send(base, body):
    call = Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(call, timeout=240) as stream:
            result = json.load(stream)
    except HTTPError as exc:
        raise RuntimeError((exc.code, exc.read().decode(errors="replace"))) from exc
    choice = result["choices"][0]
    usage = result["usage"]
    count = body["max_tokens"]
    if (
        choice["prompt_token_ids"] != body["prompt"]
        or len(choice["token_ids"]) != count
        or usage["completion_tokens"] != count
        or choice["finish_reason"] != "length"
    ):
        raise AssertionError("Changed prompt, short output or incorrect finish reason")
    return dict(
        id=result["id"],
        tokens=choice["token_ids"],
        cached=usage["prompt_tokens_details"]["cached_tokens"],
        logprobs=choice.get("logprobs"),
    )


def selected_scores(control, result, ids):
    if control["tokens"] != result["tokens"]:
        raise AssertionError("Explicit score selection changed greedy tokens")
    for i, token in enumerate(control["tokens"]):
        key = f"token_id:{token}"
        scores = result["logprobs"]["top_logprobs"][i]
        expected = {key, *(f"token_id:{v}" for v in ids)}
        if set(scores) != expected or not all(math.isfinite(x) and x <= 0 for x in scores.values()):
            raise AssertionError((i, expected, scores))
        baseline = control["logprobs"]["top_logprobs"][i]
        if key not in baseline or scores[key] != result["logprobs"]["token_logprobs"][i]:
            raise AssertionError(("sampled score", i, key))
        for name in expected.intersection(baseline):
            if scores[name] != baseline[name]:
                raise AssertionError(("raw score", i, name))


def explicit(base, prompt):
    path = Path("selected-ids.json")
    body = dict(request(prompt, "greedy", 0, 4), logprobs=3, return_tokens_as_token_ids=True)
    reset(base)
    control = send(base, body)
    top = control["logprobs"]["top_logprobs"][0]
    second = next(int(k.removeprefix("token_id:")) for k in top if k != f"token_id:{control['tokens'][0]}")
    outside = next(i for i in range(37, 128) if f"token_id:{i}" not in top)
    ids = [second, outside]
    evidence = dict(control=control, selected_ids=ids)
    dump(path, evidence)
    reset(base)
    try:
        result = send(base, dict(body, logprobs=len(ids), logprob_token_ids=ids))
        evidence["selected"] = result
        selected_scores(control, result, ids)
    except Exception as exc:
        evidence["error"] = str(exc)
        raise
    finally:
        dump(path, evidence)
    print("Explicit score IDs matched", ids, flush=True)


def await_decode(stats, start, future, *, minimum=1):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if future.done():
            future.result()
            raise AssertionError("First request finished before staggered admission")
        with stats.open("rb") as stream:
            stream.seek(start)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                if json.loads(line)["step"] == "decode":
                    minimum -= 1
                    if minimum == 0:
                        return
                start += len(line)
        time.sleep(0.005)
    raise TimeoutError("No decode before second request")


def verify_pressure(case):
    steps = case["steps"]
    if case["preemptions"] is None or case["preemptions"] < 1:
        raise AssertionError("No measured preemption")
    if not steps["decode_buckets"].get(2, 0):
        raise AssertionError("Missing concurrent decode")
    if steps["restored_prompt_tokens"] < sum(n // BLOCK * BLOCK for n in SIZES):
        raise AssertionError("Initial prompts were not both restored")
    if case["final_spans"][:2] != [(n // BLOCK * BLOCK, n) for n in SIZES]:
        raise AssertionError("Missing prompt-specific cache hits")
    if not any(max(SIZES) < end < max(SIZES) + OUTPUT for _, end in case["final_spans"][2:]):
        raise AssertionError("No resumed prefill including generated history")
    if case["mode"] == "mixed":
        if not 0 < steps["host_steps"] < steps["decode_steps"]:
            raise AssertionError("Expected both host and device sampling")
        scores = case["rows"][1]["logprobs"]
        if not scores or len(scores["token_logprobs"]) != OUTPUT:
            raise AssertionError("Lost logprobs across resume")
    elif steps["host_steps"]:
        raise AssertionError("Unexpected host decode")


def run(base, prompts, modes, stats, *, replay=True):
    evidence = {}
    errors = []

    def record(name, row):
        evidence[name] = row
        dump(Path("pressure.json"), dict(cases=evidence, errors=errors))

    for mode in modes:
        bodies = [request(p, mode, i) for i, p in enumerate(prompts)]
        solo = []
        for body in bodies:
            reset(base)
            row = send(base, body)
            if row["cached"]:
                raise AssertionError("Cold request hit APC")
            solo.append(row)
        record(mode + "-cold", solo)
        for attempt in range(2):
            label = f"{mode}-{attempt}"
            reset(base)
            for i, prompt in enumerate(prompts):
                if send(base, request(prompt, "greedy", i, 1))["cached"]:
                    raise AssertionError("Unexpected cache hit on prime")
            offset = stats.stat().st_size
            before = collect_metrics(base, Path(label + ".before.txt"))
            with ThreadPoolExecutor(2) as pool:
                first = pool.submit(send, base, bodies[0])
                await_decode(stats, offset, first)
                second = pool.submit(send, base, bodies[1])
                rows = [first.result(), second.result()]
            after = collect_metrics(base, Path(label + ".after.txt"))
            with stats.open() as stream:
                stream.seek(offset)
                prefill = [row for row in map(json.loads, stream) if row["step"] == "prefill"]
                spans = [
                    (start, end)
                    for row in prefill
                    for start, end, done in zip(row["starts"], row["ends"], row["final"], strict=True)
                    if done
                ]
            case = dict(
                mode=mode,
                preemptions=counter_delta(before, after, PREEMPTIONS),
                steps=step_counts(stats, offset),
                final_spans=spans,
                replayed_generated=sum(row.get("replayed_generated", 0) for row in prefill),
            )
            print(label, case, flush=True)
            case["rows"] = rows
            record(label, case)
            verify_pressure(case)
            if bool(case["replayed_generated"]) != replay:
                raise AssertionError("Unexpected generated-token replay path")
            for i, row in enumerate(rows):
                controls = {"cold": solo[i]}
                if attempt:
                    controls["repeat"] = evidence[mode + "-0"]["rows"][i]
                for key, control in controls.items():
                    delta = next(
                        (j for j, (a, b) in enumerate(zip(row["tokens"], control["tokens"], strict=True)) if a != b),
                        None,
                    )
                    if delta is not None:
                        errors.append(dict(label=label, control=key, row=i, first_difference=delta))
            record(label, case)
    if errors:
        raise AssertionError(errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--mode", choices=("all", "greedy", "seeded", "mixed", "selected-ids"), default="all")
    p.add_argument(
        "--no-replay-generated", action="store_true", help="Run the prior pressure schedule as a negative control"
    )
    settings(p, users=2, context=1024)
    p.set_defaults(chunk=512, kv_tokens=1024)
    args = p.parse_args()
    if (
        (args.users, args.context, args.kv_tokens) != (2, 1024, 1024)
        or args.chunk not in (128, 512)
        or args.seeded_sampling_policy != "auto"
    ):
        p.error(
            "This pressure schedule uses two lanes, context and KV pool 1024, chunk 128 or 512 and automatic seed policy"
        )
    source = torch.load(args.goldens / "tokens.pt", weights_only=True)["input_ids"].flatten().tolist()
    prompts = [make_prompt(source, n, 0, i) for i, n in enumerate(SIZES)]
    if prompts[0][:BLOCK] == prompts[1][:BLOCK]:
        p.error("Use distinct prompt prefixes")
    stats = Path("steps.jsonl")
    opts = [*flags(args), "--dev-mode", "--prefix-slots", "4"]
    if args.no_replay_generated:
        opts.append("--no-replay-generated")
    print("Pressure pool slots", CacheSize(args.kv_tokens, args.users).slots, flush=True)
    with server(opts, ready_timeout=args.ready_timeout, stats=stats) as base:
        if args.mode == "selected-ids":
            explicit(base, prompts[0])
        else:
            run(
                base,
                prompts,
                ["greedy", "seeded", "mixed"] if args.mode == "all" else [args.mode],
                stats,
                replay=not args.no_replay_generated,
            )


if __name__ == "__main__":
    main()
