# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Greedy and seeded comparisons against a running local Inkling endpoint."""

import argparse
import concurrent.futures
import json
import random
import secrets
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from ..serving.launch import NAME


@dataclass(frozen=True)
class Request:
    name: str
    prompt: list[int]
    count: int
    seed: int | None = None


def prompt(index, length):
    # Generate fixed, distinct ordinary token IDs, independent of chat rendering.
    rng = random.Random(27182 + index)
    return [rng.randrange(1000, 30000) for _ in range(length)]


def schedule(profile):
    full = profile == "full"
    lengths = [63, 127, 128, 129, 255, 257, 33, 57, 71, 30000 if full else 385]
    counts = [65, 79, 97, 117, 132, 149, 10047, 10241, 211, 97] if full else [19, 22, 25, 28, 31, 35, 39, 43, 47, 33]
    return [Request(f"stream-{i}", prompt(i, length), count) for i, (length, count) in enumerate(zip(lengths, counts))]


def controls(profile):
    n = 64 if profile == "full" else 16
    return [Request("greedy", prompt(10, 131), n), Request("seeded", prompt(11, 159), n, (1 << 48) + 113)]


def complete(url, request, salt, idle, deadline):
    payload = dict(
        model=NAME,
        prompt=request.prompt,
        max_tokens=request.count,
        temperature=float(request.seed is not None),
        top_k=0,
        top_p=1.0,
        seed=request.seed,
        ignore_eos=True,
        return_token_ids=True,
        add_special_tokens=False,
        cache_salt=salt,
        stream=True,
        stream_options={"include_usage": True},
    )
    ids = []
    returned_prompt = None
    start = time.monotonic()
    done = False
    usage = first = finish = None
    last = start
    with requests.Session() as session:
        session.trust_env = False
        with session.post(
            url + "/v1/completions", json=payload, stream=True, allow_redirects=False, timeout=(10, idle)
        ) as response:
            if response.status_code != 200:
                raise RuntimeError((request.name, response.status_code, response.text[:500]))
            for line in response.iter_lines(chunk_size=1):
                now = time.monotonic()
                if now - start > deadline or now - last > idle:
                    raise TimeoutError((request.name, len(ids), now - start, now - last))
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(event["error"])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    if choice["index"] != 0:
                        raise ValueError("Unexpected extra completion")
                    if choice.get("prompt_token_ids") is not None:
                        returned_prompt = choice["prompt_token_ids"]
                    emitted = choice.get("token_ids") or []
                    if emitted:
                        first = first or now
                        last = now
                        ids.extend(emitted)
                        if len(ids) % 512 == 0:
                            print(request.name, len(ids), "tokens", flush=True)
                    finish = choice.get("finish_reason") or finish
    if not done or first is None or finish != "length" or not usage or returned_prompt != request.prompt:
        raise ValueError((request.name, done, first, finish, usage, "echoed token count", len(returned_prompt or [])))
    if (
        usage["prompt_tokens"] != len(request.prompt)
        or usage["completion_tokens"] != request.count
        or len(ids) != request.count
    ):
        raise ValueError((request.name, usage, len(ids)))
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return dict(
        request=asdict(request), token_ids=ids, cached=cached, start=start, first=first, last=last, end=time.monotonic()
    )


def maximum_overlap(results):
    events = sorted((r[key], change) for r in results for key, change in (("first", 1), ("last", -1)))
    peak = live = 0
    for _, change in events:
        live += change
        peak = max(live, peak)
    return peak


def compare(a, b):
    if a["request"] != b["request"]:
        raise ValueError("Inconsistent comparison inputs")
    x, y = a["token_ids"], b["token_ids"]
    if len(x) != len(y):
        raise ValueError("Inconsistent token counts")
    return next((dict(index=i, expected=l, got=r) for i, (l, r) in enumerate(zip(x, y)) if l != r), None)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    url = f"http://127.0.0.1:{args.port}"
    salt = secrets.token_hex(12)
    failures = []
    records = {}

    def send(label, req, shared=None):
        result = complete(url, req, salt + "-" + (shared or label), args.idle, args.deadline)
        (args.output / (label + ".json")).write_text(json.dumps(result))
        print(label, len(result["token_ids"]), "tokens, cached", result["cached"], flush=True)
        return result

    def check(label, expected, actual):
        mismatch = compare(expected, actual)
        if mismatch:
            failures.append(dict(comparison=label, **mismatch))

    def saved(directory, label):
        return json.loads((directory / (label + ".json")).read_text())

    for req in controls(args.profile):
        result = records[req.name] = send(req.name, req)
        check(req.name + "-generator", saved(args.generator, req.name), result)
        check(req.name + "-repeat", result, send(req.name + "-repeat", req))
    batch = schedule(args.profile)
    barrier = threading.Barrier(len(batch))

    def stagger(i):
        barrier.wait(timeout=30)
        time.sleep(args.stagger * i)
        req = batch[i]
        return send(req.name, req, "session" if req == batch[-1] else None)

    with concurrent.futures.ThreadPoolExecutor(len(batch)) as pool:
        concurrent_results = list(pool.map(stagger, range(len(batch))))
    for req, result in zip(batch, concurrent_results):
        records[req.name] = result
    peak = maximum_overlap(concurrent_results)
    if peak <= 4:
        failures.append(dict(comparison="concurrent generation", peak=peak))

    # The salt verifies an independent cache miss with exactly the same input.
    parent = batch[-1]
    follow = Request("continued", parent.prompt + concurrent_results[-1]["token_ids"] + prompt(12, 17), parent.count)
    hit = records["continued"] = send("continued", follow, "session")
    cold = records["continued-cold"] = send("continued-cold", follow)
    # The final sampled ID need not have been consumed. Every preceding
    # reply token has a KV position, including pages crossing the boundary.
    required = (len(parent.prompt) + parent.count - 1) // 128 * 128
    if hit["cached"] < required:
        failures.append(dict(comparison="prefix reuse", cached=hit["cached"], minimum=required))
    check("continuation", cold, hit)
    for req in batch[:6]:
        solo = send("solo-" + req.name, req)
        if solo["cached"]:
            failures.append(dict(comparison="cold solo", name=req.name, cached=solo["cached"]))
        check(req.name + "-solo", solo, records[req.name])
    for name, result in records.items():
        if name != "continued" and result["cached"] != 0:
            failures.append(dict(comparison="cold prefix", name=name, cached=result["cached"]))
        if args.accepted:
            check(name + "-accepted", saved(args.accepted, name), result)
    summary = dict(
        profile=args.profile,
        model=NAME,
        peak_generating=peak,
        failures=failures,
        accepted=str(args.accepted) if args.accepted else None,
        generator=str(args.generator),
        passed=not failures,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    if failures:
        raise AssertionError(f"{len(failures)} served comparisons failed")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--generator", type=Path, required=True)
    p.add_argument("--profile", choices=("smoke", "full"), default="full")
    p.add_argument("--stagger", type=float, default=0.05)
    p.add_argument("--idle", type=float, default=900)
    p.add_argument("--deadline", type=float, default=5400)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--accepted", type=Path)
    options = p.parse_args()
    if options.accepted and not json.loads((options.accepted / "summary.json").read_text())["passed"]:
        p.error("Baseline contains failed checks")
    run(options)
