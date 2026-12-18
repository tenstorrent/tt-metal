# SPDX-License-Identifier: Apache-2.0
"""Queued automatic-prefix-cache check for exact token identity and GDP restoration."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from ..eval.common import dump
from ..tt.cache_size import CacheSize, default_tokens, feature_flags, prefix_features
from .check_server import server
from .launch import NAME
from .sweep import flags, settings, step_counts


def request(base, prompt, count, seed=None):
    payload = dict(
        model=NAME,
        prompt=prompt,
        max_tokens=count,
        ignore_eos=True,
        return_token_ids=True,
        temperature=0,
        min_p=0,
        logprobs=3,
    )
    if seed is not None:
        payload.update(temperature=1, min_p=0.005, seed=seed, logprobs=None)
    req = Request(
        base + "/v1/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urlopen(req, timeout=360) as response:
            data = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors="replace")) from exc
    choice = data["choices"][0]
    assert len(choice["token_ids"]) == count and choice["prompt_token_ids"] == prompt
    return dict(
        cached=data["usage"]["prompt_tokens_details"]["cached_tokens"],
        id=data["id"],
        tokens=choice["token_ids"],
        logprobs=choice.get("logprobs"),
    )


def reset(base):
    with urlopen(Request(base + "/reset_prefix_cache", data=b""), timeout=30) as response:
        assert response.status == 200 and json.load(response)["success"]


def probe(base, args, notices):
    ids = torch.load(args.goldens / "tokens.pt", weights_only=True)["input_ids"].tolist()
    length = args.length
    assert length > 129 and args.context >= length + max(64, args.count)
    if not length % 32 and (not args.prefix_tail or length < 32768):
        raise ValueError("Aligned repeats require --prefix-tail and a length of at least 32768")
    expected = (length - 1) // 32 * 32
    prompt = (ids * (length // len(ids) + 1))[:length]
    first = length - 39
    control = list(prompt)
    control[0] = next(token for token in ids if token != prompt[0])
    assert control[0] != prompt[0]
    results = {}

    def run(name, tokens=prompt, seed=None):
        row = request(base, tokens, args.count, seed)
        print(name, len(tokens), "cached", row["cached"], row["tokens"][:8], flush=True)
        results[name] = row
        dump(Path("prefix-results.json"), results)
        return row

    prior = run("prime", prompt[:first])
    assert prior["cached"] == 0
    hit = run("extension")
    keep = (first - int(args.prefix_tail and first >= 32768)) // 32 * 32
    if args.prefix_generated:
        consumed = prompt[:first] + prior["tokens"][:-1]
        boundary = len(consumed) // 32 * 32
        if boundary > first and boundary < length and consumed[:boundary] == prompt[:boundary]:
            keep = boundary
    assert hit["cached"] == keep
    reset(base)
    full = run("cold")
    assert full["cached"] == 0 and full["tokens"] == hit["tokens"]
    if full["logprobs"] and hit["logprobs"]:
        left, right = (r["logprobs"]["token_logprobs"] for r in (full, hit))
        print("max logprob delta", max(abs(a - b) for a, b in zip(left, right)), flush=True)
    assert run("same")["cached"] == expected
    assert results["same"]["tokens"] == full["tokens"]
    assert run("change", control)["cached"] == 0
    reset(base)
    seed = 1931
    sampled = run("sampled", seed=seed)
    assert sampled["cached"] == 0
    with ThreadPoolExecutor(args.users) as pool:
        replies = list(pool.map(lambda i: request(base, prompt, args.count, seed), range(args.users)))
    results["concurrent"] = replies
    dump(Path("prefix-results.json"), results)
    assert all(r["cached"] == expected and r["tokens"] == sampled["tokens"] for r in replies)
    counts = step_counts(notices)
    actual = sum(r["cached"] for r in results.values() if isinstance(r, dict)) + sum(r["cached"] for r in replies)
    print("prefix checks", counts, "usage cached", actual, flush=True)
    assert counts["restored_prompt_tokens"] == actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    settings(parser, users=4, context=4096)
    parser.add_argument("goldens", type=Path)
    prefix_features(parser, served=True)
    parser.add_argument("--prefix-slots", type=int, default=2)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--length", type=int, default=399)
    args = parser.parse_args()
    if args.kv_tokens is None:
        args.kv_tokens = default_tokens(args.users, args.context)
    capacity = CacheSize(args.kv_tokens, args.users)
    if args.prefix_slots < 2:
        parser.error("This probe needs at least two snapshot slots")
    capacity.check_prefix(args.prefix_slots, args.chunk)
    print("Expected KV", "BFP8_B" if capacity.compact else "BF16", capacity.kv_bytes, "bytes per chip", flush=True)
    notices = Path("steps.jsonl")
    with server(
        [*flags(args), *feature_flags(args), "--dev-mode", "--prefix-slots", str(args.prefix_slots)],
        ready_timeout=args.ready_timeout,
        stats=notices,
    ) as base:
        probe(base, args, notices)


if __name__ == "__main__":
    main()
