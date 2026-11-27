#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Concurrent shared-prefix load against a vLLM server, to check prefix-cache routing (TEN-74, TEN-129).

Sends groups of requests whose prompts share a token-level prefix (random token ids, so the shared part is exact),
at a fixed concurrency, through /v1/completions. Reads vLLM's prefix-cache counters from /metrics before and after,
and writes a JSON summary. Stdlib only.

Example (the defaults fit a 2048-token server):
    python load.py --url http://localhost:8000 --out run.json
"""

import argparse
import json
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

METRICS = {
    "hits": re.compile(r"^vllm:(?:gpu_)?prefix_cache_hits(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$"),
    "queries": re.compile(r"^vllm:(?:gpu_)?prefix_cache_queries(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$"),
}


def http(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def prefix_counters(base):
    """vLLM's prefix-cache counters (summed over label sets, e.g. one per engine); None where not exposed."""
    try:
        text = http(f"{base}/metrics", timeout=30)
    except Exception as err:  # noqa: BLE001
        print(f"warning: /metrics not readable: {err}", file=sys.stderr)
        return {k: None for k in METRICS}
    out = {k: None for k in METRICS}
    for line in text.splitlines():
        for k, rx in METRICS.items():
            m = rx.match(line.strip())
            if m:
                out[k] = (out[k] or 0.0) + float(m.group(1))
    return out


def model_name(base):
    return json.loads(http(f"{base}/v1/models", timeout=30))["data"][0]["id"]


def build_requests(args):
    """[(group, prompt token ids)]: every prompt of a group = the group's prefix + its own suffix."""
    rng = random.Random(args.seed)
    tok = lambda n: [rng.randrange(args.vocab_low, args.vocab_high) for _ in range(n)]  # noqa: E731
    prefixes = [tok(args.prefix) for _ in range(args.groups)]
    reqs = [(g, prefixes[g] + tok(args.suffix)) for g in range(args.groups) for _ in range(args.per_group)]
    if args.order == "shuffled":
        rng.shuffle(reqs)
    elif args.order == "warm":  # one request per group first (they run alone, so the next ones can hit)
        firsts = {}
        for i, (g, _) in enumerate(reqs):
            firsts.setdefault(g, i)
        head = [reqs[i] for i in sorted(firsts.values())]
        rest = [r for i, r in enumerate(reqs) if i not in set(firsts.values())]
        rng.shuffle(rest)
        reqs = head + rest
    return reqs


def send(base, model, max_tokens, item):
    i, (group, prompt) = item
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "ignore_eos": True}
    t0 = time.time()
    try:
        r = json.loads(http(f"{base}/v1/completions", body))
        usage = r.get("usage") or {}
        cached = ((usage.get("prompt_tokens_details") or {}) or {}).get("cached_tokens")
        return {
            "i": i,
            "group": group,
            "ok": True,
            "latency_s": time.time() - t0,
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": cached,
        }
    except Exception as err:  # noqa: BLE001
        return {"i": i, "group": group, "ok": False, "latency_s": time.time() - t0, "error": str(err)[:300]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default=None, help="default: the server's first model")
    p.add_argument("--groups", type=int, default=8, help="distinct shared prefixes")
    p.add_argument("--per-group", type=int, default=32, help="requests per prefix")
    p.add_argument("--prefix", type=int, default=1536, help="shared prefix tokens")
    p.add_argument("--suffix", type=int, default=256, help="new tokens per request")
    p.add_argument("--max-tokens", type=int, default=16, help="output tokens per request")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--order", choices=["shuffled", "grouped", "warm"], default="shuffled")
    p.add_argument("--vocab-low", type=int, default=1000)
    p.add_argument("--vocab-high", type=int, default=100000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="prefix_load.json")
    args = p.parse_args()

    base = args.url.rstrip("/")
    model = args.model or model_name(base)
    reqs = build_requests(args)
    total = args.prefix + args.suffix + args.max_tokens
    print(
        f"{len(reqs)} requests ({args.groups} prefixes x {args.per_group}), {args.prefix}+{args.suffix} prompt "
        f"tokens, {args.max_tokens} out ({total} per sequence), concurrency {args.concurrency}, order {args.order}"
    )
    before = prefix_counters(base)
    start = time.strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.time()
    done = []
    with ThreadPoolExecutor(args.concurrency) as pool:
        for r in pool.map(lambda it: send(base, model, args.max_tokens, it), enumerate(reqs)):
            done.append(r)
            if len(done) % 32 == 0 or len(done) == len(reqs):
                print(f"  {len(done)}/{len(reqs)} done, {sum(not x['ok'] for x in done)} failed")
    wall = time.time() - t0
    end = time.strftime("%Y-%m-%d %H:%M:%S")
    after = prefix_counters(base)

    delta = {k: (after[k] - before[k]) if None not in (after[k], before[k]) else None for k in METRICS}
    ok = [r for r in done if r["ok"]]
    lat = sorted(r["latency_s"] for r in ok)
    summary = {
        "config": vars(args) | {"model": model},
        "window": {"start": start, "end": end, "wall_s": round(wall, 1)},
        "requests": {"sent": len(done), "ok": len(ok), "failed": len(done) - len(ok)},
        "latency_s": {"p50": lat[len(lat) // 2] if lat else None, "max": lat[-1] if lat else None},
        "vllm_metrics_delta": delta,
        "vllm_hit_rate": (delta["hits"] / delta["queries"]) if delta["hits"] is not None and delta["queries"] else None,
        "ideal_hit_rate": (args.per_group - 1) * args.prefix / (args.per_group * (args.prefix + args.suffix)),
        "per_request": done,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_request"}, indent=1))
    print(f"\nNext: python parse_log.py <server log> --after '{start}' --before '{end}' --load {args.out}")


if __name__ == "__main__":
    main()
