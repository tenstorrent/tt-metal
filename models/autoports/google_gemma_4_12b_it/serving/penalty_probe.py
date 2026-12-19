#!/usr/bin/env python3
"""Direct probe of repetition_penalty on a live server (served-check: a metric test that fails on one run needs a direct
probe showing the parameter works). The suite's natural_repetition request (temperature 0.1, max_tokens 1024) over many
seeds, without and with the penalty, scored with the suite's own repetition_stats; plus greedy (temperature 0) where
one draw is deterministic, so a changed reply is the penalty's effect alone.

Usage (suite venv, PYTHONPATH = the tt-inference-server clone):
  penalty_probe.py --url http://127.0.0.1:8011 --model google/gemma-4-12B-it [--seeds 16] [--penalty 1.5]
"""
import argparse
import json
import statistics
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from llm_module.test_vllm_chat_completions import PENALTY_PROMPTS, repetition_stats


def chat(url, model, payload):
    body = json.dumps({"model": model, **payload}).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--penalty", type=float, default=1.5)
    ap.add_argument("--suite-seeds", action="store_true", help="also the suite's own seeds (1234, 1, 2, 3, 4) first")
    a = ap.parse_args()
    msgs = PENALTY_PROMPTS["natural_repetition"]
    seeds = ([1234, 1, 2, 3, 4] if a.suite_seeds else []) + list(range(100, 100 + a.seeds))

    def run(seed):
        base = {"messages": msgs, "temperature": 0.1, "max_tokens": 1024, "seed": seed}
        return seed, chat(a.url, a.model, base), chat(a.url, a.model, {**base, "repetition_penalty": a.penalty})

    with ThreadPoolExecutor(8) as pool:
        runs = list(pool.map(run, seeds))
    b = [repetition_stats(x)["unique_ratio"] for _, x, _ in runs]
    t = [repetition_stats(y)["unique_ratio"] for _, _, y in runs]
    up = sum(tt > bb for bb, tt in zip(b, t))
    changed = sum(x != y for _, x, y in runs)
    print(
        f"temperature 0.1, {len(seeds)} seeds: mean unique-word ratio {statistics.mean(b):.4f} -> "
        f"{statistics.mean(t):.4f} (repetition_penalty={a.penalty}); raised on {up}/{len(seeds)} seeds; "
        f"reply changed on {changed}/{len(seeds)}"
    )
    for sd, bb, tt in zip(seeds, b, t):
        print(f"  seed {sd}: {bb:.4f} -> {tt:.4f}")
    # chance that the suite's rule (mean over 5 seeds must rise) fails for a random set of 5 seeds: all 5-subsets of
    # the measured seeds when few, else 20000 random 5-subsets
    import itertools
    import random

    pairs = list(zip(b, t))
    subsets = (
        list(itertools.combinations(range(len(pairs)), 5))
        if len(pairs) <= 22
        else [random.Random(k).sample(range(len(pairs)), 5) for k in range(20000)]
    )
    fails = sum(statistics.mean(pairs[i][1] for i in c) <= statistics.mean(pairs[i][0] for i in c) for c in subsets)
    print(f"5-seed groups where the mean does not rise: {fails}/{len(subsets)} = {fails / len(subsets):.3f}")
    for i in range(0, len(seeds), 5):
        group = list(zip(b, t))[i : i + 5]
        if len(group) == 5:
            print(
                f"  5-seed group {i // 5}: {statistics.mean(g[0] for g in group):.4f} -> "
                f"{statistics.mean(g[1] for g in group):.4f}"
            )
    g0 = chat(a.url, a.model, {"messages": msgs, "temperature": 0, "max_tokens": 1024})
    g1 = chat(a.url, a.model, {"messages": msgs, "temperature": 0, "max_tokens": 1024, "repetition_penalty": a.penalty})
    s0, s1 = repetition_stats(g0), repetition_stats(g1)
    print(f"greedy: unique-word ratio {s0['unique_ratio']:.4f} -> {s1['unique_ratio']:.4f}, reply changed {g0 != g1}")


if __name__ == "__main__":
    main()
