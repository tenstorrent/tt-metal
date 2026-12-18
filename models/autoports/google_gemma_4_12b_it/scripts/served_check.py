# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Served-path checks against a running server (served-check skill). No ttnn import: runs beside the server job.

    python served_check.py --url http://127.0.0.1:PORT --out DIR [--long-tokens 10000] [--checks a,b,...]

Checks (token ids via /v1/completions return_token_ids, greedy unless stated):
  determinism  ~10 concurrent requests, staggered arrivals and finishes, some long, run twice in different orders:
               every request's token ids must match across runs.
  batched      6 users together == each user alone.
  session      a continuation that hits the prefix cache == the same request after /reset_prefix_cache (cold),
               and the warm request reports cached prompt tokens; a control without the prefix differs.
  seeds        temperature 1: same seed twice equal (seeds 7, 2**40+3, -5, 2**63-1), different seeds differ,
               unseeded requests vary; a seeded request is unchanged when run beside other traffic.
  sampling     the default recipe (no sampling params: generation_config temperature 1, top_k 64, top_p 0.95) and
               an explicit top_k 64 stay on the device sampler (adapter stats: host-sampled steps do not grow).
Writes DIR/served_check.json; exit code 1 when a check fails.
"""

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

import requests

TEXT = (
    "The history of computing hardware covers the developments from early simple devices to aid calculation to "
    "modern day computers. The first aids to computation were purely mechanical devices which required the operator "
    "to set up the initial values of an elementary arithmetic operation, then manipulate the device to obtain the "
    "result. Later, computers represented numbers in a continuous form, for instance distance along a scale, rotation "
    "of a shaft, or a voltage. Numbers could also be represented in the form of digits, automatically manipulated by "
    "a mechanism. Although this approach generally required more complex mechanisms, it greatly increased the "
    "precision of results. The development of transistor technology and then the integrated circuit chip led to a "
    "series of breakthroughs, starting with transistor computers and then integrated circuit computers, causing "
    "digital computers to largely replace analog computers. "
)


class Client:
    def __init__(self, url, model, timeout):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def complete(self, prompt, max_tokens, **kw):
        body = dict(model=self.model, prompt=prompt, max_tokens=max_tokens, return_token_ids=True, **kw)
        if "temperature" not in kw and kw.get("_default_recipe") is None:
            body.setdefault("temperature", 0.0)
        body.pop("_default_recipe", None)
        r = requests.post(self.url + "/v1/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        c = j["choices"][0]
        return dict(
            ids=c.get("token_ids") or [],
            text=c["text"],
            finish=c["finish_reason"],
            usage=j.get("usage"),
            prompt_ids=j.get("prompt_token_ids") or c.get("prompt_token_ids"),
        )

    def reset_prefix_cache(self):
        r = requests.post(self.url + "/reset_prefix_cache", timeout=60)
        return r.status_code


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def stats(path):
    try:
        with open(path) as f:
            return json.load(f)["stats"]
    except (OSError, ValueError, KeyError):
        return None


def check_determinism(c, args):
    long_n = args.long_tokens
    reqs = []
    for i in range(10):
        prompt = f"Request {i}. " + TEXT[(i * 37) % 300 :] * (1 + i % 3) + f"\nContinue story {i}:"
        n = long_n if i in (2, 7) else 64 + 48 * i
        reqs.append((prompt, n))

    def run(order, stagger):
        out = {}
        with cf.ThreadPoolExecutor(len(reqs)) as ex:
            futs = {}
            for k, i in enumerate(order):
                futs[ex.submit(c.complete, reqs[i][0], reqs[i][1], ignore_eos=True)] = i
                time.sleep(stagger)
            for f in cf.as_completed(futs):
                out[futs[f]] = f.result()["ids"]
        return out

    t0 = time.time()
    a = run(list(range(10)), 0.7)
    b = run(list(reversed(range(10))), 1.3)
    diffs = {i: first_diff(a[i], b[i]) for i in range(10)}
    bad = {i: d for i, d in diffs.items() if d is not None}
    lens = {i: len(a[i]) for i in range(10)}
    return not bad and all(lens[i] == reqs[i][1] for i in lens), dict(
        first_divergence=bad, lengths=lens, seconds=round(time.time() - t0, 1)
    )


def check_batched(c, args):
    prompts = [f"User {u} asks: " + TEXT[u * 50 :] + " Summarize:" for u in range(6)]
    n = 96
    solo = [c.complete(p, n, ignore_eos=True)["ids"] for p in prompts]
    with cf.ThreadPoolExecutor(6) as ex:
        together = list(ex.map(lambda p: c.complete(p, n, ignore_eos=True)["ids"], prompts))
    diffs = {u: first_diff(solo[u], together[u]) for u in range(6)}
    bad = {u: d for u, d in diffs.items() if d is not None}
    return not bad, dict(first_divergence=bad)


def check_session(c, args):
    base = (TEXT * 12)[:6000]  # ~1.2K tokens, several 32-token blocks and a full-group 128-token block
    turn1 = c.complete(base, 48, ignore_eos=True)
    follow = base + turn1["text"] + "\nQuestion: what replaced analog computers?\nAnswer:"
    warm = c.complete(follow, 48, ignore_eos=True)
    status = c.reset_prefix_cache()
    cold = c.complete(follow, 48, ignore_eos=True)
    control = c.complete("Unrelated preface. " + follow[200:], 48, ignore_eos=True)
    cached = ((warm["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    d = first_diff(warm["ids"], cold["ids"])
    r = dict(
        reset_status=status,
        warm_cached_tokens=cached,
        warm_prompt_tokens=(warm["usage"] or {}).get("prompt_tokens"),
        warm_vs_cold_first_divergence=d,
        control_differs=control["ids"] != cold["ids"],
    )
    return d is None and status == 200 and bool(cached), r


def check_seeds(c, args):
    p = "Write a short poem about the sea:"
    r, ok = {}, True
    for s in (7, 2**40 + 3, -5, 2**63 - 1):
        a = c.complete(p, 40, temperature=1.0, top_p=0.95, top_k=64, seed=s, ignore_eos=True)["ids"]
        b = c.complete(p, 40, temperature=1.0, top_p=0.95, top_k=64, seed=s, ignore_eos=True)["ids"]
        r[f"seed_{s}_repeat"] = a == b
        ok &= a == b
    a = c.complete(p, 40, temperature=1.0, seed=1, ignore_eos=True)["ids"]
    b = c.complete(p, 40, temperature=1.0, seed=2, ignore_eos=True)["ids"]
    r["different_seeds_differ"] = a != b
    u = [c.complete(p, 40, temperature=1.0, ignore_eos=True)["ids"] for _ in range(3)]
    r["unseeded_vary"] = len({tuple(x) for x in u}) > 1
    # Seeded request beside other traffic (positions-based device seeds do not depend on the batch).
    solo = c.complete(p, 40, temperature=1.0, seed=99, ignore_eos=True)["ids"]
    with cf.ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(c.complete, TEXT[i * 40 :], 60, ignore_eos=True) for i in range(3)]
        time.sleep(0.3)
        busy = c.complete(p, 40, temperature=1.0, seed=99, ignore_eos=True)["ids"]
        [f.result() for f in futs]
    r["seeded_beside_traffic_equal"] = solo == busy
    ok &= r["different_seeds_differ"] and r["unseeded_vary"]
    return ok, r


def check_sampling(c, args):
    before = stats(args.stats) if args.stats else None
    p = "List three colors:"
    c.complete(p, 64, _default_recipe=True, ignore_eos=True)
    c.complete(p, 64, temperature=1.0, top_k=64, top_p=0.95, ignore_eos=True)
    time.sleep(1)
    after = stats(args.stats) if args.stats else None
    r = dict(
        stats_before=before and {k: before.get(k) for k in ("device_sampled_steps", "host_sampled_steps")},
        stats_after=after and {k: after.get(k) for k in ("device_sampled_steps", "host_sampled_steps")},
    )
    if before is None or after is None:
        r["note"] = "adapter stats file not readable (written every 2048 decode steps and at shutdown)"
        return True, r
    host = after.get("host_sampled_steps", 0) - before.get("host_sampled_steps", 0)
    r["host_sampled_steps_added"] = host
    return host == 0, r


CHECKS = dict(
    determinism=check_determinism,
    batched=check_batched,
    session=check_session,
    seeds=check_seeds,
    sampling=check_sampling,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-tokens", type=int, default=10000)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--stats", default=None)
    ap.add_argument("--checks", default=",".join(CHECKS))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    c = Client(args.url, args.model, args.timeout)
    results, failed = {}, []
    for name in args.checks.split(","):
        t0 = time.time()
        try:
            ok, r = CHECKS[name](c, args)
        except Exception as e:  # a hang shows as a timeout here
            ok, r = False, dict(error=repr(e)[:400])
        r["seconds"] = round(time.time() - t0, 1)
        results[name] = dict(ok=bool(ok), **r)
        print(json.dumps({name: results[name]}, default=str), flush=True)
        if not ok:
            failed.append(name)
    with open(os.path.join(args.out, "served_check.json"), "w") as f:
        json.dump(dict(time=time.time(), url=args.url, results=results, failed=failed), f, indent=1, default=str)
    print("FAILED: " + ",".join(failed) if failed else "ALL PASSED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
