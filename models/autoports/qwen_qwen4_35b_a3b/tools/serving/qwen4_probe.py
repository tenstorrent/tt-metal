#!/usr/bin/env python3
"""Served-check probe (served-check skill) against a running server; greedy, ignore_eos, token ids compared.

  determinism: N concurrent requests with staggered arrivals and lengths (one long generation, one ~LONG-token
               prompt continued as a session), run twice; token ids of run 1 == run 2 per request.
  batched == solo: the same requests one at a time (decode bucket B=1) vs the concurrent run (bucket B=32).
  session reuse == cold: the long session's follow-up served with its prefix cached vs the same prompt with a new
               cache_salt (no vLLM prefix hit; the model's own snapshot store misses on the new K/V blocks).
Each line printed is one JSON record. Run inside the serving devjob (qwen4_serve.sh CHECKS / PROBE).
"""
import argparse
import concurrent.futures as cf
import glob
import json
import time

import requests


def out(d):
    print(json.dumps(d), flush=True)


def complete(url, model, prompt, n, delay=0.0, salt=None):
    time.sleep(delay)
    body = dict(model=model, prompt=prompt, max_tokens=n, temperature=0, ignore_eos=True, return_token_ids=True)
    if salt:
        body["cache_salt"] = salt
    t0 = time.time()
    r = requests.post(f"{url}/v1/completions", json=body, timeout=7200)
    j = r.json()
    if "choices" not in j:
        return dict(error=str(j)[:500], s=time.time() - t0)
    c = j["choices"][0]
    u = j.get("usage") or {}
    return dict(
        ids=c.get("token_ids"),
        text=c.get("text"),
        prompt_ids=c.get("prompt_token_ids"),
        s=round(time.time() - t0, 2),
        cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        prompt_tokens=u.get("prompt_tokens"),
    )


def first_diff(a, b):
    if a is None or b is None:
        return "missing"
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def long_text(n_chars):
    parts = []
    for f in sorted(glob.glob("/home/vkovacevic/bringup-qwen4-p300/tt-metal/docs/source/**/*.rst", recursive=True)):
        parts.append(open(f, errors="ignore").read())
        if sum(map(len, parts)) > n_chars:
            break
    return "".join(parts)[:n_chars]


TOPICS = [
    "the history of the Roman Republic",
    "how a compiler turns source code into machine code",
    "the water cycle and its effect on climate",
    "the design of a fast hash table",
    "the life of a star from nebula to remnant",
    "why the sky is blue and sunsets are red",
    "the economics of renewable energy",
    "how vaccines train the immune system",
    "the rules and strategy of chess openings",
]


def requests_set(a):
    reqs = []
    for i, t in enumerate(TOPICS[: a.n - 1]):
        n = a.long_gen if i == 0 else 200 + 150 * i
        reqs.append(dict(name=f"r{i}", prompt=f"Write a detailed essay about {t}.\n\n", n=n, delay=1.5 * i))
    reqs.append(
        dict(name="session", prompt=long_text(a.long_chars) + "\n\nSummarize the text above.\n", n=64, delay=0.5)
    )
    return reqs


def run_concurrent(a, reqs):
    with cf.ThreadPoolExecutor(len(reqs)) as ex:
        futs = {r["name"]: ex.submit(complete, a.url, a.model, r["prompt"], r["n"], r["delay"]) for r in reqs}
        return {k: f.result() for k, f in futs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--long-gen", type=int, default=3000)
    ap.add_argument("--long-chars", type=int, default=110000)
    ap.add_argument("--solo", type=int, default=5, help="requests re-run alone for batched == solo")
    a = ap.parse_args()
    reqs = requests_set(a)
    t0 = time.time()
    r1 = run_concurrent(a, reqs)
    out(
        {
            "check": "probe_run1",
            "s": round(time.time() - t0, 1),
            "reqs": {
                k: dict(
                    n=len(v.get("ids") or []),
                    s=v["s"],
                    err=v.get("error"),
                    prompt_tokens=v.get("prompt_tokens"),
                    cached=v.get("cached"),
                )
                for k, v in r1.items()
            },
        }
    )
    t0 = time.time()
    r2 = run_concurrent(a, reqs)
    out(
        {
            "check": "determinism",
            "s": round(time.time() - t0, 1),
            "first_diff": {k: first_diff(r1[k].get("ids"), r2[k].get("ids")) for k in r1},
            "cached_run2": {k: r2[k].get("cached") for k in r2},
        }
    )
    # batched == solo
    solo = {}
    for r in reqs[: a.solo]:
        solo[r["name"]] = complete(a.url, a.model, r["prompt"], r["n"], salt=f"solo-{r['name']}")
    out(
        {
            "check": "batched_eq_solo",
            "first_diff": {k: first_diff(r1[k].get("ids"), v.get("ids")) for k, v in solo.items()},
            "run2_vs_solo": {k: first_diff(r2[k].get("ids"), v.get("ids")) for k, v in solo.items()},
            "n": {k: len(v.get("ids") or []) for k, v in solo.items()},
            "solo_s": {k: v["s"] for k, v in solo.items()},
        }
    )
    # session reuse == cold
    s = reqs[-1]
    follow = s["prompt"] + r1["session"]["text"] + "\n\nNow list three questions a reader might ask.\n"
    warm = complete(a.url, a.model, follow, 128)
    cold = complete(a.url, a.model, follow, 128, salt="cold-session")
    out(
        {
            "check": "session_reuse_eq_cold",
            "first_diff": first_diff(warm.get("ids"), cold.get("ids")),
            "warm": dict(s=warm["s"], cached=warm.get("cached"), prompt_tokens=warm.get("prompt_tokens")),
            "cold": dict(s=cold["s"], cached=cold.get("cached")),
            "text_warm": (warm.get("text") or "")[:200],
            "text_cold": (cold.get("text") or "")[:200],
        }
    )
    out(
        {"check": "samples", "r0": (r1["r0"].get("text") or "")[:300], "r3": (r1.get("r3", {}).get("text") or "")[:300]}
    )


if __name__ == "__main__":
    main()
