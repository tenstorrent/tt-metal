#!/usr/bin/env python3
"""served-check probes against a running vLLM server (greedy, token-id prompts, token ids compared exactly).

  determinism   ~10 concurrent greedy requests, staggered arrivals, mixed prompt lengths and output lengths (some long);
                run twice in the same server and compare, optionally against a saved reference (--save / --compare)
                from an accepted build. Mismatch = bug when the model's reductions are fixed-order.
  batched_solo  N (>4) requests: each alone, then all at once; token ids must match.
  session       prompt X -> reply; X+reply+tail as a follow-up, with prefix cache warm, then after /reset_prefix_cache
                (needs the server started with VLLM_SERVER_DEV_MODE=1) cold; ids must match.
  all           the three above.

Hang watchdog: every request has --timeout seconds; any hang or HTTP error is reported and exit status is 1.
Output: one JSON line per check plus PASS/FAIL. usage: served_probe.py --url http://127.0.0.1:8000 --model NAME all
"""
import argparse
import asyncio
import json
import random
import sys
import time

import aiohttp


def ids(rng, n, lo=2000, hi=60000):
    return [rng.randint(lo, hi) for _ in range(n)]


async def gen(session, url, model, prompt, max_tokens, timeout, extra=None):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
            "temperature": 0, "ignore_eos": True, "return_token_ids": True}
    body.update(extra or {})
    async with session.post(f"{url}/v1/completions", json=body, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {await r.text()}")
        d = await r.json()
    ch = d["choices"][0]
    return ch["token_ids"], d["usage"]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


async def staggered_run(session, a, specs):
    async def one(i, spec):
        await asyncio.sleep(spec["delay"])
        t0 = time.time()
        tok, usage = await gen(session, a.url, a.model, spec["prompt"], spec["out"], a.timeout)
        return i, tok, time.time() - t0

    res = await asyncio.gather(*[one(i, s) for i, s in enumerate(specs)], return_exceptions=True)
    return res


def make_specs(a):
    rng = random.Random(a.seed)
    specs = []
    for i in range(a.n):
        plen = rng.choice([32, 100, 700, 2000, 5000]) if i else a.long_prompt
        out = rng.choice([64, 200, 512, a.long_out]) if i % 3 == 0 else rng.choice([32, 128, 300])
        specs.append(dict(prompt=ids(rng, plen), out=out, delay=0.0 if i < 3 else rng.random() * a.stagger))
    return specs


async def determinism(session, a):
    specs = make_specs(a)
    runs = []
    for rep in range(2):
        res = await staggered_run(session, a, specs)
        bad = [r for r in res if isinstance(r, Exception)]
        if bad:
            print(json.dumps(dict(check="determinism", status="FAIL", error=str(bad[0]))))
            return False
        runs.append({i: tok for i, tok, _ in res})
    ok = True
    for i in runs[0]:
        d = first_diff(runs[0][i], runs[1][i])
        if d is not None:
            ok = False
            print(json.dumps(dict(check="determinism", request=i, first_diff_index=d, prompt_len=len(specs[i]["prompt"]))))
    if a.save:
        json.dump(dict(specs_seed=a.seed, n=a.n, tokens={str(i): t for i, t in runs[0].items()}), open(a.save, "w"))
    if a.compare:
        ref = json.load(open(a.compare))["tokens"]
        for i, t in runs[0].items():
            d = first_diff(t, ref[str(i)])
            if d is not None:
                ok = False
                print(json.dumps(dict(check="determinism_vs_reference", request=i, first_diff_index=d)))
    print(json.dumps(dict(check="determinism", status="PASS" if ok else "FAIL", requests=len(specs))))
    return ok


async def batched_solo(session, a):
    rng = random.Random(a.seed + 1)
    prompts = [ids(rng, rng.choice([64, 500, 1500, 3000])) for _ in range(a.n)]
    outs = [rng.choice([48, 96, 160]) for _ in range(a.n)]
    solo = []
    for p, o in zip(prompts, outs):
        solo.append((await gen(session, a.url, a.model, p, o, a.timeout))[0])
    res = await asyncio.gather(*[gen(session, a.url, a.model, p, o, a.timeout) for p, o in zip(prompts, outs)],
                               return_exceptions=True)
    ok = True
    for i, r in enumerate(res):
        if isinstance(r, Exception):
            ok = False
            print(json.dumps(dict(check="batched_solo", request=i, error=str(r))))
            continue
        d = first_diff(solo[i], r[0])
        if d is not None:
            ok = False
            print(json.dumps(dict(check="batched_solo", request=i, first_diff_index=d, prompt_len=len(prompts[i]))))
    print(json.dumps(dict(check="batched_solo", status="PASS" if ok else "FAIL", batch=a.n)))
    return ok


async def session(session_, a):
    rng = random.Random(a.seed + 2)
    x = ids(rng, a.session_prompt)
    reply, _ = await gen(session_, a.url, a.model, x, 64, a.timeout)
    follow = x + reply + ids(rng, 50)
    warm, usage = await gen(session_, a.url, a.model, follow, 64, a.timeout)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    async with session_.post(f"{a.url}/reset_prefix_cache") as r:
        reset_status = r.status
    cold, _ = await gen(session_, a.url, a.model, follow, 64, a.timeout)
    d = first_diff(warm, cold)
    ok = d is None and reset_status == 200
    print(json.dumps(dict(check="session", status="PASS" if ok else "FAIL", first_diff_index=d, cached_tokens_warm=cached,
                          reset_prefix_cache_http=reset_status, note="cached_tokens None/0 = prefix caching off (comparison is then trivially cold vs cold)")))
    return ok


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("check", choices=["determinism", "batched_solo", "session", "all"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--stagger", type=float, default=5.0)
    ap.add_argument("--long-prompt", type=int, default=30000, help="prompt length of request 0 (the ~30K session)")
    ap.add_argument("--long-out", type=int, default=2000, help="long generations (use 10000+ on the real model)")
    ap.add_argument("--session-prompt", type=int, default=3000)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--save")
    ap.add_argument("--compare")
    a = ap.parse_args()
    ok = True
    async with aiohttp.ClientSession() as s:
        if a.check in ("determinism", "all"):
            ok &= await determinism(s, a)
        if a.check in ("batched_solo", "all"):
            ok &= await batched_solo(s, a)
        if a.check in ("session", "all"):
            ok &= await session(s, a)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
