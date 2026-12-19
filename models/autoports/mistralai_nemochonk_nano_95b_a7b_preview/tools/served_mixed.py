"""Mixed-length served pass: staggered arrivals, prompt lengths 100-6000 tokens (log-uniform), some continuations of
an earlier conversation (its prompt + its generated tokens + a new suffix, so the prefix cache serves a start > 0).
OpenAI /v1/completions, token-id prompts, greedy, ignore_eos, streaming with return_token_ids.

  served_mixed.py --url URL --model NAME [--n 24 --continuations 6 --mean-gap 1.5 --seed 7] [--rows-out F.jsonl]

Per request: arrival, prompt length, cached tokens, TTFT, ms/token (per token, (last - first) / (n - 1)). Stamps are
perf_counter (the clock of tt/step_log.py), written to --rows-out with label "mixed".
"""
import argparse
import asyncio
import json
import math
import random
import statistics
import time

import aiohttp


def rand_ids(n, rng, lo=2000, hi=60000):
    return [rng.randrange(lo, hi) for _ in range(n)]


async def one(session, url, model, prompt, out_tokens):
    body = {"model": model, "prompt": prompt, "max_tokens": out_tokens, "temperature": 0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}
    t0 = time.perf_counter()
    stamps, ids, usage = [], [], None
    async with session.post(f"{url}/v1/completions", json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {await resp.text()}")
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch and (ch[0].get("text") or ch[0].get("token_ids")):
                stamps.append(time.perf_counter())
                ids += ch[0].get("token_ids") or []
    return t0, stamps, ids, usage


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--continuations", type=int, default=6)
    ap.add_argument("--mean-gap", type=float, default=1.5, help="mean seconds between arrivals (exponential)")
    ap.add_argument("--min-len", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rows-out")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cont_at = set(rng.sample(range(a.n // 3, a.n), min(a.continuations, a.n - a.n // 3)))
    done = {}  # index -> (prompt, output ids)
    finished = {}  # index -> asyncio.Event
    results = []
    t_start = time.perf_counter()

    async def request(i, delay, session):
        await asyncio.sleep(delay)
        kind = "new"
        if i in cont_at:
            cands = [j for j in done] or None
            if cands is None:  # nothing finished yet: wait for the first earlier request
                j = min(k for k in finished if k < i)
                await finished[j].wait()
                cands = [j]
            j = rng.choice(cands)
            prompt = done[j][0] + done[j][1] + rand_ids(rng.randrange(50, 500), rng)
            kind = f"cont_of_{j}"
        else:
            prompt = rand_ids(int(math.exp(rng.uniform(math.log(a.min_len), math.log(a.max_len)))), rng)
        out = rng.randrange(32, 129)
        t0, stamps, ids, usage = await one(session, a.url, a.model, prompt, out)
        done[i] = (prompt, ids)
        finished[i].set()
        n = (usage or {}).get("completion_tokens") or len(stamps)
        cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        r = dict(label="mixed", i=i, kind=kind, prompt=len(prompt), cached=cached, out=n, t_start=t_start, t0=t0,
                 stamps=stamps, usage=usage, ttft_ms=(stamps[0] - t0) * 1e3 if stamps else None,
                 ms_per_token=((stamps[-1] - stamps[0]) / (n - 1) * 1e3) if len(stamps) > 1 and n > 1 else None,
                 chunks=len(stamps))
        results.append(r)
        print(f"req {i:2d} {kind:>10} prompt {len(prompt):5d} cached {cached} out {n:3d} TTFT {r['ttft_ms']:8.0f} ms "
              f"ms/token {r['ms_per_token'] or 0:6.2f}", flush=True)

    arrivals, t = [], 0.0
    for i in range(a.n):
        arrivals.append(t)
        finished[i] = asyncio.Event()
        t += rng.expovariate(1.0 / a.mean_gap)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        await asyncio.gather(*[request(i, arrivals[i], s) for i in range(a.n)])
    if a.rows_out:
        with open(a.rows_out, "a") as f:
            for r in sorted(results, key=lambda r: r["i"]):
                f.write(json.dumps(dict(r, batch=0, prompt_len=r["prompt"])) + "\n")
    tt = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
    mt = [r["ms_per_token"] for r in results if r["ms_per_token"]]
    print(f"MIXED n {len(results)}: TTFT mean {statistics.mean(tt):.0f} ms max {max(tt):.0f} ms; ms/token mean "
          f"{statistics.mean(mt):.2f} max {max(mt):.2f}; continuations {sum(1 for r in results if r['kind'] != 'new')}, "
          f"cached tokens {sum(r['cached'] or 0 for r in results)}; wall {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    asyncio.run(main())
