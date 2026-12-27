# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Served speed: time to first token and tokens/s per user, measured at the client's end of the stream.

  python serve/bench.py [--port N] [--only point,text,cold,sweep,mixed] [--users 1,16] [--out FILE.json]

point  128 in / 128 out, 1 user, after a warm-up request: mean of --points requests. With speculation the rate depends on how
       predictable a reply is, so it varies from request to request: read tokens_s_each and the standard error.
text   the same with 128-token pieces of tt-metal's documentation as prompts, instead of random tokens.
cold   time to first token at 2048, 8192, 32768 (and --long lengths) tokens in, 1 user, nothing cached.
sweep  --users concurrent requests of each --context tokens of documentation in, 128 out: decode rate while all of them decode;
       repeated until --sweep-requests are measured (at most 4 above 32768 tokens).
mixed  16 users: 16 - A decode without a pause while the other A places take one new cold 32768-token prompt after the
       other. Per decoding user: tokens/s over the whole time and in the worst 5 s; for the arrivals: first token.
Prompts are random token ids unless noted, sampling is the server's default recipe, eos is ignored. The JSON also holds the share
of decode steps sampled on the host in each part (from the server's stats file, if --stats points at it).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics as st
import time
from pathlib import Path

from client import MODEL, RECIPE, Reply, complete, metrics, prompt, session


def ms(x):
    return round(1e3 * x, 1)


def spread(xs):
    xs = sorted(xs)
    return dict(mean=round(st.mean(xs), 2), min=round(xs[0], 2), median=round(st.median(xs), 2), max=round(xs[-1], 2))


async def point(http, a, rng, new=prompt):
    await complete(http, a.base, new(128, rng), 16, **RECIPE)
    rs = [await complete(http, a.base, new(128, rng), 128, **RECIPE) for _ in range(a.points)]
    assert all(len(r.at) == 128 and not r.cached for r in rs)
    step = st.mean((r.at[-1] - r.at[0]) / 127 for r in rs)
    each = [(r.at[-1] - r.at[0]) / 127 for r in rs]
    err = st.stdev(each) / len(each) ** 0.5 / step if len(each) > 1 else float("nan")
    return dict(ttft_ms=spread([ms(r.ttft) for r in rs]), tokens_s_user=round(1 / step, 2), ms_per_token=round(1e3 * step, 2),
                standard_error_tokens_s=round(err / step, 2), tokens_s_each=spread([1 / x for x in each]), requests=len(rs))  # fmt: skip


async def pieces(http, a, rng):
    """A maker of prompts like client.prompt, from the documentation's text: a different piece every time."""
    ids = []
    for d in sorted((Path(__file__).resolve().parents[4] / "tech_reports").rglob("*.md")):
        async with http.post(f"{a.base}/tokenize", json=dict(model=MODEL, prompt=d.read_text(), add_special_tokens=False)) as r:
            ids += (await r.json())["tokens"]

    def piece(n, rng):
        k = rng.randrange(len(ids))
        return (ids[k:] + ids * (n // len(ids) + 1))[:n]

    return piece


async def text(http, a, rng):
    return await point(http, a, rng, await pieces(http, a, rng))


async def cold(http, a, rng):
    out = {}
    for n in [2048, 8192, 32768, *a.long]:
        rs = [await complete(http, a.base, prompt(n, rng), 2, **RECIPE) for _ in range(a.repeat if n <= 32768 else 1)]
        assert not any(r.cached for r in rs), "the prompt was cached"
        out[n] = dict(ttft_ms=spread([ms(r.ttft) for r in rs]), tokens_s=round(n / st.mean(r.ttft for r in rs)))
        print("  cold", n, out[n], flush=True)
    return out


async def sweep(http, a, rng):
    out, new = [], await pieces(http, a, rng)
    for n in a.context:
        for users in a.users:
            each, total, ttft, t0 = [], [], [], time.perf_counter()
            for _ in range(max(1, (a.sweep_requests if n <= 32768 else min(a.sweep_requests, 4)) // users)):
                # Everyone keeps decoding until the last one has its 128 tokens, so the window has all users in it.
                rs = [Reply(0.0) for _ in range(users)]
                tasks = [asyncio.create_task(complete(http, a.base, new(n, rng), a.sweep_max, r, **RECIPE)) for r in rs]
                while not all(len(r.at) >= 128 for r in rs):
                    for t in tasks:
                        if t.done():
                            t.result()
                            raise RuntimeError("a user finished before the last one had 128 tokens: raise --sweep-max")
                    await asyncio.sleep(0.005)
                lo, hi = max(r.at[0] for r in rs), time.perf_counter()
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                rates = [sum(lo < x <= hi for x in r.at) / (hi - lo) for r in rs]
                each += rates
                total.append(sum(rates))
                ttft += [r.ttft for r in rs]
                await asyncio.sleep(0.5)
            # the mean over requests is that of the time per token (a few very predictable replies would dominate the mean rate)
            out.append(dict(context=n, users=users, requests=len(each), tokens_s_user=round(st.harmonic_mean(each), 1), tokens_s_each=spread(each),
                            tokens_s_total=round(st.harmonic_mean(total), 1), ttft_s=spread(ttft)))  # fmt: skip
            print("  sweep", out[-1], f"{time.perf_counter() - t0:.1f} s", flush=True)
    return out


def worst_window(at, lo, hi, width=5.0):
    """Fewest tokens per second in any `width` seconds inside [lo, hi]."""
    if hi - lo <= width:
        return sum(lo < x <= hi for x in at) / (hi - lo)
    starts = [lo, hi - width, *(x for x in at if lo <= x <= hi - width)]
    return min(sum(s < x <= s + width for x in at) for s in starts) / width


async def mixed(http, a, rng):
    out = []
    for places in a.arrivals:
        steady = [Reply(0.0) for _ in range(16 - places)]
        tasks = [asyncio.create_task(complete(http, a.base, prompt(1024, rng), 200000, r, **RECIPE)) for r in steady]
        while not all(len(r.at) > 20 for r in steady):
            for t in tasks:
                if t.done():
                    t.result()
            await asyncio.sleep(0.05)
        lo = time.perf_counter()

        async def arrive():
            return [await complete(http, a.base, prompt(a.arrival, rng), 128, **RECIPE) for _ in range(a.rounds)]

        new = [r for rs in await asyncio.gather(*(arrive() for _ in range(places))) for r in rs]
        hi = time.perf_counter()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        rates = [sum(lo < x <= hi for x in r.at) / (hi - lo) for r in steady]
        worst = [worst_window(r.at, lo, hi) for r in steady]
        gaps = [max(b - c for b, c in zip(r.at[1:], r.at) if b > lo) for r in steady]
        res = dict(decoding=len(steady), arriving_at_once=places, arrival_tokens=a.arrival, seconds=round(hi - lo, 1),
                   decoding_tokens_s_user=spread(rates), worst_5s_tokens_s_user=round(min(worst), 2),
                   longest_gap_s=round(max(gaps), 3), arrival_ttft_s=spread([r.ttft for r in new]),
                   arrival_tokens_s_user=spread([r.rate for r in new]),
                   target_met=min(worst + [r.rate for r in new]) >= 5.0)  # fmt: skip
        out.append(res)
        print("  mixed", res, flush=True)
        await asyncio.sleep(0.5)
    return out


async def main(a):
    rng = random.Random(a.seed)
    result = dict(started=time.strftime("%FT%TZ", time.gmtime()), args={k: v for k, v in vars(a).items()})

    def stats():
        return json.load(open(a.stats)) if a.stats else None

    async with session() as http:
        for name in a.only:
            if a.stats:  # written every 10 s, on the next step: without this, `before` can be a file the last server left
                await asyncio.sleep(11)
                await complete(http, a.base, prompt(8, rng), 4, **RECIPE)
            before, m0 = stats(), await metrics(http, a.base)
            print(name, flush=True)
            result[name] = await globals()[name](http, a, rng)
            m1 = await metrics(http, a.base)
            result[f"{name}_preemptions"] = m1.get("vllm:num_preemptions_total", 0) - m0.get(
                "vllm:num_preemptions_total", 0
            )
            if before:
                await asyncio.sleep(11)  # the stats file is written every 10 s, on the next step
                await complete(http, a.base, prompt(8, rng), 4, **RECIPE)
                after = stats()
                steps, host = (after[k] - before[k] for k in ("decode_steps", "host_sampled_steps"))
                result[f"{name}_host_sampled"] = dict(steps=steps, host=host, share=round(host / max(1, steps), 4))
            print(json.dumps({k: v for k, v in result.items() if k.startswith(name)}, indent=1), flush=True)
    if a.out:
        json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ints = lambda s: [int(x) for x in s.split(",") if x]  # noqa: E731
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--only", type=lambda s: s.split(","), default=["point", "text", "cold", "sweep", "mixed"])
    p.add_argument("--users", type=ints, default=[1, 16])
    p.add_argument("--context", type=ints, default=[128, 4096, 32768])
    p.add_argument("--long", type=ints, default=[])
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--points", type=int, default=40)
    p.add_argument("--sweep-requests", type=int, default=24)
    p.add_argument("--sweep-max", type=int, default=20000)
    p.add_argument("--arrival", type=int, default=32768)
    p.add_argument("--arrivals", type=ints, default=[1, 4])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=None)  # None: new prompts each run, so nothing is cached
    p.add_argument("--stats")
    p.add_argument("--out")
    a = p.parse_args()
    a.base = f"http://127.0.0.1:{a.port}"
    asyncio.run(main(a))
