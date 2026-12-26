# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Served soak: long conversations that generate across multiples of 8192 tokens while others join, leave and are cut off.

  python serve/soak.py --save FILE       on one server (say, SPECULATE=0 serve/launch.sh)
  python serve/soak.py --against FILE    on the other: every request must give the same token ids

13 conversations grow by 8192 tokens per turn, up to 57K (two of them to 139K) tokens; each turn's prompt ends 5 to 150 tokens before a
multiple of 8192 and its reply runs past it. The text between turns is scripted, not the reply, so both servers get the same prompts, and a
later turn reads the blocks of the earlier ones from the prefix cache: a write into another request's block shows there too. Beside
them 5 clients send short requests, one hangs up in the middle of its replies, and teams of 4 agents start within a second of each other with
a long system prompt in common: one's prompt then has a prefix hit on blocks that another's is still writing. Half of the requests are greedy, half sampled with a
seed. Arrival times differ from run to run; the token ids must not. Exit 1 on a difference, a short reply, or no token for --hang seconds.
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import random
import sys
import time

from client import GREEDY, RECIPE, Reply, complete, metrics, session
from probe import first_difference, get_ok

STEP = 8192


def corpus(n):
    """n tokens of docs and code, the same on every run; no two conversations get the same part"""
    from transformers import AutoTokenizer

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
    home = os.environ.get("HF_HOME", os.path.join(os.path.dirname(root), "hf"))
    tok = AutoTokenizer.from_pretrained(glob.glob(home + "/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*")[0])
    ids = []
    for pattern in ("tech_reports/**/*.md", "ttnn/cpp/ttnn/operations/**/*.cpp"):
        for path in sorted(glob.glob(f"{root}/{pattern}", recursive=True)):
            ids += tok.encode(open(path, encoding="utf-8", errors="replace").read(), add_special_tokens=False)
            if len(ids) >= n:
                return ids[:n]
    sys.exit(f"only {len(ids)} tokens of text")


def plan(ids):
    """-> clients that start together (teams at their turn): lists of (name, prompt, tokens to give, sampling, tokens after which the client hangs up or None)"""
    rng, at, clients = random.Random(8192), 0, []

    def take(n):
        nonlocal at
        at += n
        return ids[at - n : at]

    def sampling():
        return GREEDY if rng.random() < 0.5 else dict(RECIPE, seed=rng.randrange(2**62))

    for c in range(13):
        last = 17 if c < 2 else 7
        text, turns = take(last * STEP), []
        for k in range(1 + c % 2, last + 1):
            before = rng.randrange(5, 150)
            turns.append((f"talk{c}.{k}", text[: k * STEP - before], before + rng.randrange(100, 400), sampling(), None))
        clients.append(turns)
    for c in range(5):
        clients.append([(f"short{c}.{i}", take(rng.randrange(100, 6000)), rng.randrange(50, 600), sampling(), None) for i in range(30)])
    clients.append([(f"cut{i}", take(rng.randrange(9000, 40000)), 2000, sampling(), rng.randrange(1, 400)) for i in range(20)])
    teams = []
    for t in range(15):
        common = take(rng.randrange(4500, 12000))
        teams.append([(f"team{t}.{i}", common + take(rng.randrange(20, 900)), rng.randrange(50, 300), sampling(), None) for i in range(4)])
    return clients, teams


async def run(a):
    clients, teams = plan(corpus(2_600_000))
    want = json.load(open(a.against)) if a.against else None
    got, bad, live, cached = {}, [], [], 0
    async with session() as http:
        await get_ok(http, a.base)
        async with http.post(f"{a.base}/reset_prefix_cache") as r:
            assert r.status == 200
        before = await metrics(http, a.base)

        async def watch():
            count, since = -1, time.perf_counter()
            while True:
                await asyncio.sleep(1)
                now = sum(len(r.ids) for r in live) + len(got)
                if now != count or not live:
                    count, since = now, time.perf_counter()
                elif time.perf_counter() - since > a.hang:
                    print(f"HANG: no token for {a.hang} s with {len(live)} requests open", flush=True)
                    os._exit(1)

        async def client(i, turns, within=20):
            nonlocal cached
            rng = random.Random(i)
            await asyncio.sleep(rng.uniform(0, within))
            for name, prompt, n, params, cut in turns:
                r = Reply(time.perf_counter())
                live.append(r)
                job = asyncio.create_task(complete(http, a.base, prompt, n, r, **params))
                if cut is None:
                    await job
                    got[name] = r.ids
                    cached += r.cached
                    at = first_difference(r.ids, want[name]) if want else None
                    if len(r.ids) != n or at is not None:
                        bad.append(name)
                        print(f"  DIFF {name}: prompt {len(prompt)}, {len(r.ids)} of {n} tokens, first difference at {at} (position "
                              f"{len(prompt) + (at or 0)})", flush=True)  # fmt: skip
                else:
                    while len(r.ids) < cut and not job.done():
                        await asyncio.sleep(0.01)
                    job.cancel()
                    await asyncio.gather(job, return_exceptions=True)
                live.remove(r)
                await asyncio.sleep(rng.uniform(0, 1.5))

        async def teamwork():
            await asyncio.sleep(10)
            for t, team in enumerate(teams):
                await asyncio.gather(*(client(1000 + 10 * t + i, [one], within=1) for i, one in enumerate(team)))

        dog, t0 = asyncio.create_task(watch()), time.perf_counter()
        await asyncio.gather(teamwork(), *(client(i, t) for i, t in enumerate(clients)))
        dog.cancel()
        after = await metrics(http, a.base)
    tokens = sum(map(len, got.values()))
    print(f"{len(got)} replies, {tokens} tokens, {cached} prompt tokens from the cache, {time.perf_counter() - t0:.0f} s, preemptions "
          f"{after.get('vllm:num_preemptions_total', 0) - before.get('vllm:num_preemptions_total', 0):.0f}")  # fmt: skip
    if a.save:
        json.dump(got, open(a.save, "w"))
    print("SOAK " + (f"FAILED: {len(bad)} replies differ or are short: {bad}" if bad else "passed" if want else "saved"))
    return 1 if bad else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--save")
    p.add_argument("--against")
    p.add_argument("--hang", type=float, default=180.0)
    args = p.parse_args()
    args.base = f"http://127.0.0.1:{args.port}"
    sys.exit(asyncio.run(run(args)))
