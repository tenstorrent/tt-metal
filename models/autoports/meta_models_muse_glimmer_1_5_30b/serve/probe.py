# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Served determinism probe: greedy token ids must not depend on batch, arrival time, cache state or the build.

  python serve/probe.py [--port N] [--save FILE | --against FILE] [--long 10000] [--session 30000]

1. ten concurrent requests with staggered arrivals and very different lengths (two of --long tokens), one of them a
   --session token prompt; 2. that session continued twice, reusing its own cache; 3. the same requests alone (the
   long ones to --solo tokens): batched = solo; 4. the session's last turn after /reset_prefix_cache: reuse = cold;
5. seeded sampling, alone and among others: same seed, same tokens. With --against: equal to a saved run's ids.
Exit 1 on any difference, on a reply that ends early, and when nothing arrives for --hang seconds.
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

from client import GREEDY, RECIPE, Reply, complete, get, session


def texts():
    """Real text, the same on every run: repository docs, tokenized."""
    from transformers import AutoTokenizer

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
    home = os.environ.get("HF_HOME", os.path.join(os.path.dirname(root), "hf"))
    tok = AutoTokenizer.from_pretrained(glob.glob(home + "/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*")[0])
    names = ["METALIUM_GUIDE.md", "CONTRIBUTING.md", "INSTALLING.md", "README.md"]
    text = "\n\n".join(open(os.path.join(root, n), encoding="utf-8").read() for n in names)
    ids = tok.encode(text, add_special_tokens=False)
    return ids * (1 + 60000 // len(ids))


def first_difference(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), None if len(a) == len(b) else n)


async def run(a):
    ids, bad, saved = texts(), [], {}
    rng = random.Random(0)
    lengths = [37, 128, 700, 1500, 2049, 4096, 5000, 9000, 260]
    outs = [a.long, 300, 900, 64, a.long, 1500, 128, 2500, 600]
    reqs = {f"r{i}": (ids[i * 997 : i * 997 + n], o) for i, (n, o) in enumerate(zip(lengths, outs))}
    reqs["session"] = (ids[: a.session], 400)

    def check(what, got, want):
        at = first_difference(got, want)
        print(f"  {'ok  ' if at is None else 'DIFF'} {what}: {len(got)} tokens" + ("" if at is None else f", first difference at {at}"),
              flush=True)  # fmt: skip
        if at is not None:
            bad.append(what)

    async with session() as http:
        live: list[Reply] = []

        async def ask(prompt_ids, n, **params):
            r = Reply(time.perf_counter())
            live.append(r)
            await complete(http, a.base, prompt_ids, n, r, **(params or GREEDY))
            live.remove(r)
            if len(r.ids) != n:
                bad.append(f"{len(r.ids)} of {n} tokens")
            return r

        async def watch():
            count, since = -1, time.perf_counter()
            while True:
                await asyncio.sleep(1)
                now = sum(len(r.ids) for r in live)
                if now != count or not live:
                    count, since = now, time.perf_counter()
                elif time.perf_counter() - since > a.hang:
                    print(f"HANG: no token for {a.hang} s with {len(live)} requests open", flush=True)
                    os._exit(1)

        dog = asyncio.create_task(watch())
        await get_ok(http, a.base)
        print("1. concurrent, staggered", flush=True)

        async def later(delay, name):
            await asyncio.sleep(delay)
            return name, await ask(*reqs[name])

        t0 = time.perf_counter()
        batch = dict(await asyncio.gather(*(later(rng.uniform(0, a.stagger), k) for k in reqs)))
        print(f"   {sum(len(r.ids) for r in batch.values())} tokens in {time.perf_counter() - t0:.0f} s", flush=True)
        saved = {k: r.ids for k, r in batch.items()}

        print("2. session continued", flush=True)
        turn, prev = list(reqs["session"][0]), batch["session"].ids
        for i in range(2):
            turn = turn + prev + ids[50000 + 100 * i : 50100 + 100 * i]
            r = await ask(turn, 300)
            if r.cached < 0.9 * (len(turn) - 500):
                bad.append(f"session turn {i + 1} reused only {r.cached} of {len(turn)} tokens")
            print(f"   turn {i + 1}: {len(turn)} tokens in, {r.cached} cached, first token {r.ttft:.2f} s", flush=True)
            prev = saved[f"turn{i + 1}"] = r.ids

        print("3. alone, nothing cached", flush=True)
        for name, (p, n) in reqs.items():
            await reset(http, a.base)
            n = min(n, a.solo)
            check(f"{name} batched = solo", batch[name].ids[:n], (await ask(p, n)).ids)

        print("4. session, cold", flush=True)
        await reset(http, a.base)
        r = await ask(turn, 300)
        if r.cached:
            bad.append("the cold session was cached")
        check("session reuse = cold", saved["turn2"], r.ids)

        print("5. seeded sampling", flush=True)
        par = [dict(RECIPE, seed=s) for s in (1, 2**63 - 1, 42)]
        alone = [(await ask(reqs["r1"][0], 200, **p)).ids for p in par]
        filler = [asyncio.create_task(ask(ids[7 * i : 7 * i + 300], 400 + 40 * i, **RECIPE)) for i in range(6)]
        crowd = await asyncio.gather(*(ask(reqs["r1"][0], 200, **p) for p in par))
        await asyncio.gather(*filler)
        for p, x, y in zip(par, alone, crowd):
            check(f"seed {p['seed']} in a batch = solo", y.ids, x)
        if len({tuple(x) for x in alone}) != 3:
            bad.append("different seeds, same text")
        saved |= {f"seed{p['seed']}": x for p, x in zip(par, alone)}
        dog.cancel()

    if a.against:
        print(f"6. against {a.against}", flush=True)
        want = json.load(open(a.against))
        if want["args"] != [a.long, a.session]:
            sys.exit("the saved run used other lengths")
        for k, v in want["ids"].items():
            check(f"{k} = saved", saved[k], v)
    if a.save:
        json.dump(dict(args=[a.long, a.session], ids=saved), open(a.save, "w"))
    print("PROBE " + (f"FAILED: {bad}" if bad else "passed"))
    return 1 if bad else 0


async def get_ok(http, base):
    status, _ = await get(http, base, "/health")
    if status != 200:
        sys.exit(f"/health answers {status}")


async def reset(http, base):
    async with http.post(f"{base}/reset_prefix_cache") as r:
        if r.status != 200:
            sys.exit(f"/reset_prefix_cache answers {r.status}: the server needs VLLM_SERVER_DEV_MODE=1")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--save")
    p.add_argument("--against")
    p.add_argument("--long", type=int, default=10000)
    p.add_argument("--solo", type=int, default=2500)
    p.add_argument("--session", type=int, default=30000)
    p.add_argument("--stagger", type=float, default=20.0)
    p.add_argument("--hang", type=float, default=120.0)
    a = p.parse_args()
    a.base = f"http://127.0.0.1:{a.port}"
    sys.exit(asyncio.run(run(a)))
