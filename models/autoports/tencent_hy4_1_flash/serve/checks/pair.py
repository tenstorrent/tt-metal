# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""How far one request's probabilities move between a batch of one and a full batch (two different decode programs).

Each case runs alone, then twice beside 15 other requests, greedy, with the 20 best log probabilities of every token. Up to the
first token that differs both have the same context, so their distributions can be compared: KL over the 20 best (their mass
is reported), and at the first difference the gap between the two best tokens beside the shift between the runs. The two runs
beside others use the same program and must be equal, bit for bit."""

import asyncio
import json
import math
from pathlib import Path

import numpy as np

from .client import MODEL, args, post, prompt, report, session


async def ask(http, port, ids, n):
    body = dict(model=MODEL, prompt=ids, max_tokens=n, temperature=0.0, ignore_eos=True, logprobs=20, return_tokens_as_token_ids=True)
    async with http.post(f"http://127.0.0.1:{port}/v1/completions", json=body) as r:
        out = await r.json()
        if r.status != 200:
            raise RuntimeError(str(out)[:300])
    lp = out["choices"][0]["logprobs"]
    return lp["tokens"], lp["top_logprobs"]


def compare(a, b):
    at = next((i for i, (p, q) in enumerate(zip(a[0], b[0])) if p != q), None)
    n = len(a[0]) if at is None else at + 1  # the distribution at the first difference still has the same context
    kl, shift, mass = [], [], []
    for p, q in zip(a[1][:n], b[1][:n]):
        both = [k for k in p if k in q]
        kl.append(sum(math.exp(p[k]) * (p[k] - q[k]) for k in both))
        shift.append(max(abs(p[k] - q[k]) for k in both[:3]) if both else float("nan"))
        mass.append(sum(math.exp(p[k]) for k in both))
    out = dict(compared=n, kl_mean=round(float(np.mean(kl)), 5), kl_max=round(max(kl), 4), shift_mean=round(float(np.mean(shift)), 4), mass=round(float(np.mean(mass)), 3))
    if at is not None:
        top = sorted(a[1][at].values(), reverse=True)
        out.update(first_difference=at, gap=round(top[0] - top[1], 4), shift_there=round(shift[at], 4))
    return out


async def run(a):
    todo = {f"random {n}": prompt(n, s) for n, s in ((300, 1008), (1500, 1009), (2048, 1005), (2049, 1006), (3000, 77), (5000, 1007))}
    for f in a.texts:
        ids = [int(v) for v in np.load(f)["ids"].reshape(-1)]
        for n in a.cuts:
            if len(ids) > n + 64:
                todo[f"{Path(f).stem} {n}"] = ids[:n]
    result = {}
    async with session() as http:
        solo = {}
        for k, ids in todo.items():
            post(a.port, "/reset_prefix_cache")
            solo[k] = await ask(http, a.port, ids, a.tokens)
        stop = asyncio.Event()

        async def filler(i):
            while not stop.is_set():
                await ask(http, a.port, prompt(40 + i, 500 + i), 400)

        fill = [asyncio.create_task(filler(i)) for i in range(15)]
        await asyncio.sleep(15)
        for k, ids in todo.items():
            two = []
            for _ in range(2):
                post(a.port, "/reset_prefix_cache")
                two.append(await ask(http, a.port, ids, a.tokens))
            result[k] = dict(compare(solo[k], two[0]), batch_repeats=two[0] == two[1])
            print(k, json.dumps(result[k]), flush=True)
            if a.ids and "first_difference" in result[k]:  # both have the same tokens up to there: for the fp32 reference
                at = result[k]["first_difference"]
                own = [int(t.rsplit(":", 1)[1]) for t in solo[k][0]]
                Path(a.ids).mkdir(parents=True, exist_ok=True)
                name = Path(a.ids) / k.replace(" ", "_")
                name.with_suffix(".json").write_text(json.dumps(dict(ids=list(ids) + own[:at], alone=solo[k][1][at], batch=two[0][1][at])))
        stop.set()
        for t in fill:
            t.cancel()
        await asyncio.gather(*fill, return_exceptions=True)
    return result


def main():
    ap = args(__doc__)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--texts", nargs="*", default=[], help="npz files with ids")
    ap.add_argument("--ids", help="folder: context and both distributions of every first difference")
    ap.add_argument("--cuts", nargs="*", type=int, default=[300, 1000, 2500])
    a = ap.parse_args()
    report(a, asyncio.run(run(a)))


if __name__ == "__main__":
    main()
