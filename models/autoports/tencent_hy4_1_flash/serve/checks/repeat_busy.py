# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Does a greedy request give the same bits every time while 15 others run? Every run has a cache key of its own, so none starts at a
cached prefix (the cache cannot be reset while requests run) and all have the same chunks. The others start before the first run and stay
until the end, so all runs use the 16-user program. Two ways, one after the other: "device", as served, where the device chooses the token
(tokens compared), and "host", with the 20 best log probabilities compared too, for which the whole batch is sampled on the host (about 4
times slower for everybody). Nothing else may run on the server, or the 16 slots are not enough."""

import asyncio
from pathlib import Path

import numpy as np

from .client import MODEL, args, prompt, report, session


async def ask(http, port, ids, n, salt, host=False):
    body = dict(model=MODEL, prompt=ids, max_tokens=n, temperature=0.0, ignore_eos=True, return_token_ids=True, cache_salt=salt)
    if host:
        body |= dict(logprobs=20, return_tokens_as_token_ids=True)
    async with http.post(f"http://127.0.0.1:{port}/v1/completions", json=body) as r:
        out = await r.json()
        if r.status != 200:
            raise RuntimeError(str(out)[:300])
    c = out["choices"][0]
    if len(c["token_ids"]) != n:
        raise RuntimeError(f"{salt}: {len(c['token_ids'])} tokens, not {n}")
    return c["token_ids"], c["logprobs"]["top_logprobs"] if host else [{}] * n


async def run(a):
    result = {}
    async with session() as http:
        stop = asyncio.Event()

        async def filler(i):
            k = 0
            while not stop.is_set():
                k += 1
                await ask(http, a.port, prompt(40 + i, 500 + i), 400, f"filler {i} {k}")

        fill = [asyncio.create_task(filler(i)) for i in range(15)]
        await asyncio.sleep(15)
        for host, way in enumerate(("device", "host")):
            for f in a.texts:
                ids = [int(v) for v in np.load(f)["ids"].reshape(-1)]
                for n in a.cuts:
                    if len(ids) <= n:
                        continue
                    runs = [await ask(http, a.port, ids[:n], a.tokens[host], f"{way} {Path(f).stem} {n} {i}", host) for i in range(a.repeat)]
                    differ = []
                    for i, r in enumerate(runs[1:], 1):
                        at = [j for j in range(a.tokens[host]) if r[0][j] != runs[0][0][j] or r[1][j] != runs[0][1][j]]
                        if at:
                            p, q = runs[0][1][at[0]], r[1][at[0]]
                            differ.append(dict(run=i, first=at[0], largest=round(max((abs(p[t] - q[t]) for t in p if t in q), default=0.0), 4)))
                    result[f"{way} {Path(f).stem} {n}"] = dict(runs=len(runs), differ=differ)
                    print(f"{way} {Path(f).stem} {n}: {len(runs)} runs of {a.tokens[host]} tokens, {len(differ)} differ from the first", flush=True)
        stop.set()
        await asyncio.gather(*fill)
    result["pass"] = bool(result) and not any(v["differ"] for v in result.values())
    return result


def main():
    ap = args(__doc__)
    ap.add_argument("--texts", nargs="+", required=True, help="npz files with ids")
    ap.add_argument("--cuts", nargs="*", type=int, default=[300, 1000, 2500])
    ap.add_argument("--tokens", type=int, nargs=2, default=[128, 40], help="tokens per run: device, host")
    ap.add_argument("--repeat", type=int, default=4)
    a = ap.parse_args()
    out = asyncio.run(run(a))
    report(a, out)
    raise SystemExit(not out["pass"])


if __name__ == "__main__":
    main()
