# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Does a greedy request give the same bits every time while 15 others run? Every run has a cache key of its own, so none starts at a
cached prefix (the cache cannot be reset while requests run) and all have the same chunks. Tokens and the 20 best log probabilities are
compared with the first run's. The others start before the first run and stay until the end, so all runs use the 16-user program."""

import asyncio
from pathlib import Path

import numpy as np

from .client import MODEL, args, prompt, report, session


async def ask(http, port, ids, n, salt):
    body = dict(model=MODEL, prompt=ids, max_tokens=n, temperature=0.0, ignore_eos=True, logprobs=20, return_tokens_as_token_ids=True, cache_salt=salt)
    async with http.post(f"http://127.0.0.1:{port}/v1/completions", json=body) as r:
        out = await r.json()
        if r.status != 200:
            raise RuntimeError(str(out)[:300])
    lp = out["choices"][0]["logprobs"]
    return lp["tokens"], lp["top_logprobs"]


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
        for f in a.texts:
            ids = [int(v) for v in np.load(f)["ids"].reshape(-1)]
            for n in a.cuts:
                if len(ids) <= n:
                    continue
                runs = [await ask(http, a.port, ids[:n], a.tokens, f"{Path(f).stem} {n} {i}") for i in range(a.repeat)]
                differ = []
                for i, r in enumerate(runs[1:], 1):
                    at = [j for j in range(a.tokens) if r[0][j] != runs[0][0][j] or r[1][j] != runs[0][1][j]]
                    if at:
                        p, q = runs[0][1][at[0]], r[1][at[0]]
                        differ.append(dict(run=i, first=at[0], largest=round(max(abs(p[t] - q[t]) for t in p if t in q), 4)))
                result[f"{Path(f).stem} {n}"] = dict(runs=len(runs), differ=differ)
        stop.set()
        await asyncio.gather(*fill)
    result["pass"] = bool(result) and not any(v["differ"] for v in result.values())
    return result


def main():
    ap = args(__doc__)
    ap.add_argument("--texts", nargs="+", required=True, help="npz files with ids")
    ap.add_argument("--cuts", nargs="*", type=int, default=[300, 1000, 2500])
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--repeat", type=int, default=4)
    a = ap.parse_args()
    out = asyncio.run(run(a))
    report(a, out)
    raise SystemExit(not out["pass"])


if __name__ == "__main__":
    main()
