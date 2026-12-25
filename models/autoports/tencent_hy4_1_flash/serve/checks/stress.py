# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Random traffic that exercises slot reuse, shared prefixes, preemption, aborts and switches between device and host
sampling. Greedy requests must give the ids they give alone; everything must end cleanly.

Start the server with a pool too small for the load to get preemptions, e.g. with the stand-in:
    HY41_FAKE_POOL_TOKENS=32768 HY41_FAKE_SNAPSHOTS=8 serve/launch_server.sh --fake --max-model-len 16384"""

import asyncio
import random
import sys

from .accounting import read, summary
from .client import args, complete, post, prompt, report, session

HOST_ONLY = [
    dict(top_p=0.9),
    dict(top_k=20),
    dict(frequency_penalty=0.5),
    dict(repetition_penalty=1.2),
    dict(logprobs=3),
    dict(min_p=0.05),
    dict(logit_bias={"500": -100}),
    dict(structured_outputs={"json": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}),
]


async def run(a):
    rng = random.Random(a.seed)
    shared = [prompt(n, 40 + n) for n in (256, 1000, 2600, 4200)]
    greedy = []
    for i in range(a.distinct):
        ids = rng.choice(shared)[:] + prompt(rng.randrange(1, 900), i) if i % 2 else prompt(rng.randrange(1, 3000), i)
        greedy.append((ids, rng.randrange(20, a.tokens)))
    bad = []
    async with session() as http:
        want = [await complete(http, a.port, ids, n, temperature=0.0, ignore_eos=True) for ids, n in greedy]
        before = read(a.port)
        gate = asyncio.Semaphore(a.users)

        async def one(i):
            kind = i % 4
            async with gate:
                if kind < 2:
                    j = rng.randrange(len(greedy))
                    ids, n = greedy[j]
                    r = await complete(http, a.port, ids, n, temperature=0.0, ignore_eos=True)
                    if r.ids != want[j].ids:
                        at = next((k for k, (x, y) in enumerate(zip(r.ids, want[j].ids)) if x != y), len(r.ids))
                        bad.append(
                            f"request {i}, greedy {j}: differs from alone at token {at} of {n}, cached {r.cached}"
                        )
                elif kind == 2:
                    ids = rng.choice(shared) + prompt(rng.randrange(1, 500), i)
                    await complete(http, a.port, ids, rng.randrange(5, 60), temperature=0.9, **rng.choice(HOST_ONLY))
                else:
                    ids = rng.choice(shared) + prompt(rng.randrange(1, 3000), i)
                    task = complete(http, a.port, ids, a.tokens, temperature=0.9, ignore_eos=True)
                    try:
                        await asyncio.wait_for(task, rng.uniform(0.0, 1.5))  # the client hangs up
                    except asyncio.TimeoutError:
                        pass

        results = await asyncio.gather(*(one(i) for i in range(a.requests)), return_exceptions=True)
        bad += [f"request {i}: {type(e).__name__} {e}" for i, e in enumerate(results) if isinstance(e, BaseException)]
        await asyncio.sleep(1.5)
        post(a.port, "/v1/completions", dict(model="tencent/Hy4.1-flash", prompt=[1, 2, 3], max_tokens=20))
        after = read(a.port)
    delta = {k: v - before.get(k, 0) for k, v in after.items()}
    keep = ("adapter.releases", "adapter.prefix_hits", "adapter.slot_remaps", "adapter.decode_reloads")
    counts = {k: delta.get(k, 0) for k in keep + tuple(k for k in delta if k.startswith("snapshots."))}
    return dict(requests=a.requests, summary=summary(delta), counts=counts, failed=bad)


def main():
    ap = args(__doc__)
    ap.add_argument("--requests", type=int, default=160)
    ap.add_argument("--distinct", type=int, default=16)
    ap.add_argument("--users", type=int, default=24)
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    result = asyncio.run(run(a))
    report(a, result)
    sys.exit(bool(result["failed"]))


if __name__ == "__main__":
    main()
