# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Determinism probe: each request alone, then all together with staggered starts and ends, then a session continued from
the prefix cache against a cold prefill of the same tokens. Any differing token is a defect.

--save keeps the ids; --against compares with an earlier accepted run of the same checkpoint and sizes."""

import asyncio
import json
import sys
import time
from pathlib import Path

from .client import args, complete, post, prompt, report, session


def cases(a):
    """(name, prompt ids, tokens, sampling). Half greedy, half seeded at the card's temperature."""
    out = []  # seeds avoid -1, which vLLM reads as unseeded
    for i in range(a.requests):
        n = [37, 255, 256, 257, 900, 2048, 2049, 5000, 300, 1500][i % 10] + i // 10
        tokens = [a.tokens, a.tokens // 4, a.tokens // 2][i % 3]
        sampling = dict(temperature=0.0) if i % 2 else dict(temperature=0.9, seed=[7, -500, (1 << 40) + 7][i % 3] + i)
        out.append((f"p{n}", prompt(n, 1000 + i), tokens, dict(sampling, ignore_eos=True)))
    out.append(("long", prompt(a.long, 77), a.tokens, dict(temperature=0.0, ignore_eos=True)))
    return out


def differ(x, y):
    if x == y:
        return None
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))


async def run(a):
    todo, result, bad = cases(a), {}, []
    async with session() as http:

        async def one(case, delay=0.0):
            await asyncio.sleep(delay)
            _, ids, n, sampling = case
            return await complete(http, a.port, ids, n, **sampling)

        def compare(label, name, got, want):
            at = differ(got, want)
            if at is not None:
                bad.append(f"{label} {name}: first difference at token {at} of {len(want)}")

        post(a.port, "/reset_prefix_cache")
        began = time.time()
        solo = [await one(c) for c in todo]
        result["solo_seconds"] = round(time.time() - began, 1)
        post(a.port, "/reset_prefix_cache")
        began = time.time()
        together = await asyncio.gather(*(one(c, 0.35 * i) for i, c in enumerate(todo)))
        result["together_seconds"] = round(time.time() - began, 1)
        for c, s, t in zip(todo, solo, together):
            compare("batched vs alone", c[0], t.ids, s.ids)

        # Two follow-up turns: one extends the reply (request-end snapshot), one drops it (prompt-end snapshot).
        name, ids, n, sampling = todo[-1]
        sessions = {"extends the reply": ids + solo[-1].ids + prompt(700, 5), "drops the reply": ids + prompt(700, 6)}
        for label, follow in sessions.items():
            post(a.port, "/reset_prefix_cache")
            await one(todo[-1])
            warm = await complete(http, a.port, follow, 64, **sampling)
            post(a.port, "/reset_prefix_cache")
            cold = await complete(http, a.port, follow, 64, **sampling)
            compare("session vs cold", label, warm.ids, cold.ids)
            result[f"session {label}"] = dict(prompt=len(follow), cached=warm.cached, cached_cold=cold.cached)
            edge = (len(ids) + (len(solo[-1].ids) - 1 if "extends" in label else -1)) // 256 * 256
            if warm.cached != edge or cold.cached:
                bad.append(f"session {label}: cached {warm.cached} warm (expected {edge}), {cold.cached} cold")
    ids = {c[0]: s.ids for c, s in zip(todo, solo)}
    if a.against:
        for name, want in json.loads(Path(a.against).read_text()).items():
            compare("against the accepted run", name, ids.get(name, []), want)
    if a.save and not bad:
        Path(a.save).write_text(json.dumps(ids))
    result.update(requests=len(todo), tokens=sum(len(s.ids) for s in solo), failed=bad)
    return result


def main():
    ap = args(__doc__)
    ap.add_argument("--requests", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=600, help="longest generation")
    ap.add_argument("--long", type=int, default=30000, help="length of the long prompt")
    ap.add_argument("--save")
    ap.add_argument("--against")
    a = ap.parse_args()
    result = asyncio.run(run(a))
    report(a, result)
    sys.exit(bool(result["failed"]))


if __name__ == "__main__":
    main()
