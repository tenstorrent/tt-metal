# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Served speed by number of users and prompt length, on real text (the experts a step reads depend on it).

For each case USERSxTOKENS: (1) all prompts arrive at once, cold, one token each: time to first token per user, queueing
included; (2) the same prompts again, now from the prefix cache, --output tokens each: tokens/s per user, counted only
between the last user's first token and the first user's last, so while all of them decode. A case where that overlap is
shorter than half of --output is an error, not a number. Prompts are windows of one long token list that start at
different places, so no two share a prefix."""

import asyncio
import json
import statistics as st

from .client import args, complete, post, report, session


def windows(ids, users, n, case):
    """one prompt per user; the list is read in a circle"""
    step = len(ids) // users
    out = []
    for k in range(users):
        at = (k * step + 97 * case) % len(ids)
        x = ids[at:] + ids[:at]
        while len(x) < n:
            x = x + x
        out.append(x[:n])
    heads = {tuple(p[:32]) for p in out}
    assert len(heads) == users, "two prompts start alike"
    return out


async def case(http, a, ids, users, n, number):
    post(a.port, "/reset_prefix_cache")
    ps = windows(ids, users, n, number)
    cold = await asyncio.gather(*(complete(http, a.port, p, 1, temperature=a.temperature) for p in ps))
    assert not any(r.cached for r in cold), "a cold prompt was cached"
    rs = await asyncio.gather(
        *(complete(http, a.port, p, a.output, ignore_eos=True, temperature=a.temperature) for p in ps)
    )
    assert all(len(r.ids) == a.output for r in rs), [len(r.ids) for r in rs]
    begin, end = max(r.times[0] for r in rs), min(r.times[-1] for r in rs)
    counts = [sum(begin < t <= end for t in r.times) for r in rs]
    if end <= begin or min(counts) < a.output / 2:
        raise RuntimeError(f"{users}x{n}: the users overlap for only {counts} tokens; raise --output")
    per_user = [c / (end - begin) for c in counts]
    ttft = sorted(r.ttft for r in cold)
    return dict(
        users=users,
        prompt=n,
        ttft_cold_s=dict(first=round(ttft[0], 3), mean=round(st.mean(ttft), 3), last=round(ttft[-1], 3)),
        ttft_cached_s=round(st.mean(r.ttft for r in rs), 3),
        cached_share=round(sum(r.cached for r in rs) / (users * n), 3),
        tokens_per_s_per_user=round(st.mean(per_user), 2),
        slowest_user=round(min(per_user), 2),
        tokens_per_s_total=round(sum(per_user), 1),
        ms_per_token=round(1e3 / st.mean(per_user), 2),
    )


async def run(a):
    ids = json.load(open(a.text))["ids"]
    out = []
    async with session() as http:
        for i, c in enumerate(a.cases.split(",")):
            users, n = (int(x) for x in c.split("x"))
            out.append(await case(http, a, ids, users, n, i))
            print(json.dumps(out[-1]), flush=True)
    return out


def main():
    ap = args(__doc__)
    ap.add_argument("--cases", default="1x128,1x4096,1x32768,1x131072,16x128,16x4096,16x32768,8x131072")
    ap.add_argument("--text", required=True, help='JSON file with "ids", at least a few thousand tokens of real text')
    ap.add_argument("--output", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.9)
    a = ap.parse_args()
    report(a, asyncio.run(run(a)))


if __name__ == "__main__":
    main()
