# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Long prompts arriving while 16 users decode.

--case arrivals (the run_spec case, the headline): 16 users keep decoding long outputs, each starting its next one at
    once, and extra 32768-token prompts arrive on top. All 16 slots are taken, so an arrival first waits for a slot; time
    to first token counts from arrival, and the wait is also given by itself.
--case closed: 16 users in a closed loop, each sending a new 32768-token prompt when its reply ends, so at most 15 decode
    while one prefills.

Per user: tokens/s. Over time: the slowest active user in a sliding window (a user is active from its first token of a
reply to its last). Slot times come from the adapter's stats file."""

import asyncio
import random
import statistics as st
import time

from .client import adapter_stats, args, complete, prompt, report, session


def slowest_over_time(replies, window, step=0.5):
    """[(second, active users, tokens/s of the slowest)] over windows in which a reply was active throughout."""
    began, end = min(r.times[0] for r in replies), max(r.times[-1] for r in replies)
    out, t = [], began
    while t + window <= end:
        rates = [
            sum(t < x <= t + window for x in r.times) / window
            for r in replies
            if r.times[0] <= t and r.times[-1] >= t + window
        ]
        if rates:
            out.append((round(t - began, 1), len(rates), round(min(rates), 2)))
        t += step
    return out


def quantiles(xs):
    xs = sorted(xs)
    return (
        dict(n=len(xs), mean=round(st.mean(xs), 2), median=round(st.median(xs), 2), max=round(xs[-1], 2)) if xs else {}
    )


async def run(a):
    rng = random.Random(1)
    replies, arrivals = [], []
    async with session() as http:

        async def user(k, stop):
            i = 0
            while not stop.is_set():
                long = a.case == "closed" and i > 0
                ids = prompt(a.prompt if long else 200 + k, 10_000 * k + i + int(time.time()))
                r = await complete(http, a.port, ids, rng.randrange(a.output // 2, a.output * 3 // 2), ignore_eos=True)
                (arrivals if long else replies).append(r)
                i += 1

        stop = asyncio.Event()
        users = [asyncio.create_task(user(k, stop)) for k in range(16)]
        if a.case == "arrivals":
            await asyncio.sleep(a.settle)

            async def extra(i):
                await asyncio.sleep(i * a.every)
                arrivals.append(
                    await complete(http, a.port, prompt(a.prompt, 900_000 + i + int(time.time())), 32, ignore_eos=True)
                )

            await asyncio.gather(*(extra(i) for i in range(a.arrivals)))
        else:
            while len(arrivals) < a.arrivals:
                await asyncio.sleep(0.2)
        stop.set()
        await asyncio.gather(*users)
    await asyncio.sleep(1.5)
    arrivals.sort(key=lambda r: r.sent)
    seats = [t for t, n, _ in adapter_stats(a.port).get("seats", []) if n == a.prompt and t >= arrivals[0].sent]
    active = replies if a.case == "arrivals" else replies + arrivals
    first, last = min(r.sent for r in arrivals), max(r.times[0] for r in arrivals)
    timeline = slowest_over_time(active, a.window)
    offset = min(r.times[0] for r in active)
    loaded = [x for x in timeline if x[0] + a.window >= first - offset and x[0] <= last - offset]
    out = {
        "case": a.case
        + (": 16 users decoding plus arrivals" if a.case == "arrivals" else ": closed loop of 16, one prefilling"),
        "prompt_tokens": a.prompt,
        "time_to_first_token_s": quantiles([r.ttft for r in arrivals]),
        "tokens_per_s_per_user": quantiles([r.rate for r in active]),
        "slowest_user_tokens_per_s": min(x[2] for x in loaded),
        "windows_below_5": f"{sum(x[2] < 5 for x in loaded)} of {len(loaded)} ({a.window} s each)",
        "longest_gap_s": round(max(y - x for r in active for x, y in zip(r.times, r.times[1:])), 2),
    }
    if len(seats) == len(arrivals):  # first come, first served
        out["wait_for_slot_s"] = quantiles([s - r.sent for s, r in zip(seats, arrivals)])
        out["slot_to_first_token_s"] = quantiles([r.times[0] - s for s, r in zip(seats, arrivals)])
    else:
        out["wait_for_slot_s"] = f"not matched: {len(seats)} slot events for {len(arrivals)} arrivals"
    out["timeline_second_active_slowest"] = loaded[:: max(1, len(loaded) // 40)]
    return out


def main():
    ap = args(__doc__)
    ap.add_argument("--case", choices=["arrivals", "closed"], default="arrivals")
    ap.add_argument("--prompt", type=int, default=32768)
    ap.add_argument("--arrivals", type=int, default=6)
    ap.add_argument("--every", type=float, default=4.0, help="seconds between arrivals")
    ap.add_argument("--output", type=int, default=600, help="mean output tokens of a decoding user")
    ap.add_argument("--settle", type=float, default=5.0)
    ap.add_argument("--window", type=float, default=2.0)
    a = ap.parse_args()
    report(a, asyncio.run(run(a)))


if __name__ == "__main__":
    main()
