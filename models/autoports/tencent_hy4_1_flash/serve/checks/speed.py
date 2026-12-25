# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""One user: the 128-in/128-out point (--mode 128) or cold time to first token by prompt length (--mode ttft).

With --step-params (parameters one decode step reads) and --all-params, the 128 mode also gives the tier of the
served-speed skill: ceilings at 2 bytes per parameter and 560 GB/s per chip."""

import asyncio
import statistics as st

from .client import args, complete, post, prompt, report, session


async def run(a):
    out = {}
    async with session() as http:
        if a.mode == "128":
            for i in range(2):  # warm
                await complete(http, a.port, prompt(128, 50 + i), 128, ignore_eos=True)
            rs = [await complete(http, a.port, prompt(128, 100 + i), 128, ignore_eos=True) for i in range(a.repeat)]
            assert all(len(r.ids) == 128 and not r.cached for r in rs)
            ttft, rate = st.mean(r.ttft for r in rs), 1 / st.mean(1 / r.rate for r in rs)
            out = dict(requests=len(rs), ttft_ms=round(1e3 * ttft, 1), tokens_per_s=round(rate, 2))
            out["ttft_ms_each"] = [round(1e3 * r.ttft, 1) for r in rs]
            out["tokens_per_s_each"] = [round(r.rate, 2) for r in rs]
            if a.step_params and a.all_params:
                per_s = a.chips * 560e9
                decode_ceiling = per_s / (a.step_params * 2)
                ttft_ceiling = a.all_params * 2 / per_s
                d, t = rate / decode_ceiling, ttft / ttft_ceiling
                tier = (
                    "COMPLETE" if d >= 0.5 and t <= 2 else "FUNCTIONAL" if d >= 0.1 and t <= 10 else "below FUNCTIONAL"
                )
                out.update(tier=tier, share_of_decode_ceiling=round(d, 3), ttft_over_ceiling=round(t, 2))
        else:
            for n in (int(x) for x in a.lengths.split(",")):
                post(a.port, "/reset_prefix_cache")
                rs = [await complete(http, a.port, prompt(n, 9000 + n + i), 1) for i in range(a.repeat)]
                assert not any(r.cached for r in rs)
                out[n] = dict(ttft_s=round(st.mean(r.ttft for r in rs), 3), each=[round(r.ttft, 3) for r in rs])
                print(n, out[n], flush=True)
    return out


def main():
    ap = args(__doc__)
    ap.add_argument("--mode", choices=["128", "ttft"], default="128")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--lengths", default="128,2048,4096,8192,32768,131072")
    ap.add_argument("--step-params", type=float)
    ap.add_argument("--all-params", type=float)
    ap.add_argument("--chips", type=int, default=4)
    a = ap.parse_args()
    report(a, asyncio.run(run(a)))


if __name__ == "__main__":
    main()
