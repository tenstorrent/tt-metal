# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The row rule of verify blocks under ``vllm serve``: are the rows the engine class deals (generator_vllm_engine.py
``_deal``, from the output budgets the plugin hands ``decode_forward``) the rows OUR OWN serving loop deals for the
same requests? A script, not a test; the server is ``serve_vllm.sh`` on the mock mesh with the stand-in pool model
built with drafts, a speculating launch, and HY4_VLLM_DEAL_LOG naming a file (tests/run_vllm_mock_check.sh deal1 /
deal3 does all of it).

    python -m models.experimental.hy4_preview.fused.serve.vllm_check_deal --base-url http://127.0.0.1:18771 \
        --deal-log /path/deals.jsonl

It sends requests with different output limits (``max_tokens`` from 24 to 500, ``ignore_eos``) whose arrivals are
staggered, so the set of decoding requests keeps changing; each prompt has its own length, which is how a deal's
rows are matched to requests afterwards (the class logs each live row's first decode position = its prompt's
length). For every deal the class logged:

  1  the limits the class derived from the plugin's ``output_budgets`` are the ``max_tokens`` THIS client sent;
  2  the widths it dealt are what ``scheduler.Scheduler._layout`` (the loop's own method, on its own Request objects
     with rule "short") gives for those limits, the tokens so far, the same rotation, block width and draft cost.

Every request's tokens are also checked against the stand-in's function of the prompt (``scripted_pool.expected``).
Exit status 0 when all three hold and at least one deal differs from what the rule "young" would have dealt.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys

import aiohttp
import numpy as np

from models.experimental.hy4_preview.fused.serve.scripted_pool import LOW, SPAN, expected

LIMITS = (24, 400, 60, 300, 36, 500, 90, 250, 30, 350, 48, 450, 120, 200, 28, 320)


def loop_widths(limits, generated, block_max: int, rotate: int, draft_s: float, rule: str = "short", rows: int = 8, hist=None):  # fmt: skip
    """Rows a pass gives each decoding request BY THE SERVING LOOP: a ``Scheduler`` on the emulated engine, its rows
    bound to requests with these output limits and tokens so far, ``_layout()`` called as the loop calls it. hist:
    the acceptance histogram the rule's gains are of (None: the loop's configured one)."""
    from models.experimental.hy4_preview.fused.serve.config import ServeConfig
    from models.experimental.hy4_preview.fused.serve.engine import EmulatedEngine
    from models.experimental.hy4_preview.fused.serve.scheduler import Request, Scheduler

    more = {} if hist is None else {"accept_hist": tuple(hist)}
    if "draft_always" in ServeConfig.__dataclass_fields__:  # (a loop whose rule then takes no draft cost at all)
        more["draft_always"] = draft_s == 0.0
    cfg = ServeConfig(rows=rows, pass_rows=True, block_max=block_max, block_rule=rule, draft_pass_s=draft_s, **more)
    sched = Scheduler(cfg, EmulatedEngine(cfg))
    if hist is not None:  # (a loop that takes its gains by the histogram's NAME: the same numbers, set here)
        sched._accept_ge = tuple(sum(hist[k:]) / sum(hist) for k in (1, 2, 3))
    assert sched.block_max == block_max, (sched.block_max, block_max)
    for row, (limit, done) in enumerate(zip(limits, generated)):
        request = Request(np.zeros(4, dtype=np.int32), int(limit), lambda *a: None)
        request.generated = int(done)
        sched.rows[row] = request
    sched._rotate = int(rotate)
    sched._layout()
    return [r.width for r in sched.rows if r is not None]


async def complete(session, base, prompt, n, delay):
    await asyncio.sleep(delay)
    body = {"model": "tencent/Hy4-preview", "prompt": prompt, "max_tokens": n, "temperature": 0.0,
            "ignore_eos": True, "return_token_ids": True}  # fmt: skip
    async with session.post(f"{base}/v1/completions", json=body) as resp:
        text = await resp.text()
        if resp.status != 200:
            return {"error": f"{resp.status}: {text[:300]}"}
        return {"tokens": json.loads(text)["choices"][0].get("token_ids")}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18771")
    ap.add_argument("--deal-log", required=True)
    ap.add_argument("--requests", type=int, default=len(LIMITS))
    ap.add_argument("--stagger", type=float, default=0.12, help="seconds between two requests' starts")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    try:
        skip = sum(1 for _ in open(args.deal_log))
    except OSError:
        skip = 0
    # a prompt length a request: 301, 318, 335, .. (one pass of the stack each)
    # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
    # bearer:disable python_lang_weak_random
    prompts = [[LOW + rng.randrange(SPAN) for _ in range(301 + 17 * k)] for k in range(args.requests)]
    limits = [LIMITS[k % len(LIMITS)] for k in range(args.requests)]
    by_length = {len(p): n for p, n in zip(prompts, limits)}
    timeout = aiohttp.ClientTimeout(total=1800)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(force_close=True)) as session:
        got = await asyncio.gather(
            *(complete(session, args.base_url, p, n, k * args.stagger) for k, (p, n) in enumerate(zip(prompts, limits)))
        )
    wrong_text = [k for k, (p, n, g) in enumerate(zip(prompts, limits, got)) if g.get("tokens") != expected(p, n)]
    await asyncio.sleep(0.5)
    deals = [json.loads(line) for line in open(args.deal_log)][skip:]
    bad_limits, bad_widths, not_short, differs_from_young, wide = [], [], 0, 0, 0
    for i, d in enumerate(deals):
        truth = [by_length.get(born) for born in d["born"]]
        if d["rule"] != "short":
            not_short += 1
        if d["limits"] != truth:
            bad_limits.append((i, d["limits"], truth))
            continue
        ours = loop_widths(truth, d["generated"], d["block_max"], d["rotate"], d["draft_s"], hist=d.get("hist"))
        if ours != d["width"]:
            bad_widths.append((i, d["width"], ours, truth, d["generated"]))
        young = loop_widths(
            truth, d["generated"], d["block_max"], d["rotate"], d["draft_s"], rule="young", hist=d.get("hist")
        )
        differs_from_young += young != d["width"]
        wide += any(w > 1 for w in d["width"])
    print(f"requests: {len(got)} with limits {limits}; text wrong for {wrong_text or 'none'}")
    print(f"deals logged: {len(deals)} ({wide} with a block of more than one row); rule not short in {not_short}")
    print(
        f"limits from the plugin's budgets equal the client's max_tokens: {len(deals) - len(bad_limits)} of {len(deals)}"
    )
    print(
        f"widths equal the serving loop's Scheduler._layout (rule short): {len(deals) - len(bad_limits) - len(bad_widths)} of {len(deals)}"
    )
    print(f"deals where the rule young would have dealt other rows: {differs_from_young}")
    for item in (bad_limits + bad_widths)[:6]:
        print("  DIFFERS:", item)
    for d in deals[:: max(len(deals) // 4, 1)][:4]:
        print(
            f"  e.g. limits {d['limits']} tokens so far {d['generated']} -> rows {d['width']} (blocks up to {d['block_max']})"
        )
    ok = (
        not wrong_text and deals and not bad_limits and not bad_widths and not not_short and differs_from_young and wide
    )
    print("DEAL CHECK", "passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
