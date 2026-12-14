# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The plugin's serving loop over the engine class (generator_vllm_board.py) under a running ``vllm serve`` whose
model is the stand-in ``scripted_pool.ScriptedPoolModel`` (serve_vllm.sh with HY4_VLLM_CLASS=sched, HY4_VLLM_MOCK=1 and HY4_VLLM_MODEL=
...scripted_pool:ScriptedPoolModel): a script, not a test. Every request is a prompt of token ids through
/v1/completions with ``return_token_ids``; what it must receive is ``scripted_pool.expected(prompt, n)``, whatever
the other requests did meanwhile and whatever rows, blocks and parks the loop chose.

    python -m models.experimental.hy4_preview.fused.serve.vllm_check_sched --base-url http://127.0.0.1:18780 \
        --admin-url http://127.0.0.1:18781

  1  a long prompt and its second turn: the store continues it on the prefill grid (usage's cached_tokens)
  2  eight prompts at once, then twelve (more requests than a pass has rows)
  3  forks: four prompts that share a stored conversation's first frames (the store copies them inside the pool)
  4  a crowd: six long answers, then six short ones on top (the park rule gives the short ones the rows: /stats
     parks), every text the model's
  5  a request with a stop token of vLLM's own (the loop is told a step later: /stats vllm.cancels)
  6  a stream the client leaves (an abort)
  7  what the server's drivers read on the admin port: /stats, POST /admin/policy, /admin/model?park_rows=
Exit status 0 when every request got exactly its tokens and every count is as expected.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time

import aiohttp

from models.experimental.hy4_preview.fused.serve.scripted_pool import LOW, SPAN, expected


MODEL = ["tencent/Hy4-preview"]  # (the served name: --model)


async def complete(session, base, prompt, n, **extra):
    body = {"model": MODEL[0], "prompt": prompt, "max_tokens": n, "temperature": 0.0,
            "ignore_eos": True, "return_token_ids": True, **extra}  # fmt: skip
    t0 = time.perf_counter()
    async with session.post(f"{base}/v1/completions", json=body) as resp:
        text = await resp.text()
        if resp.status != 200:
            return {"error": f"{resp.status}: {text[:300]}", "s": time.perf_counter() - t0}
        data = json.loads(text)
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    return {"tokens": choice.get("token_ids"), "s": time.perf_counter() - t0, "usage": usage, "finish": choice.get("finish_reason"),
            "stop_reason": choice.get("stop_reason"), "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}  # fmt: skip


async def stats(session, admin):
    async with session.get(f"{admin}/stats") as resp:
        return json.loads(await resp.text())


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18780")
    ap.add_argument("--admin-url", default="http://127.0.0.1:18781")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--long", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out")
    ap.add_argument("--model", default=MODEL[0], help="the served model name (serve_vllm.sh: the checkpoint's)")
    ap.add_argument(
        "--dfly2",
        action="store_true",
        help="the engine makes its drafts in the pass (the DFly2 form): the loop must have scheduled blocks wider "
        "than one row, drafts must have been accepted, and every text is still the model's own (exact verify)",
    )
    args = ap.parse_args()
    MODEL[0] = args.model
    rng = random.Random(args.seed)
    # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
    # bearer:disable python_lang_weak_random
    rand = lambda n: [LOW + rng.randrange(SPAN) for _ in range(n)]
    bad, lines = 0, []

    def note(ok, text):
        nonlocal bad
        bad += not ok
        lines.append(f"{'ok ' if ok else 'BAD'} {text}")
        print(lines[-1], flush=True)

    def check(name, prompt, got, n):
        ok = "error" not in got and got["tokens"] == expected(prompt, n)
        note(ok, f"{name}: {len(prompt)} prompt tokens, cached {got.get('cached')}, {got['s']:.2f} s"
             + ("" if ok else f" got {str(got.get('error') or got.get('tokens'))[:120]}"))  # fmt: skip

    n = args.tokens
    timeout = aiohttp.ClientTimeout(total=1800)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(force_close=True)) as session:
        base, admin = args.base_url, args.admin_url
        s0 = await stats(session, admin)
        grid = s0["prefill_grid"]
        note(
            s0["vllm"]["pending_probe"] is True,
            f"the loop has the engine's input probe; policy {s0['policy']}; queue {s0['queue']}; grid {grid}; blocks up to {s0['block_max']}; park {s0['park']}",
        )
        # 1
        long = rand(args.long)
        first = await complete(session, base, long, n)
        check("long prompt", long, first, n)
        turn2 = long + expected(long, n) + rand(3000)
        second = await complete(session, base, turn2, n)
        check("its second turn", turn2, second, n)
        note(
            second.get("cached") == len(long) // grid * grid,
            f"the second turn's cached tokens {second.get('cached')} = the stored prompt on the {grid} grid ({len(long) // grid * grid})",
        )
        # 2
        for users in (8, 12):
            prompts = [rand(5000 + 37 * k) for k in range(users)]
            got = await asyncio.gather(*(complete(session, base, p, n) for p in prompts))
            for k, (p, g) in enumerate(zip(prompts, got)):
                check(f"{users} at once, {k}", p, g, n)
        # 3
        forks = [long[:9000] + rand(1500 + 100 * k) for k in range(4)]
        got = await asyncio.gather(*(complete(session, base, p, 3 * n) for p in forks))
        for k, (p, g) in enumerate(zip(forks, got)):
            check(f"fork {k} of the long prompt's first frames", p, g, 3 * n)
        s1 = await stats(session, admin)
        note(
            s1["forks"] - s0["forks"] >= 3 and s1["continued"] - s0["continued"] >= 1,
            f"the store: continued {s1['continued']}, forks {s1['forks']}, new {s1['new']}",
        )
        # 4
        longs = [(rand(600 + 31 * k), 500 + 40 * k) for k in range(6)]
        shorts = [(rand(700 + 29 * k), m) for k, m in enumerate((64, 150, 90, 200, 256, 40))]
        tasks = [asyncio.create_task(complete(session, base, p, m)) for p, m in longs]
        await asyncio.sleep(1.5)
        tasks += [asyncio.create_task(complete(session, base, p, m)) for p, m in shorts]
        got = await asyncio.gather(*tasks)
        for k, ((p, m), g) in enumerate(zip(longs + shorts, got)):
            check(f"crowd {'long' if k < 6 else 'short'} {k} ({m} tokens)", p, g, m)
        s2 = await stats(session, admin)
        parks = s2["parks"] - s1["parks"]
        want_parks = s2["park"]["rows"] > 0 and s2["block_max"] > 1
        note(
            (parks > 0) == want_parks and s2["parked_now"] == 0,
            f"the park rule {s2['park']}: {parks} stretches without a row, {s2['park_changes'] - s1['park_changes']} set changes, parked now {s2['parked_now']}",
        )
        # 5
        p = rand(900)
        right = expected(p, 200)
        stop = right[70]
        cut = right.index(stop)
        got = await complete(session, base, p, 200, stop_token_ids=[stop])
        ok = (
            "error" not in got
            and got["tokens"][: cut + 1] == right[: cut + 1][: len(got["tokens"])]
            and len(got["tokens"]) in (cut, cut + 1)
            and got["finish"] == "stop"
        )
        note(
            ok,
            f"a stop token of vLLM's own at output token {cut}: {len(got.get('tokens') or [])} tokens, finish {got.get('finish')}, stop_reason {got.get('stop_reason')}",
        )
        await asyncio.sleep(0.5)
        s3 = await stats(session, admin)
        note(
            s3["vllm"]["cancels"] - s2["vllm"]["cancels"] == 1 and s3["rows_bound"] == 0,
            f"the loop was told: cancels {s3['vllm']['cancels']}, rows bound {s3['rows_bound']}",
        )
        # 6
        p = rand(800)
        body = {
            "model": MODEL[0],
            "prompt": p,
            "max_tokens": 4000,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
        }
        seen = 0
        async with session.post(f"{base}/v1/completions", json=body) as resp:
            async for line in resp.content:
                seen += line.startswith(b"data:")
                if seen >= 5:
                    break
        await asyncio.sleep(1.5)
        s4 = await stats(session, admin)
        note(
            s4["vllm"]["cancels"] - s3["vllm"]["cancels"] == 1 and s4["rows_bound"] == 0 and s4["vllm"]["live"] == 0,
            f"a stream the client left after {seen} chunks: cancels {s4['vllm']['cancels']}, rows bound {s4['rows_bound']}, live {s4['vllm']['live']}",
        )
        after = await complete(session, base, p, n)
        check("the same prompt after the abort", p, after, n)
        # 7
        async with session.post(f"{admin}/admin/policy?name=ratio&k=4&queue=fifo") as resp:
            asked = json.loads(await resp.text())
        async with session.post(f"{admin}/admin/model?park_rows=2&park_short=128&park_max_s=1") as resp:
            park = json.loads(await resp.text())
        await complete(session, base, rand(300), 4)
        s5 = await stats(session, admin)
        note(s5["policy"].startswith("ratio(1 prefill : 4 decode)") and s5["queue"] == "fifo" and s5["park"] == dict(rows=2, short=128, max_s=1.0),
             f"/admin/policy -> {asked}; /admin/model?park_rows -> {park}; in force: {s5['policy']}; {s5['queue']}; {s5['park']}")  # fmt: skip
        async with session.post(f"{admin}/admin/policy?name=guard&k=256&max_wait_s=7&queue=sjf") as resp:
            await resp.text()
        async with session.post(
            f"{admin}/admin/model?park_rows={s0['park']['rows']}&park_short={s0['park']['short']}&park_max_s={s0['park']['max_s']}"
        ) as resp:
            await resp.text()
        async with session.get(f"{admin}/health") as resp:
            note(resp.status == 200, f"/health on the admin port: {resp.status}")
        v = s5["vllm"]
        if args.dfly2:  # (the DFly2 form: blocks of more than one row were scheduled and some of their drafts accepted)
            wide = {int(k): c for k, c in s5["blocks_by_rows"].items() if int(k) > 1}
            took = sum(c * int(k.split(":")[1]) for k, c in s5.get("blocks_drafts_accepted", {}).items())
            note(
                s5.get("drafts_on_device") is True and s5.get("dfly2") is True and bool(wide) and took > 0,
                f"DFly2 blocks: drafts on the device {s5.get('drafts_on_device')}, the loop's cost terms "
                f"{s5.get('dfly2')}; blocks wider than one row {wide}; drafts accepted {took}; widest allowed "
                f"{s5['block_max']}",
            )
        note(v["errors"] == 0 and v["live"] == 0 and s5["cancelled"] == v["cancels"], f"vllm: {v}")
        print(f"decode passes {s5['decode_passes']}, prefill passes {s5['prefill_passes']} (longest run {s5.get('prefill_run_max')}), table writes {s5['table_writes']}, "
              f"blocks by rows {s5['blocks_by_rows']}, walk {s5.get('walk')}, walk_ahead {s5.get('walk_ahead')}")  # fmt: skip
        print(
            f"outside the class a step (vLLM and the plugin between two steps), ms: {v['outside_ms_a_step']}; inside beside the engine's calls: {v['inside_ms_a_step']} ms"
        )
        if args.out:
            with open(args.out, "w") as f:
                json.dump({"lines": lines, "stats": s5}, f, indent=1)
    print(f"{len(lines) - bad} of {len(lines)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
