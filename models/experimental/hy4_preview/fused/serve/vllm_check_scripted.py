# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The engine class (generator_vllm_engine.py) under a running ``vllm serve`` whose model is the stand-in
``scripted_pool.ScriptedPoolModel`` (serve_vllm.sh with HY4_VLLM_MOCK=1 and HY4_VLLM_MODEL=...scripted_pool:
ScriptedPoolModel.on_mesh): a script, not a test. Every request is a prompt of token ids through /v1/completions
with ``return_token_ids``; what it must receive is ``scripted_pool.expected(prompt, n)``, whatever the other
requests did meanwhile.

    python -m models.experimental.hy4_preview.fused.serve.vllm_check_scripted --base-url http://127.0.0.1:18770

  1  a long prompt (five passes, three frames) and its second turn (two full frames are a prefix-cache hit)
  2  eight prompts at once, then twelve (more than a pass has rows)
  3  four prompts at once that share their first frame with a stored conversation and differ after it (the shared
     frame is in the page tables of rows with different frame lists: the class runs those rows in separate passes)
  4  the same conversation again after everything else (whatever vLLM evicted is prefilled again)
  5  a sampled request (temperature 0.8): tokens from the class's logits
Exit status 0 when every greedy request got exactly its tokens.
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


async def complete(session, base, prompt, n, **extra):
    body = {"model": "tencent/Hy4-preview", "prompt": prompt, "max_tokens": n, "temperature": 0.0,
            "ignore_eos": True, "return_token_ids": True, **extra}  # fmt: skip
    t0 = time.perf_counter()
    async with session.post(f"{base}/v1/completions", json=body) as resp:
        text = await resp.text()
        if resp.status != 200:
            return {"error": f"{resp.status}: {text[:300]}", "s": time.perf_counter() - t0}
        data = json.loads(text)
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    return {"tokens": choice.get("token_ids"), "s": time.perf_counter() - t0, "usage": usage,
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}  # fmt: skip


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18770")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--long", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
    # bearer:disable python_lang_weak_random
    rand = lambda n: [LOW + rng.randrange(SPAN) for _ in range(n)]
    bad, lines = 0, []

    def check(name, prompt, got, n):
        nonlocal bad
        ok = "error" not in got and got["tokens"] == expected(prompt, n)
        bad += not ok
        lines.append(f"{'ok ' if ok else 'BAD'} {name}: {len(prompt)} prompt tokens, cached {got.get('cached')}, {got['s']:.2f} s"
                     + ("" if ok else f" got {str(got.get('error') or got.get('tokens'))[:120]}"))  # fmt: skip
        print(lines[-1], flush=True)

    n = args.tokens
    timeout = aiohttp.ClientTimeout(total=1800)
    # (a connection a request: uvicorn closes an idle keep-alive connection after 5 s, which a reuse can race)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(force_close=True)) as session:
        base = args.base_url
        # 1
        long = rand(args.long)
        first = await complete(session, base, long, n)
        check("long prompt", long, first, n)
        turn2 = long + expected(long, n) + rand(3000)
        second = await complete(session, base, turn2, n)
        check("its second turn", turn2, second, n)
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
            check(f"4 forks of the long prompt's first frame, {k}", p, g, 3 * n)
        # 4
        third = turn2 + expected(turn2, n)
        third_prompt = third + rand(700)
        got3 = await complete(session, base, third_prompt, n)
        check("the third turn, after the others", third_prompt, got3, n)
        # 5
        sampled = await complete(session, base, rand(300), n, temperature=0.8)
        print(f"sampled request: {sampled.get('error') or sampled['tokens'][:8]}", flush=True)
    print(f"{len(lines) - bad} of {len(lines)} greedy requests got exactly their tokens")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
