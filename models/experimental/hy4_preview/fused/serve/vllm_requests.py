# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``engine_requests.py``'s requests against ``vllm serve`` (serve_vllm.sh): the same documents, questions and seeds
through /v1/chat/completions, so the figures stand next to the ones our own server gives. A script, not a test.

    python -m models.experimental.hy4_preview.fused.serve.vllm_requests --base-url http://127.0.0.1:18770 \
        [--long-tokens 20000] [--users 8] [--more 12] [--tokens 48] [--out result.json] [--stats stats.json]

What differs from engine_requests.py, and why:
- reasoning off is asked with ``chat_template_kwargs={"reasoning_effort": "no_think"}``: vLLM 0.33 validates the
  OpenAI field ``reasoning_effort`` against its own literals (none .. max) and refuses the template's "no_think".
- there is no /stats: ``--stats`` names the file the engine class writes its counters to (HY4_VLLM_STATS); the
  difference between the file before and after the requests is reported.
- ``--check-prompt``: the first request's prompt is also rendered and tokenized by OUR server's encoder
  (prompt.PromptEncoder) and compared with vLLM's /tokenize, token for token.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import aiohttp

from models.experimental.hy4_preview.fused.serve.engine_requests import chat, document, rate


def read_stats(path):
    if not path:
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def stats_delta(before, after):
    if not after:
        return None
    b = before or {"count": {}, "busy_s": {}}
    count = {k: v - b["count"].get(k, 0) for k, v in after["count"].items()}
    busy = {k: round(v - b["busy_s"].get(k, 0.0), 3) for k, v in after["busy_s"].items()}
    out = {"count": count, "busy_s": busy}
    if count.get("prefill_passes"):
        out["prefill_pass_ms"] = round(1e3 * busy["prefill"] / count["prefill_passes"], 2)
    if count.get("decode_passes"):
        out["decode_pass_ms"] = round(1e3 * busy["decode"] / count["decode_passes"], 2)
        out["rows_a_pass"] = round(count["rows_in_passes"] / count["decode_passes"], 2)
    if count.get("decode_steps"):
        out["decode_step_ms"] = round(1e3 * busy["decode_call"] / count["decode_steps"], 2)
    if count.get("tables"):
        out["table_write_ms"] = round(1e3 * busy["tables"] / count["tables"], 2)
    return out


async def main(args):
    report = {"args": vars(args)}
    say = lambda key, value: (report.__setitem__(key, value), print(f"HY4_REQ {key}: {value}", flush=True))
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    extra = {"chat_template_kwargs": {"reasoning_effort": args.reasoning_effort}} if args.reasoning_effort else {}
    if args.stats:
        await asyncio.sleep(1.5)  # (the class writes its counters at most once a second: let the last ones land)
    stats0 = read_stats(args.stats)
    # (a connection a request: uvicorn closes an idle keep-alive connection after 5 s, which a reuse can race)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(force_close=True)) as session:
        base = args.base_url.rstrip("/")
        async with session.get(f"{base}/v1/models") as resp:
            say("models", [m["id"] for m in (await resp.json())["data"]])
        records = max(args.long_tokens // 40, 30)
        text, codes = document(records, seed=3)
        k1, k2 = records // 3, records // 5
        ask = lambda k: f"What is the access code of record {k}? Answer with the code only."
        first = [{"role": "user", "content": f"{text}\n\n{ask(k1)}"}]
        if args.check_prompt:
            from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder

            body = {"model": "tencent/Hy4-preview", "messages": first, **extra}
            async with session.post(f"{base}/tokenize", json=dict(body, add_generation_prompt=True)) as resp:
                theirs = (await resp.json()).get("tokens")
            ours = [
                int(v)
                for v in PromptEncoder(args.check_prompt)
                .prepare(dict(body, reasoning_effort=args.reasoning_effort))
                .ids
            ]
            say("prompt_check", {"vllm": len(theirs or []), "ours": len(ours), "equal": theirs == ours})

        def result(r, code):
            return {
                "prompt_tokens": (r["usage"] or {}).get("prompt_tokens"), "wanted": code, "answer": r["text"][-300:],
                "correct": code in r["text"], "ttft_s": r["ttft_s"], "total_s": r["total_s"],
                "tokens": r["tokens"], "usage": r["usage"], "error": r["error"],
                "tokens_per_s_after_first": rate(r),
            }  # fmt: skip

        if args.long_tokens:
            r1 = await chat(session, base, first, args.answer_tokens, **extra)
            say("long_prompt", result(r1, codes[k1]))
            second = first + [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": ask(k2)}]
            r2 = await chat(session, base, second, args.answer_tokens, **extra)
            say("second_turn", result(r2, codes[k2]))

        async def burst(name, users, seed):
            prompts = []
            for u in range(users):
                doc, _ = document(max(args.user_tokens // 40, 30), seed=seed + u)
                prompts.append([{"role": "user", "content": f"{doc}\n\n{ask(7 + u)} Then describe the depot."}])
            t0 = time.perf_counter()
            rs = await asyncio.gather(*[chat(session, base, p, args.tokens, ignore_eos=True, **extra) for p in prompts])
            wall = time.perf_counter() - t0
            rates = [rate(r) for r in rs]
            good = [v for v in rates if v is not None]
            say(
                name,
                {
                    "users": users, "wall_s": round(wall, 2), "errors": [r["error"] for r in rs if r["error"]],
                    "prompt_tokens": [(r["usage"] or {}).get("prompt_tokens") for r in rs],
                    "tokens": [r["tokens"] for r in rs],
                    "ttft_s": [None if r["ttft_s"] is None else round(r["ttft_s"], 2) for r in rs],
                    "tokens_per_s_per_user": [None if v is None else round(v, 2) for v in rates],
                    "per_user_mean": round(sum(good) / len(good), 2) if good else None,
                    "total_tokens_per_s": round(sum(r["tokens"] for r in rs) / wall, 2),
                    "texts": [r["text"][:60] for r in rs][:2],
                },
            )  # fmt: skip
            return prompts[0], rs[0]["text"]

        first_burst = None
        if args.users:
            first_burst = await burst("users_at_once", args.users, seed=100)
        if args.more:
            await burst("more_than_rows", args.more, seed=200)
        if args.again:
            # greedy text is a function of the prompt alone: the long prompt once more (now its full frames are a
            # prefix-cache hit and only the rest is prefilled) and the first burst's first user ALONE must give
            # what they gave before (fresh from position 0; among seven other rows)
            same = {}
            if args.long_tokens:
                r3 = await chat(session, base, first, args.answer_tokens, **extra)
                same["long_prompt_again"] = {
                    "equal": r3["text"] == r1["text"], "cached_tokens": ((r3["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                    "ttft_s": r3["ttft_s"], "error": r3["error"],
                }  # fmt: skip
            if first_burst:
                prompt, before = first_burst
                r4 = await chat(session, base, prompt, args.tokens, ignore_eos=True, **extra)
                same["burst_user_alone"] = {
                    "equal": r4["text"] == before, "tokens_per_s_after_first": rate(r4), "ttft_s": r4["ttft_s"],
                    "cached_tokens": ((r4["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens"), "error": r4["error"],
                }  # fmt: skip
            say("again", same)
        if args.steady:
            # every user already prefilled (the bursts above cached these prompts' full frames or the prompts are
            # short): a long generation of all users at once, the decode loop alone
            prompts = [
                [{"role": "user", "content": f"Count upwards from {100 * (u + 1)}, one number a line."}]
                for u in range(args.users or 8)
            ]
            t0 = time.perf_counter()
            rs = await asyncio.gather(*[chat(session, base, p, args.steady, ignore_eos=True, **extra) for p in prompts])
            wall = time.perf_counter() - t0
            rates = [rate(r) for r in rs]
            good = [v for v in rates if v is not None]
            say(
                "steady_decode",
                {
                    "users": len(prompts), "tokens_each": args.steady, "wall_s": round(wall, 2),
                    "errors": [r["error"] for r in rs if r["error"]],
                    "tokens_per_s_per_user": [None if v is None else round(v, 2) for v in rates],
                    "per_user_mean": round(sum(good) / len(good), 2) if good else None,
                    "total_tokens_per_s": round(sum(r["tokens"] for r in rs) / wall, 2),
                    "text": rs[0]["text"][:80],
                },
            )  # fmt: skip
        await asyncio.sleep(1.5)  # (the class writes its counters at most once a second)
        say("stats", stats_delta(stats0, read_stats(args.stats)))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:18770")
    ap.add_argument(
        "--long-tokens", type=int, default=20000, help="about this many tokens in the long prompt (0: skip)"
    )
    ap.add_argument("--answer-tokens", type=int, default=48)
    ap.add_argument("--users", type=int, default=8)
    ap.add_argument("--more", type=int, default=12)
    ap.add_argument("--user-tokens", type=int, default=5000, help="about this many prompt tokens per concurrent user")
    ap.add_argument("--tokens", type=int, default=48, help="output tokens of a concurrent user (ignore_eos)")
    ap.add_argument("--steady", type=int, default=0, help="then: this many tokens for each user at once, short prompts")
    ap.add_argument("--again", action="store_true", help="the long prompt and one burst user once more: the same text?")
    ap.add_argument("--reasoning-effort", default="no_think")
    ap.add_argument(
        "--check-prompt", default="", help="the checkpoint directory: compare the prompt's tokens with our encoder's"
    )
    ap.add_argument("--stats", default="", help="the engine class's counter file (HY4_VLLM_STATS)")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--out")
    asyncio.run(main(ap.parse_args()))
