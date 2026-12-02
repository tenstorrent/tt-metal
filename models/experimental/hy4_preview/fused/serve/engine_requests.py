# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Requests through the OpenAI interface of a running server (server.py, any engine): a script, not a test.

    python -m models.experimental.hy4_preview.fused.serve.engine_requests --base-url http://127.0.0.1:18760 \
        [--long-tokens 20000] [--users 8] [--more 12] [--tokens 48] [--out result.json]

  1  a LONG prompt with a checkable answer: a document of numbered records (about --long-tokens tokens; the record
     to find sits in its first third), "What is the access code of record <k>?"; the answer must hold the code
  2  a SECOND TURN of that conversation (the first answer and another record): the store continues it (the usage's
     cached_tokens say how much of the prompt was not prefilled again)
  3  --users conversations at once (streams): each user's tokens per second after its first token, time to first
     token
  4  --more conversations at once: more than the engine has rows
Then /stats. Every line of the report is also in the JSON written to --out.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import aiohttp

WORDS = (
    "amber birch cobalt delta ember fjord garnet harbor indigo juniper kelp lantern meadow nectar onyx pewter quartz "
    "russet saffron tundra umber violet willow xenon yarrow zephyr"
).split()


def document(records: int, seed: int):
    """Numbered records, each with an access code of two words and a number: (text, {record: code})."""
    rng = random.Random(seed)
    codes, lines = {}, []
    for k in range(1, records + 1):
        # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
        # bearer:disable python_lang_weak_random
        code = f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randrange(1000, 9999)}"
        codes[k] = code
        lines.append(
            # bearer:disable python_lang_weak_random
            f"Record {k}: the depot at grid {rng.randrange(10, 99)}-{rng.randrange(10, 99)} holds "
            # bearer:disable python_lang_weak_random
            f"{rng.randrange(2, 900)} crates of {rng.choice(WORDS)} parts; its access code is {code}; inspected by "
            # bearer:disable python_lang_weak_random
            f"team {rng.choice(WORDS)} in week {rng.randrange(1, 53)}."
        )
    return "\n".join(lines), codes


async def chat(session, base, messages, max_tokens, stream=True, **extra):
    """One completion. Returns {"text", "ttft_s", "total_s", "tokens", "usage", "error"}."""
    body = {"model": "tencent/Hy4-preview", "messages": messages, "max_tokens": max_tokens, "stream": stream, **extra}
    if stream:
        body["stream_options"] = {"include_usage": True}
    t0 = time.perf_counter()
    out = {"text": "", "ttft_s": None, "total_s": None, "tokens": 0, "usage": None, "error": None, "stamps": []}
    try:
        async with session.post(f"{base}/v1/chat/completions", json=body) as resp:
            if resp.status != 200:
                out["error"] = f"{resp.status}: {(await resp.text())[:300]}"
                return out
            if not stream:
                data = await resp.json()
                out.update(text=data["choices"][0]["message"]["content"], usage=data.get("usage"))
                out["tokens"] = (data.get("usage") or {}).get("completion_tokens", 0)
            else:
                async for raw in resp.content:
                    line = raw.decode().strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    if chunk.get("usage"):
                        out["usage"] = chunk["usage"]
                    for choice in chunk.get("choices", []):
                        piece = choice.get("delta", {}).get("content")
                        if piece is not None and "role" not in choice.get("delta", {}):
                            now = time.perf_counter() - t0
                            if out["ttft_s"] is None:
                                out["ttft_s"] = now
                            out["stamps"].append(now)
                            out["text"] += piece
                out["tokens"] = (out["usage"] or {}).get("completion_tokens", len(out["stamps"]))
    except Exception as e:  # a cut stream is how the server reports an error after the first token
        out["error"] = f"{type(e).__name__}: {e}"
    out["total_s"] = time.perf_counter() - t0
    return out


def rate(r):
    """Tokens per second after the first token (the client's per-user figure)."""
    if r["error"] or r["ttft_s"] is None or r["tokens"] < 2 or r["total_s"] <= r["ttft_s"]:
        return None
    return (r["tokens"] - 1) / (r["total_s"] - r["ttft_s"])


async def main(args):
    report = {"args": vars(args)}
    say = lambda key, value: (report.__setitem__(key, value), print(f"HY4_REQ {key}: {value}", flush=True))
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
    async with aiohttp.ClientSession(timeout=timeout) as session:
        base = args.base_url.rstrip("/")
        async with session.get(f"{base}/v1/models") as resp:
            say("models", await resp.json())
        # 1. the long prompt (about 40 tokens a record)
        records = max(args.long_tokens // 40, 30)
        text, codes = document(records, seed=3)
        k1, k2 = records // 3, records // 5
        ask = lambda k: f"What is the access code of record {k}? Answer with the code only."
        first = [{"role": "user", "content": f"{text}\n\n{ask(k1)}"}]
        r1 = await chat(session, base, first, args.answer_tokens, **extra)
        say(
            "long_prompt",
            {
                "prompt_tokens": (r1["usage"] or {}).get("prompt_tokens"), "wanted": codes[k1], "answer": r1["text"][-300:],
                "correct": codes[k1] in r1["text"], "ttft_s": r1["ttft_s"], "total_s": r1["total_s"],
                "tokens": r1["tokens"], "usage": r1["usage"], "error": r1["error"],
            },
        )  # fmt: skip
        # 2. the second turn
        second = first + [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": ask(k2)}]
        r2 = await chat(session, base, second, args.answer_tokens, **extra)
        say(
            "second_turn",
            {
                "prompt_tokens": (r2["usage"] or {}).get("prompt_tokens"), "wanted": codes[k2], "answer": r2["text"][-300:],
                "correct": codes[k2] in r2["text"], "ttft_s": r2["ttft_s"], "total_s": r2["total_s"],
                "tokens": r2["tokens"], "usage": r2["usage"], "error": r2["error"],
            },
        )  # fmt: skip

        # 3 and 4. conversations at once
        async def burst(name, users, seed):
            prompts = []
            for u in range(users):
                doc, cds = document(max(args.user_tokens // 40, 30), seed=seed + u)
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
                },
            )  # fmt: skip

        if args.users:
            await burst("users_at_once", args.users, seed=100)
        if args.more:
            await burst("more_than_rows", args.more, seed=200)
        async with session.get(f"{base}/stats") as resp:
            stats = await resp.json()
        keep = (
            "done", "tokens", "prompt_tokens", "prefill_tokens", "prefill_passes", "decode_passes", "rows_served",
            "table_writes", "forks", "new", "continued", "after_eviction", "kv_waits", "rebinds", "engine_s",
            "engine_count", "frames_copied", "kv_used_tokens", "kv_capacity_tokens", "store", "wall_s", "loop_s",
        )  # fmt: skip
        say("stats", {k: stats.get(k) for k in keep})
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:18760")
    ap.add_argument("--long-tokens", type=int, default=20000, help="about this many tokens in the long prompt")
    ap.add_argument("--answer-tokens", type=int, default=48)
    ap.add_argument("--users", type=int, default=8)
    ap.add_argument("--more", type=int, default=12)
    ap.add_argument("--user-tokens", type=int, default=5000, help="about this many prompt tokens per concurrent user")
    ap.add_argument("--tokens", type=int, default=48, help="output tokens of a concurrent user (ignore_eos)")
    ap.add_argument("--reasoning-effort", default="no_think")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--out")
    asyncio.run(main(ap.parse_args()))
