"""Minimal OpenAI-API client checks and timing for a running vLLM server (no vllm/ttnn import).

usage: python client_bench.py --url http://127.0.0.1:PORT --model NAME [--users 1,4,8] [--in-len 128] [--out-len 128]
Prints JSON lines: chat completion, streamed completion, 1-user 128/128 timing (warm), concurrent timing.
TTFT = request start -> first streamed token; decode tok/s/user = (n_out-1)/(t_last - t_first).
"""

import argparse
import asyncio
import json
import statistics
import time

import aiohttp
import requests


def chat(url, model):
    r = requests.post(
        f"{url}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Name the capital of France in one word."}],
            "max_tokens": 64,
            "temperature": 0,
        },
        timeout=600,
    )
    r.raise_for_status()
    j = r.json()
    return {"check": "chat", "content": j["choices"][0]["message"].get("content"), "usage": j.get("usage")}


async def stream_one(session, url, model, prompt_ids, out_len, temperature=0.0, top_k=None):
    body = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": out_len,
        "min_tokens": out_len,
        "ignore_eos": True,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_k is not None:
        body["top_k"] = top_k
    t0 = time.perf_counter()
    t_first = t_last = None
    n_chunks = 0
    usage = None
    text = []
    async with session.post(f"{url}/v1/completions", json=body) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            j = json.loads(data)
            if j.get("usage"):
                usage = j["usage"]
            if j.get("choices") and j["choices"][0].get("text"):
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                n_chunks += 1
                text.append(j["choices"][0]["text"])
    n_out = usage["completion_tokens"] if usage else n_chunks
    ttft = t_first - t0
    dec = (n_out - 1) / (t_last - t_first) if t_last and t_last > t_first else float("nan")
    return {
        "ttft_s": ttft,
        "decode_tok_s_user": dec,
        "n_out": n_out,
        "n_chunks": n_chunks,
        "e2e_s": t_last - t0,
        "text": "".join(text),
    }


async def run_concurrent(url, model, n_users, in_len, out_len, base_ids, temperature=0.0, top_k=None):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        # distinct prompts per user (rotate ids) so no prefix-cache sharing
        prompts = [base_ids[i:] + base_ids[:i] for i in range(n_users)]
        prompts = [p[:in_len] for p in prompts]
        t0 = time.perf_counter()
        res = await asyncio.gather(*[stream_one(s, url, model, p, out_len, temperature, top_k) for p in prompts])
        wall = time.perf_counter() - t0
    return res, wall


def summarize(tag, res, wall, n_users):
    return {
        "check": tag,
        "users": n_users,
        "ttft_s_mean": statistics.mean(r["ttft_s"] for r in res),
        "ttft_s_max": max(r["ttft_s"] for r in res),
        "decode_tok_s_user_mean": statistics.mean(r["decode_tok_s_user"] for r in res),
        "ms_per_token_mean": 1000 / statistics.mean(r["decode_tok_s_user"] for r in res),
        "total_out_tok_s": sum(r["n_out"] for r in res) / wall,
        "n_out": [r["n_out"] for r in res],
        "wall_s": wall,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--users", default="1,4,8,32")
    ap.add_argument("--in-len", type=int, default=128)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()

    print(json.dumps(chat(a.url, a.model)), flush=True)
    # token ids for the prompt: tokenize a text through the server, then tile to in_len
    tok = requests.post(
        f"{a.url}/tokenize", json={"model": a.model, "prompt": open(__file__).read()}, timeout=60
    ).json()
    ids = tok["tokens"]
    while len(ids) < 4 * a.in_len + 64:
        ids = ids + ids
    base = ids[: 2 * a.in_len]

    # streamed completion (text check)
    r, _ = asyncio.run(run_concurrent(a.url, a.model, 1, a.in_len, 32, base))
    print(
        json.dumps(
            {"check": "stream", "n_chunks": r[0]["n_chunks"], "n_out": r[0]["n_out"], "text": r[0]["text"][:200]}
        ),
        flush=True,
    )

    # 1-user 128/128 warm: one warm-up then reps
    asyncio.run(run_concurrent(a.url, a.model, 1, a.in_len, a.out_len, base))
    singles = []
    for k in range(a.reps):
        r, w = asyncio.run(run_concurrent(a.url, a.model, 1, a.in_len, a.out_len, base[k + 1 :] + base[: k + 1]))
        singles += r
    print(
        json.dumps(
            summarize(f"1user_{a.in_len}in_{a.out_len}out_greedy", singles, sum(x["e2e_s"] for x in singles), 1)
        ),
        flush=True,
    )
    # same with the sampled recipe (temperature 0.6, top_k 20) to confirm device sampling speed
    r, w = asyncio.run(run_concurrent(a.url, a.model, 1, a.in_len, a.out_len, base, temperature=0.6, top_k=20))
    print(json.dumps(summarize(f"1user_{a.in_len}in_{a.out_len}out_t0.6_topk20", r, w, 1)), flush=True)

    for n in [int(x) for x in a.users.split(",") if x and int(x) > 1]:
        r, w = asyncio.run(run_concurrent(a.url, a.model, n, a.in_len, a.out_len, ids))
        print(json.dumps(summarize(f"{n}users_{a.in_len}in_{a.out_len}out_greedy", r, w, n)), flush=True)


if __name__ == "__main__":
    main()
