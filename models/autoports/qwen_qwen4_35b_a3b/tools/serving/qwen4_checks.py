"""Served-API checks for Qwen4 (no vllm/ttnn import): models, chat + reasoning split, streamed completion with timing,
one tool call (qwen3_coder parser), greedy text on a few prompts, prefix-cache reuse, one sampled request.

usage: python qwen4_checks.py --url http://127.0.0.1:PORT --model NAME [--quick]
"""

import argparse
import json
import time

import requests


def post(url, path, body, timeout=1800):
    t = time.time()
    r = requests.post(f"{url}{path}", json=body, timeout=timeout)
    dt = time.time() - t
    if r.status_code != 200:
        return {"http": r.status_code, "body": r.text[:800]}, dt
    return r.json(), dt


def out(d):
    print(json.dumps(d, ensure_ascii=False), flush=True)


def stream(url, model, prompt, n, **kw):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": n,
        "temperature": 0,
        "stream": True,
        "ignore_eos": True,
        **kw,
    }
    t0 = time.time()
    times, text = [], ""
    with requests.post(f"{url}/v1/completions", json=body, stream=True, timeout=1800) as r:
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            j = json.loads(line[6:])
            if j.get("choices"):
                text += j["choices"][0].get("text", "")
                times.append(time.time() - t0)
    ttft = times[0] if times else None
    tpot = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else None
    return text, len(times), ttft, tpot


def stream_ids(url, model, ids, n):
    """Streamed greedy completion from token ids, ignore_eos; per-chunk arrival times and token counts (usage)."""
    body = {
        "model": model,
        "prompt": ids,
        "max_tokens": n,
        "temperature": 0,
        "stream": True,
        "ignore_eos": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    t0 = time.time()
    pts, usage = [], None
    with requests.post(f"{url}/v1/completions", json=body, stream=True, timeout=3600) as r:
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            j = json.loads(line[6:])
            if j.get("usage"):
                usage = j["usage"]
            if j.get("choices"):
                pts.append((time.time() - t0, (j.get("usage") or {}).get("completion_tokens")))
    ttft = pts[0][0]
    ntok = usage["completion_tokens"] if usage else len(pts)
    tpot = (pts[-1][0] - ttft) / (ntok - 1) if ntok > 1 else None
    return dict(
        t_send=round(t0, 4),  # wall clock (matches the adapter's QWEN4_LOG_PREFILL stamps: same host)
        ttft_s=round(ttft, 4),
        ms_per_token=round(1e3 * tpot, 3) if tpot else None,
        tokens=ntok,
        chunks=len(pts),
        prompt_tokens=usage.get("prompt_tokens") if usage else None,
        cached=((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
    )


def speed(U, M, lens):
    """128 in / 128 out, 1 user, warm (random prompt ids each run: no prefix hit), then cold TTFT at long prompts."""
    import random

    rng = random.Random(1)
    ids = lambda n: [rng.randrange(1000, 150000) for _ in range(n)]  # noqa: E731
    stream_ids(U, M, ids(128), 16)  # warm-up
    runs = [stream_ids(U, M, ids(128), 128) for _ in range(3)]
    ttft = sum(r["ttft_s"] for r in runs) / len(runs)
    tpot = sum(r["ms_per_token"] for r in runs) / len(runs)
    out(
        {
            "check": "speed_128_128",
            "runs": runs,
            "mean_ttft_s": round(ttft, 4),
            "mean_ms_per_token": round(tpot, 3),
            "tok_s_per_user": round(1e3 / tpot, 2),
        }
    )
    for n in lens:
        out({"check": f"ttft_cold_{n}", **stream_ids(U, M, ids(n), 2)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--speed", default=None, help="comma list of cold TTFT lengths: run the speed checks first")
    ap.add_argument("--speed-only", action="store_true")
    a = ap.parse_args()
    U, M = a.url, a.model
    if a.speed is not None:
        speed(U, M, [int(x) for x in a.speed.split(",") if x])
        if a.speed_only:
            return

    out({"check": "models", "data": requests.get(f"{U}/v1/models", timeout=30).json()})

    # streamed completion: TTFT and ms/token (1 user, greedy)
    for plen, n in ((16, 32), (128, 32)):
        prompt = (
            "The history of the city of Rome begins"
            if plen == 16
            else ("Write a detailed history of the Roman Republic. " * 13)
        )
        text, chunks, ttft, tpot = stream(U, M, prompt, n)
        out(
            {
                "check": "stream",
                "prompt_words": len(prompt.split()),
                "chunks": chunks,
                "ttft_s": ttft,
                "ms_per_token": None if tpot is None else 1e3 * tpot,
                "text": text[:200],
            }
        )

    # greedy text on a few prompts (raw completions)
    for p in ("The capital of France is", "def fibonacci(n):\n", "Water boils at a temperature of"):
        j, dt = post(U, "/v1/completions", {"model": M, "prompt": p, "max_tokens": 32, "temperature": 0})
        out(
            {
                "check": "greedy",
                "prompt": p,
                "text": j.get("choices", [{}])[0].get("text") if "choices" in j else j,
                "s": round(dt, 1),
            }
        )

    # chat + reasoning split (low effort to bound the thinking length)
    j, dt = post(
        U,
        "/v1/chat/completions",
        {
            "model": M,
            "max_tokens": 400 if not a.quick else 200,
            "temperature": 0,
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [{"role": "user", "content": "What is 17*3? Answer with the number."}],
        },
    )
    m = j.get("choices", [{}])[0].get("message", {}) if "choices" in j else j
    out(
        {
            "check": "chat_reasoning",
            "reasoning": (m.get("reasoning") or m.get("reasoning_content") or "")[:300],
            "content": (m.get("content") or "")[:300],
            "finish": j.get("choices", [{}])[0].get("finish_reason") if "choices" in j else None,
            "usage": j.get("usage"),
            "s": round(dt, 1),
        }
    )

    # one tool call
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }
    ]
    j, dt = post(
        U,
        "/v1/chat/completions",
        {
            "model": M,
            "max_tokens": 400 if not a.quick else 250,
            "temperature": 0,
            "tools": tools,
            "tool_choice": "auto",
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}],
        },
    )
    c = j.get("choices", [{}])[0] if "choices" in j else {}
    msg = c.get("message", {}) if c else j
    out(
        {
            "check": "tool_call",
            "tool_calls": msg.get("tool_calls"),
            "content": (msg.get("content") or "")[:200],
            "reasoning": (msg.get("reasoning") or msg.get("reasoning_content") or "")[:200],
            "finish": c.get("finish_reason"),
            "s": round(dt, 1),
        }
    )

    # prefix-cache reuse: the same ~700-token prompt twice (second must report cached tokens, same greedy text)
    long_prompt = " ".join(f"Item {i}: the quick brown fox jumps over the lazy dog." for i in range(60))
    res = []
    for _ in range(2):
        j, dt = post(U, "/v1/completions", {"model": M, "prompt": long_prompt, "max_tokens": 8, "temperature": 0})
        u = j.get("usage", {}) or {}
        res.append(
            {
                "text": j.get("choices", [{}])[0].get("text") if "choices" in j else j,
                "prompt_tokens": u.get("prompt_tokens"),
                "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "s": round(dt, 2),
            }
        )
    out({"check": "prefix_cache", "runs": res, "same_text": res[0]["text"] == res[1]["text"]})

    # concurrency: 4 users, staggered starts, different prompts (exercises batched decode rows and slot remaps);
    # each user's greedy text must equal its solo greedy text
    import threading

    prompts = ["The three primary colors are", "In 1969, Neil Armstrong", "A prime number is", "The largest ocean is"]
    solo = {}
    for p in prompts:
        j, _ = post(U, "/v1/completions", {"model": M, "prompt": p, "max_tokens": 16, "temperature": 0})
        solo[p] = j.get("choices", [{}])[0].get("text") if "choices" in j else j
    conc = {}

    def run(p, delay):
        time.sleep(delay)
        j, dt = post(U, "/v1/completions", {"model": M, "prompt": p, "max_tokens": 16, "temperature": 0})
        conc[p] = (j.get("choices", [{}])[0].get("text") if "choices" in j else j, round(dt, 1))

    t0 = time.time()
    th = [threading.Thread(target=run, args=(p, 1.5 * i)) for i, p in enumerate(prompts)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    out(
        {
            "check": "concurrent_4",
            "wall_s": round(time.time() - t0, 1),
            "same_as_solo": {p: conc[p][0] == solo[p] for p in prompts},
            "texts": {p: conc[p] for p in prompts},
            "solo": solo,
        }
    )

    # sampled request with the card recipe (temperature 1, top_p 0.95, top_k 20 from generation_config)
    j, dt = post(U, "/v1/completions", {"model": M, "prompt": "Once upon a time", "max_tokens": 24, "seed": 1234})
    out(
        {
            "check": "sampled_card_recipe",
            "text": j.get("choices", [{}])[0].get("text") if "choices" in j else j,
            "s": round(dt, 1),
        }
    )


if __name__ == "__main__":
    main()
