#!/usr/bin/env python3
"""Chat traffic under the card serving setup (mistral reasoning + tool parsers => a grammar on every chat request) in
one sampling mode, then the adapter's sampling stats: every decode AND prefill step must be device-sampled.

  modes: temp0  temperature 0
         topk   temperature 0.7, top_k 20, top_p 0.95, seeded
         card   the card recipe temperature 1.0 / top_p 1.0 / min_p 0.005 sent explicitly, top_k unset: device-sampled
                through supports_device_min_p_unset_top_k; the stats must show these draws in minp_unbounded_draws
                (minp_bound_may_bite counts the draws where >= 32 tokens passed min_p, i.e. the bound could truncate)
         nominp   temperature 1.0 / top_p 1.0, top_k and min_p unset: must stay host-sampled (use --expect-host)
         card_k32  card recipe with top_k 32 in the request (no server default needed)
         default   no sampling fields: the server's defaults (serve with GEN_CONFIG=card recipe, DEVICE_TOP_K=32)
  requests: reasoning high / low / none-ish, a tool call, a tool-result turn, a streamed request, a long prompt
  (chunked prefill), run concurrently, twice; greedy runs must repeat exactly.

usage: card_sampling_check.py --url URL --model NAME --mode temp0 --stats STATS.json [--out out.json]
Exit 1 on an HTTP error, a greedy mismatch, or any host-sampled decode/prefill step in the stats delta.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]

MODES = {
    "temp0": {"temperature": 0},
    "topk": {"temperature": 0.7, "top_k": 20, "top_p": 0.95, "seed": 11},
    "card": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
    "card_k32": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 32},
    "nominp": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.0},  # min_p 0 explicit: overrides a server default
    "default": {},  # whatever the server defaults are (GEN_CONFIG = card recipe, DEVICE_TOP_K=32)
}


def requests(long_words):
    long_text = " ".join(f"word{i % 97}" for i in range(long_words))
    return [
        ("think_high", {"messages": [{"role": "user", "content": "Name three primary colors."}],
                        "reasoning_effort": "high", "max_tokens": 80}),
        ("think_low", {"messages": [{"role": "user", "content": "Repeat exactly: the quick brown fox"}],
                       "reasoning_effort": "low", "max_tokens": 80}),
        ("system", {"messages": [{"role": "system", "content": "Be brief."},
                                 {"role": "user", "content": "What is 17 times 23?"}], "max_tokens": 60}),
        ("tool_call", {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": TOOLS,
                       "tool_choice": "auto", "max_tokens": 80}),
        ("tool_result", {"messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "abcDEF123", "type": "function", "function": {
                "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "abcDEF123", "content": "{\"temp_c\": 18}"}],
            "tools": TOOLS, "max_tokens": 60}),
        ("stream", {"messages": [{"role": "user", "content": "Repeat exactly: streaming works fine"}],
                    "stream": True, "max_tokens": 60}),
        ("long_prompt", {"messages": [{"role": "user", "content": "Summarise: " + long_text}], "max_tokens": 40}),
    ]


async def one(session, url, model, name, body, sampling, timeout, max_tokens=None):
    body = {"model": model, **body, **sampling}
    if max_tokens:
        body["max_tokens"] = min(body.get("max_tokens", max_tokens), max_tokens)
    async with session.post(f"{url}/v1/chat/completions", json=body,
                            timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        if r.status != 200:
            raise RuntimeError(f"{name}: HTTP {r.status}: {(await r.text())[:400]}")
        if body.get("stream"):
            content, reasoning = "", ""
            async for line in r.content:
                line = line.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                d = json.loads(line[5:])
                if d.get("choices"):
                    delta = d["choices"][0].get("delta", {})
                    content += delta.get("content") or ""
                    reasoning += delta.get("reasoning") or delta.get("reasoning_content") or ""
            return {"content": content, "reasoning": reasoning}
        d = await r.json()
    m = d["choices"][0]["message"]
    return {"content": m.get("content"), "reasoning": m.get("reasoning") or m.get("reasoning_content"),
            "tool_calls": [(t["function"]["name"], t["function"]["arguments"]) for t in (m.get("tool_calls") or [])],
            "finish": d["choices"][0]["finish_reason"], "usage": d["usage"]["completion_tokens"]}


async def run_all(args, sampling):
    async with aiohttp.ClientSession() as s:
        reqs = requests(args.long_words)
        tasks = []
        for i, (name, body) in enumerate(reqs):
            async def delayed(i=i, name=name, body=body):
                await asyncio.sleep(0.2 * i)  # staggered arrivals: prefill while others decode
                return await one(s, args.url, args.model, name, body, sampling, args.timeout, args.max_tokens)
            tasks.append(delayed())
        res = await asyncio.gather(*tasks)
        return {name: r for (name, _), r in zip(reqs, res)}


def read_stats(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    ap.add_argument("--stats", required=True, help="adapter stats json (STUB_STATS_PATH / NEMOCHONK_STATS_PATH)")
    ap.add_argument("--out")
    ap.add_argument("--long-words", type=int, default=3000)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=None, help="cap every request's max_tokens (slow decode)")
    ap.add_argument("--allow-host", action="store_true", help="do not fail on host-sampled steps (probe runs)")
    ap.add_argument("--expect-host", action="store_true", help="every decode step must be host-sampled")
    args = ap.parse_args()
    sampling = MODES[args.mode]
    before = read_stats(args.stats)
    ok = True
    runs = []
    t0 = time.time()
    for _ in range(args.repeats):
        runs.append(asyncio.run(run_all(args, sampling)))
    time.sleep(1.0)
    after = read_stats(args.stats)
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in
             ("decode_steps", "host_sampled", "device_sampled", "device_grammar_steps", "prefill_sampled_steps",
              "prefill_host", "prefill_device", "prefill_device_grammar", "minp_unbounded_draws",
              "minp_bound_may_bite")}
    greedy = sampling.get("temperature") == 0 or ("seed" in sampling)
    same = all(r == runs[0] for r in runs[1:])
    for name, r in runs[0].items():
        print(f"[{args.mode}] {name}: {json.dumps(r)[:300]}")
    rec = dict(mode=args.mode, sampling=sampling, seconds=round(time.time() - t0, 1), stats_delta=delta,
               decode_host_share=delta["host_sampled"] / max(delta["decode_steps"], 1),
               prefill_host_share=delta["prefill_host"] / max(delta["prefill_sampled_steps"], 1),
               repeat_identical=same)
    print(json.dumps(rec))
    if greedy and not same:
        print("FAIL: greedy/seeded runs differ")
        ok = False
    if args.expect_host:
        if delta["decode_steps"] <= 0 or delta["device_sampled"] != 0:
            print("FAIL: expected every decode step on the host")
            ok = False
    elif args.mode == "card" and delta["minp_unbounded_draws"] <= 0:
        print("FAIL: card mode (unset top_k + min_p) but no watched device draws in the stats")
        ok = False
    if not args.allow_host and not args.expect_host and (delta["decode_steps"] <= 0 or delta["host_sampled"] != 0 or delta["prefill_host"] != 0):
        print("FAIL: host-sampled steps present (or no stats)")
        ok = False
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": rec, "outputs": runs[0]}, indent=1))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
