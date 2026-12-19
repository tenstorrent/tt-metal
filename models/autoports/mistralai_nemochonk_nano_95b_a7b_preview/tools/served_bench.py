#!/usr/bin/env python3
"""Served speed benchmark against a running vLLM server (OpenAI /v1/completions, streaming).

Prompts are exact-length token-id lists (no tokenizer needed, no accidental prefix-cache hits: every request
gets its own random ids unless --shared-prefix is given). Decode is greedy with ignore_eos (NOT min_tokens: it is a host-only logits processor and would move every step to the host sampler) so every request
produces exactly --out tokens.

  # the 128-in/128-out, 1-user point (warm, mean over --repeats)
  served_bench.py --url http://127.0.0.1:8000 --model NAME point128
  # sweep: batch sizes x prompt lengths
  served_bench.py --url ... --model NAME sweep --batch 1,4,16 --prompt 128,4096 --out 128
  # long-prompt cold TTFT
  served_bench.py --url ... --model NAME sweep --batch 1 --prompt 2048,8192,32768 --out 8

Definitions: TTFT = request send to first streamed token. tokens/s per user = 1000 / mean ms per token after the
first (inter-chunk gaps; one chunk = one token, checked against usage). Total tokens/s = output tokens of the
batch / (last token time - first request send) for a wave of `batch` simultaneous requests.
It also scrapes /metrics before/after for preemptions and prefix-cache hits.
"""
import argparse
import os
import asyncio
import json
import random
import re
import statistics
import time

import aiohttp


def rand_ids(n, rng, lo=2000, hi=60000):
    return [rng.randint(lo, hi) for _ in range(n)]


async def one_request(session, url, model, prompt_ids, out_tokens, extra=None):
    body = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": out_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body.update(extra or {})
    t0 = time.perf_counter()
    stamps = []
    usage = None
    async with session.post(f"{url}/v1/completions", json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {await resp.text()}")
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch and (ch[0].get("text") or ch[0].get("token_ids")):
                stamps.append(time.perf_counter())
    return t0, stamps, usage


def scrape(metrics_text):
    out = {}
    for name in ("vllm:num_preemptions_total", "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total"):
        m = re.findall(rf"^{re.escape(name)}(?:{{[^}}]*}})?\s+([0-9.e+]+)", metrics_text, re.M)
        out[name] = sum(float(x) for x in m) if m else None
    return out


async def get_metrics(session, url):
    try:
        async with session.get(f"{url}/metrics") as r:
            return scrape(await r.text())
    except Exception:
        return {}


ROWS_OUT = None  # --rows-out file
WAVE_LABEL = ""


async def wave(session, url, model, batch, prompt_len, out_tokens, rng, shared_prefix=0):
    prefix = rand_ids(shared_prefix, rng)
    prompts = [prefix + rand_ids(prompt_len - shared_prefix, rng) for _ in range(batch)]
    t_start = time.perf_counter()
    res = await asyncio.gather(*[one_request(session, url, model, p, out_tokens) for p in prompts])
    rows = []
    for t0, stamps, usage in res:
        n = len(stamps)
        ttft = stamps[0] - t0
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        rows.append(
            dict(
                ttft_ms=ttft * 1e3,
                n_chunks=n,
                completion_tokens=(usage or {}).get("completion_tokens"),
                ms_per_token=(statistics.mean(gaps) * 1e3 if gaps else None),
                p95_gap_ms=(sorted(gaps)[int(0.95 * (len(gaps) - 1))] * 1e3 if gaps else None),
                cached=((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
            )
        )
    wall = max(s[-1] for _, s, _ in res) - t_start
    toks = sum((u or {}).get("completion_tokens") or len(s) for _, s, u in res)
    if ROWS_OUT is not None:  # per-request stamps (perf_counter, the clock of tt/step_log.py) for served_timeline.py
        for t0, stamps, usage in res:
            ROWS_OUT.write(json.dumps(dict(label=WAVE_LABEL, batch=batch, prompt=prompt_len, out=out_tokens,
                                           t_start=t_start, t0=t0, stamps=stamps, usage=usage)) + "\n")
        ROWS_OUT.flush()
    return rows, toks / wall, wall


def summarize(rows, total_tps, batch, plen, out):
    mpt = [r["ms_per_token"] for r in rows if r["ms_per_token"]]
    ttft = [r["ttft_ms"] for r in rows]
    return dict(
        batch=batch,
        prompt=plen,
        out=out,
        ttft_ms_mean=statistics.mean(ttft),
        ttft_ms_max=max(ttft),
        ms_per_token_mean=statistics.mean(mpt) if mpt else None,
        tokens_per_s_per_user=(1000 / statistics.mean(mpt)) if mpt else None,
        total_tokens_per_s=total_tps,
        chunks_ne_tokens=sum(1 for r in rows if r["completion_tokens"] and r["n_chunks"] != r["completion_tokens"]),
    )


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--json-out")
    ap.add_argument("--rows-out", help="jsonl: per-request stamps of every wave (served_timeline.py)")
    ap.add_argument("--profile-flag", help="after each grid point's repeats, one more wave with this file present "
                    "(NEMOCHONK_CPROFILE=<path> profiles while <path>.on exists); not in the summary")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("point128")
    p1.add_argument("--repeats", type=int, default=5)
    p1.add_argument("--warmup", type=int, default=2)
    p2 = sub.add_parser("sweep")
    p2.add_argument("--batch", default="1")
    p2.add_argument("--prompt", default="128")
    p2.add_argument("--out", type=int, default=128)
    p2.add_argument("--repeats", type=int, default=2)
    p2.add_argument("--warmup", type=int, default=1)
    p2.add_argument("--shared-prefix", type=int, default=0)
    args = ap.parse_args()
    global ROWS_OUT, WAVE_LABEL
    if args.rows_out:
        ROWS_OUT = open(args.rows_out, "a")
    rng = random.Random(args.seed)
    to = aiohttp.ClientTimeout(total=3600)
    results = []
    async with aiohttp.ClientSession(timeout=to) as s:
        m0 = await get_metrics(s, args.url)
        if args.cmd == "point128":
            grid = [(1, 128, 128)]
        else:
            grid = [
                (int(b), int(p), args.out) for b in args.batch.split(",") for p in args.prompt.split(",")
            ]
        for batch, plen, out in grid:
            WAVE_LABEL = "warmup"
            for _ in range(args.warmup):
                await wave(s, args.url, args.model, batch, plen, min(out, 16), rng)
            agg_rows, tps, walls = [], [], []
            for i in range(args.repeats):
                WAVE_LABEL = f"repeat{i}"
                rows, t, w = await wave(
                    s, args.url, args.model, batch, plen, out, rng, getattr(args, "shared_prefix", 0)
                )
                agg_rows += rows
                tps.append(t)
                walls.append(w)
            if args.profile_flag:
                WAVE_LABEL = "profiled"
                open(args.profile_flag + ".on", "w").close()
                try:
                    await wave(s, args.url, args.model, batch, plen, out, rng, getattr(args, "shared_prefix", 0))
                finally:
                    os.remove(args.profile_flag + ".on")
                WAVE_LABEL = "after_profile"  # a decode_forward with the flag gone dumps the profile
                await one_request(s, args.url, args.model, rand_ids(16, rng), 4)
            r = summarize(agg_rows, statistics.mean(tps), batch, plen, out)
            results.append(r)
            print(json.dumps(r), flush=True)
        m1 = await get_metrics(s, args.url)
    delta = {k: (m1.get(k) - m0.get(k)) if m0.get(k) is not None and m1.get(k) is not None else None for k in m1}
    print("metrics_delta", json.dumps(delta))
    print(f"{'batch':>5} {'prompt':>7} {'out':>4} {'TTFT ms':>9} {'ms/tok':>8} {'tok/s/user':>11} {'total tok/s':>12}")
    for r in results:
        print(
            f"{r['batch']:>5} {r['prompt']:>7} {r['out']:>4} {r['ttft_ms_mean']:>9.1f} "
            f"{(r['ms_per_token_mean'] or 0):>8.2f} {(r['tokens_per_s_per_user'] or 0):>11.2f} {r['total_tokens_per_s']:>12.1f}"
        )
    if args.json_out:
        json.dump(dict(args=vars(args), results=results, metrics_delta=delta), open(args.json_out, "w"), indent=1)


if __name__ == "__main__":
    asyncio.run(main())
