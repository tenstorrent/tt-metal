#!/usr/bin/env python3
"""Served speed benchmark (served-speed skill). Talks to a running vLLM OpenAI server (stdlib only).

Point 1 (always): 128 in / 128 out, 1 user, warm: mean TTFT, tokens/s per user = 1000 / mean ms per token after
the first, total. Then configurable (batch, prompt_len) points. Prompts are random-token text built from the
served tokenizer vocabulary via /tokenize-free construction: we send `prompt` as a list of token ids to
/v1/completions so lengths are exact. 'cold' points add a unique random prefix so prefix caching cannot hit.
Reads /metrics before/after: host-sampled share (plugin has no counter: see NOTE), preemptions, prefix hit rate.

Usage:
  bench_served.py --url http://127.0.0.1:8011 --model NAME --points 1x128x128 16x128x128 1x4096x128 \
      --out bench.json [--warmup 2] [--repeats 3] [--vocab 30000]
Point syntax: <batch>x<prompt_len>x<out_len>[:warm]   (default cold = unique prompts)
"""
import argparse
import json
import random
import re
import statistics
import threading
import time
import urllib.request


def post_stream(url, body, t0):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    times, n_tok, usage = [], 0, None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                usage = j["usage"]
            ch = j.get("choices") or []
            if ch and (ch[0].get("text") or ch[0].get("token_ids") is not None or ch[0].get("logprobs")):
                times.append(time.perf_counter())
            elif ch and ch[0].get("text") == "":
                pass
    return times, usage


def metrics(base):
    try:
        txt = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode()
    except Exception:
        return {}
    out = {}
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"^(vllm:[a-z_]+)(\{[^}]*\})?\s+([0-9.e+-]+)$", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def run_point(a, batch, plen, olen, warm, rng):
    results = [None] * batch
    prefix = [rng.randrange(1000, a.vocab) for _ in range(plen)]

    def one(i):
        ids = list(prefix) if warm else [rng.randrange(1000, a.vocab) for _ in range(plen)]
        if warm and i > 0:
            ids = ids[:-8] + [rng.randrange(1000, a.vocab) for _ in range(8)]  # tails differ
        body = {
            "model": a.model,
            "prompt": ids,
            "max_tokens": olen,
            # no min_tokens: it makes vLLM sample on the host (EOS masking); ignore_eos already fixes the length
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": False},
            "ignore_eos": True,
        }
        t0 = time.perf_counter()
        times, usage = post_stream(a.url + "/v1/completions", body, t0)
        results[i] = (t0, times, usage)

    ths = [threading.Thread(target=one, args=(i,)) for i in range(batch)]
    T0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    T1 = time.perf_counter()
    ttfts, tpots, ntoks = [], [], 0
    for t0, times, usage in results:
        if not times:
            continue
        ttfts.append(times[0] - t0)
        if len(times) > 1:
            tpots.append((times[-1] - times[0]) / (len(times) - 1))
        ntoks += len(times)
    return {
        "ttft_s": statistics.mean(ttfts),
        "ms_per_tok": 1000 * statistics.mean(tpots) if tpots else None,
        "tok_s_per_user": (1 / statistics.mean(tpots)) if tpots else None,
        "total_tok_s": ntoks / (T1 - T0),
        "wall_s": T1 - T0,
        "tokens": ntoks,
        "cached_tokens": [(r[2] or {}).get("prompt_tokens_details", {}) for r in results][:2],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--points", nargs="+", default=["1x128x128"])
    ap.add_argument("--out", default="bench.json")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--vocab", type=int, default=30000, help="max random token id (stay inside the vocab)")
    ap.add_argument(
        "--seed", type=int, default=None
    )  # default: random per run (a fixed seed repeats prompts: prefix-cache hits on a live server)
    a = ap.parse_args()
    if a.seed is None:
        a.seed = random.SystemRandom().randrange(1 << 30)
    print(f"seed {a.seed}", flush=True)
    rng = random.Random(a.seed)
    res = {"url": a.url, "model": a.model, "time": time.strftime("%FT%TZ", time.gmtime()), "points": {}}
    for _ in range(a.warmup):  # warm traces / buckets
        run_point(a, 1, 128, 16, False, rng)
    for p in a.points:
        warm = p.endswith(":warm")
        p = p.replace(":warm", "")
        b, pl, ol = map(int, p.split("x"))
        m0 = metrics(a.url)
        runs = []
        for _ in range(a.repeats):
            runs.append(run_point(a, b, pl, ol, warm, rng))
        m1 = metrics(a.url)
        agg = {
            k: statistics.mean(r[k] for r in runs if r[k] is not None)
            for k in ("ttft_s", "ms_per_tok", "tok_s_per_user", "total_tok_s")
        }
        agg["delta_metrics"] = {
            k: m1.get(k, 0) - m0.get(k, 0)
            for k in m1
            if k
            in (
                "vllm:num_preemptions_total",
                "vllm:prefix_cache_queries_total",
                "vllm:prefix_cache_hits_total",
                "vllm:prompt_tokens_total",
                "vllm:generation_tokens_total",
            )
        }
        agg["runs"] = runs
        res["points"][p + (":warm" if warm else ":cold")] = agg
        print(
            f"{p}{':warm' if warm else ':cold'}: TTFT {agg['ttft_s']*1000:.1f} ms, {agg['ms_per_tok']:.2f} ms/tok, "
            f"{agg['tok_s_per_user']:.2f} tok/s/user, total {agg['total_tok_s']:.1f} tok/s",
            flush=True,
        )
    # NOTE: the plugin does not log or count host-sampled decode steps (vllm-serving skill). The share must come from
    # the model adapter's own counter; if it exposes one in the server log ("host_sampled_steps=N total_steps=M") we parse it.
    res["host_sampled_share"] = None
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
