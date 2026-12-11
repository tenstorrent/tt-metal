#!/usr/bin/env python
"""Workstream B C1: served multi-user long-context decode benchmark against a live server (serve_run.sh EVAL_CMD).

A fixed matrix of configs; each config sends its users' requests at once and decodes --max-tokens tokens per user
(ignore_eos, card sampling T 1.0 / top_p 0.95 / top_k 20 = the device sampler). Prompts are raw token ids
(/v1/completions) cut from per-session documents (this checkout's text files, a different file order per session), so
a longer prompt of the same session is a token prefix extension of a shorter one: later configs hit the prefix cache
like an agent's growing conversation. Per request: prompt tokens, cached tokens, TTFT, decode tok/s over the window
in which ALL users of the config were decoding (first token of the last user to the first finish), and overall.
The server's QWEN4_STEP_LOG gives the per-step device side (tools: steplog_stats.py). One json line per request.

  python tools/wsb_c1_bench.py --url $URL --out c1.jsonl [--matrix default|quick]
"""
import argparse
import glob
import json
import os
import random
import threading
import time

import httpx
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--url", default=os.environ.get("URL", "http://127.0.0.1:8000/v1"))
ap.add_argument("--model", default=os.environ.get("MODEL_NAME", "Qwen/Qwen4-35B-A3B"))
ap.add_argument("--max-tokens", type=int, default=2048)
ap.add_argument("--matrix", default="default")
ap.add_argument("--src", default="/home/ubuntu/bringup/tt-metal")
ap.add_argument("--out", default="wsb_c1.jsonl")
ap.add_argument("--timeout", type=float, default=3 * 3600)
a = ap.parse_args()

# config = list of (session, prompt tokens); sessions 0..3 each have their own document
MATRICES = {
    # ordered so every session's prompts grow (prefix hits) and the pool (563200) holds the users in flight
    "default": [
        ("1u_128K", [(0, 128000)]),
        ("1u_256K", [(0, 256000)]),
        ("1u_480K", [(0, 480000)]),
        ("2u_128K_256K", [(1, 128000), (2, 256000)]),
        ("3u_100K_150K_250K", [(1, 150000), (2, 250000), (3, 100000)]),
        ("4u_4x120K", [(0, 120000), (1, 120000), (2, 120000), (3, 120000)]),
        ("2u_32K_32K", [(0, 32000), (1, 32000)]),
        ("1u_32K", [(3, 32000)]),
    ],
    # K1-5 (tbperf A): the bfp8 KV pool (~957K at 8@524288): 4 users at 230K hold ~920K in flight (> 563200)
    "k1": [
        ("1u_32K", [(3, 32000)]),
        ("1u_128K", [(0, 128000)]),
        ("2u_128K_256K", [(1, 128000), (2, 256000)]),
        ("4u_4x120K", [(0, 120000), (1, 120000), (2, 120000), (3, 120000)]),
        ("4u_4x230K", [(0, 230000), (1, 230000), (2, 230000), (3, 230000)]),
    ],
    # tbperf A: 1M context with the bfp8 KV pool (4 seats, max_model_len 1048576): decode at ~1M, then a prefix-hit turn
    "k1m": [
        ("1u_32K", [(3, 32000)]),
        ("1u_1000K", [(0, 1000000)]),
        ("1u_1010K_hit", [(0, 1010000)]),
    ],
    # tbperf A (R13): 8 seats at max_model_len 1M vs 512K. m8s = the speed rows run on both (in flight <= 960K);
    # m8all = m8s + the 1M rows (1M arm only): 1M cold, then its prefix hit with 7 short users in flight (1.29M)
    "m8s": [
        ("1u_32K", [(3, 32000)]),
        ("4u_4x32K", [(s, 32000) for s in range(4)]),
        ("8u_8x32K", [(s, 32000) for s in range(8)]),
        ("8u_8x120K", [(s, 120000) for s in range(8)]),
    ],
    "m8all": [
        ("1u_32K", [(3, 32000)]),
        ("4u_4x32K", [(s, 32000) for s in range(4)]),
        ("8u_8x32K", [(s, 32000) for s in range(8)]),
        ("8u_8x120K", [(s, 120000) for s in range(8)]),
        ("1u_1000K", [(8, 1000000)]),
        ("8u_1010K_hit_7x40K", [(8, 1010000)] + [(s, 40000) for s in range(7)]),
    ],
    # tbperf A (coordinator 10:05Z): decode matrix on the 8 seats @1M candidate (pool 1,415,168): users 1/2/4/8 x
    # 32K/128K/256K/480K where the users in flight fit the pool; 4u x 480K (1.92M) and 8u x 256K (2.05M) do not, so the
    # largest that fit (4u x 340K, 8u x 170K) stand in. Then 1M alone and 1M (prefix hit) + 7 x 8K. Contexts grow per
    # session, so each row's prompts are prefix hits of the row before.
    "dm": [(f"{u}u_{c // 1000}K", [(s, c) for s in range(u)]) for c in (32000, 128000) for u in (1, 2, 4, 8)]
    + [("8u_170K", [(s, 170000) for s in range(8)])]
    + [(f"{u}u_256K", [(s, 256000) for s in range(u)]) for u in (1, 2, 4)]
    + [("4u_340K", [(s, 340000) for s in range(4)])]
    + [(f"{u}u_480K", [(s, 480000) for s in range(u)]) for u in (1, 2)]
    + [("1u_1000K", [(8, 1000000)]), ("8u_1005K_hit_7x8K", [(8, 1005000)] + [(s, 8000) for s in range(9, 16)])],
    "quick": [
        ("1u_128K", [(0, 128000)]),
        ("3u_100K_120K_128K", [(0, 128000), (1, 120000), (2, 100000)]),
    ],
}
matrix = MATRICES[a.matrix]
need = {}
for _, us in matrix:
    for s, n in us:
        need[s] = max(need.get(s, 0), n)

tokp = sorted(
    glob.glob("/home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json")
)[-1]
tok = Tokenizer.from_file(tokp)
files = sorted(glob.glob(f"{a.src}/**/*.md", recursive=True)) + sorted(
    glob.glob(f"{a.src}/models/**/*.py", recursive=True)
)
docs = {}
for s, n in sorted(need.items()):
    order = files[:]
    random.Random(1000 + s).shuffle(order)
    ids = tok.encode(f"Session {s}. The following is a collection of source files.\n", add_special_tokens=False).ids
    for f in order:
        if len(ids) >= n:
            break
        try:
            t = open(f, errors="ignore").read()
        except OSError:
            continue
        if t.strip():
            ids += tok.encode(f"\n\n===== file {os.path.relpath(f, a.src)} =====\n{t}", add_special_tokens=False).ids
    assert len(ids) >= n, (s, len(ids), n)
    docs[s] = ids
    print(f"[c1] session {s}: document {len(ids)} tokens", flush=True)


def one(cfg, s, n, res):
    body = dict(model=a.model, prompt=docs[s][:n], max_tokens=a.max_tokens, temperature=1.0, top_p=0.95, top_k=20,
                ignore_eos=True, stream=True, stream_options={"include_usage": True})  # fmt: skip
    t0 = time.time()
    times, usage = [], None
    try:
        with httpx.Client(timeout=httpx.Timeout(a.timeout, connect=60)) as c:
            with c.stream("POST", f"{a.url}/completions", json=body) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    ev = json.loads(line[6:])
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices", []):
                        if ch.get("text"):
                            times.append(time.time())
    except Exception as e:  # noqa: BLE001
        print(f"[c1] {cfg} s{s}: request failed: {e!r}", flush=True)
    res.append(dict(cfg=cfg, session=s, prompt=n, t0=t0, times=times, usage=usage))


with open(a.out, "a") as fo:
    for cfg, us in matrix:
        res, th = [], []
        print(
            f"[c1] {cfg}: {len(us)} users {[n for _, n in us]} start {time.strftime('%H:%M:%S', time.gmtime())}Z",
            flush=True,
        )
        for s, n in us:
            th.append(threading.Thread(target=one, args=(cfg, s, n, res)))
            th[-1].start()
        for t in th:
            t.join()
        got = [r for r in res if r["times"]]
        if len(got) < len(us):
            print(f"[c1] {cfg}: {len(us) - len(got)} requests returned no tokens", flush=True)
        lo = max((r["times"][0] for r in got), default=0)
        hi = min((r["times"][-1] for r in got), default=0)
        for r in res:
            ts = r["times"]
            u = r["usage"] or {}
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            win = [t for t in ts if lo <= t <= hi]
            row = dict(cfg=cfg, users=len(us), session=r["session"], prompt_tokens=u.get("prompt_tokens", r["prompt"]),
                       cached_tokens=cached, completion_tokens=u.get("completion_tokens", len(ts)),
                       ttft_s=round(ts[0] - r["t0"], 2) if ts else None,
                       tok_s_all=round((len(ts) - 1) / (ts[-1] - ts[0]), 2) if len(ts) > 1 else None,
                       tok_s_concurrent=round((len(win) - 1) / (win[-1] - win[0]), 2) if len(win) > 50 else None,
                       window_s=round(hi - lo, 1), t_first=ts[0] if ts else None, t_last=ts[-1] if ts else None)  # fmt: skip
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            print(f"[c1] {cfg} s{r['session']} prompt {row['prompt_tokens']} cached {cached} TTFT {row['ttft_s']} s "
                  f"tok/s all {row['tok_s_all']} concurrent {row['tok_s_concurrent']} (window {row['window_s']} s)", flush=True)  # fmt: skip
print("[c1] done", flush=True)
