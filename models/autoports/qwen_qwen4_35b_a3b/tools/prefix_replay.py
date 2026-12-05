#!/usr/bin/env python
"""Prefix-cache replay against a live server with prefix caching on: every request warm (prefix cache primed by the
session's previous turn) vs cold (after /reset_prefix_cache), greedy, token ids compared.

  --traj T.traj.json : the calls of a recorded mini-SWE-agent trajectory (messages up to each assistant turn)
  --synthetic N      : one synthetic multi-turn session grown to about N tokens (turn 1 sized so its cached prefix ends
                       on a 1024-multiple that is not a multiple of 8192; later turns cross the 32768 QSA bucket)

Pass per request: token-identical, or the first divergence is a near-tie. At a divergence the same request is sent
again warm and cold with logprobs (top 2; such requests sample on the host) and the top-1 / top-2 log-prob gap at that
step is recorded on both; near-tie means both gaps < --tie-gap (0.5: the fp32 near-tie margin of REPORT's long-bucket
rounding analysis). Every divergence is recorded. One json line per request to --out; exit 1 on any fail.
"""
import argparse
import json
import random
import sys
import time

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", required=True)
ap.add_argument("--traj", action="append", default=[])
ap.add_argument("--synthetic", type=int, default=0, help="grow one synthetic session to about this many tokens")
ap.add_argument("--max-tokens", type=int, default=128)
ap.add_argument("--tie-gap", type=float, default=0.5)
ap.add_argument("--out", required=True)
args = ap.parse_args()
cli = httpx.Client(base_url=args.url, timeout=7200)
outf = open(args.out, "a")
fails, n_req, n_div = [], 0, 0


def reset():
    cli.post("/reset_prefix_cache").raise_for_status()


def chat(messages, logprobs=False):
    body = dict(model=args.model, messages=messages, max_tokens=args.max_tokens, temperature=0.0,
                return_token_ids=True)  # fmt: skip
    if logprobs:
        body.update(logprobs=True, top_logprobs=2)
    r = cli.post("/v1/chat/completions", json=body)
    r.raise_for_status()
    j = r.json()
    ch = j["choices"][0]
    ids = ch.get("token_ids")
    if ids is None:  # no token ids from this server: compare the text (reasoning + content) instead
        m = ch["message"]
        ids = list((m.get("reasoning_content") or m.get("reasoning") or "") + "|" + (m.get("content") or ""))
    u = j.get("usage") or {}
    return ids, dict(prompt=u.get("prompt_tokens"), cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                     logprobs=(ch.get("logprobs") or {}).get("content"))  # fmt: skip


def gap_at(lp, k):
    if not lp or k >= len(lp):
        return None
    top = sorted((t["logprob"] for t in lp[k].get("top_logprobs") or []), reverse=True)
    return top[0] - top[1] if len(top) > 1 else None


def compare(name, messages, warm_ids, warm_u):
    """cold run of the same request, then the verdict; the cache holds this request's prompt again afterwards"""
    global n_req, n_div
    reset()
    cold_ids, cold_u = chat(messages)
    n_req += 1
    k = next((i for i, (a, b) in enumerate(zip(warm_ids, cold_ids)) if a != b), None)
    if k is None and len(warm_ids) != len(cold_ids):
        k = min(len(warm_ids), len(cold_ids))
    r = dict(name=name, prompt_tokens=warm_u["prompt"], cached_warm=warm_u["cached"], cached_cold=cold_u["cached"],
             n_warm=len(warm_ids), n_cold=len(cold_ids), first_divergence=k)  # fmt: skip
    ok = k is None
    if k is not None:
        n_div += 1
        # the same request again with logprobs: warm (the cache holds the prompt from the cold run above: a hit at the
        # same 1024-multiple as the warm run when the prompt continues the previous turn) and cold
        lw = chat(messages, logprobs=True)
        reset()
        lc = chat(messages, logprobs=True)
        gw, gc = gap_at(lw[1]["logprobs"], k), gap_at(lc[1]["logprobs"], k)
        r.update(gap_warm=gw, gap_cold=gc, lp_warm_equal=lw[0] == warm_ids, lp_cold_equal=lc[0] == cold_ids,
                 warm_tail=warm_ids[k : k + 8], cold_tail=cold_ids[k : k + 8])  # fmt: skip
        ok = gw is not None and gc is not None and gw < args.tie_gap and gc < args.tie_gap
        r["verdict"] = "near-tie" if ok else "DIVERGED"
    r["ok"] = ok
    if not ok:
        fails.append(name)
    outf.write(json.dumps(dict(t=time.time(), **r)) + "\n")
    outf.flush()
    print(f"[prefix_replay] {name}: {'PASS' if ok else 'FAIL'} {json.dumps(r)[:400]}", flush=True)


def run_session(name, turns):
    """turns: message lists, each extending the previous; warm = right after the previous turn ran"""
    reset()
    for t, msgs in enumerate(turns):
        warm_ids, warm_u = chat(msgs)
        if t == 0:  # nothing to hit yet: this primes the cache
            n0 = warm_u["prompt"]
            print(f"[prefix_replay] {name} turn 0: {n0} prompt tokens (primes the cache)", flush=True)
            continue
        compare(f"{name}/turn{t}", msgs, warm_ids, warm_u)
        # re-prime with the next turn's predecessor: compare() left this turn's prompt cached cold; that is the warm
        # state for turn t + 1 as well (same prompt), so nothing more to do


for path in args.traj:
    d = json.load(open(path))
    m = [dict(role=x["role"], content=x.get("content") or "") for x in d["messages"]]
    m = [dict(x, role="user") if x["role"] == "tool" else x for x in m]  # tool output as user turns (no tool schema)
    calls = [m[:i] for i, x in enumerate(m) if x["role"] == "assistant"]
    run_session(path.rsplit("/", 1)[-1].replace(".traj.json", ""), calls)

if args.synthetic:
    rng = random.Random(11)
    vocab = ["alpha", "river", "stone", "cloud", "metal", "garden", "signal", "harbor", "copper", "lantern", "meadow",
             "falcon", "orbit", "pepper", "quartz", "willow"]  # fmt: skip

    def words(n):
        return " ".join(rng.choice(vocab) for _ in range(n))

    def ntok(msgs):
        r = cli.post("/tokenize", json=dict(model=args.model, messages=msgs))
        r.raise_for_status()
        return r.json()["count"]

    # turn 1 sized so that the cached prefix (the last 1024-multiple below its prompt length) is 21504 = 21 x 1024,
    # 5120 past the 8192 chunk boundary 16384
    w = 14000
    for _ in range(6):
        t1 = [dict(role="user", content=f"Log A: {words(w)}\nHow many times does 'river' appear in log A?")]
        n = ntok(t1)
        w = int(w * 21900 / n)
    turns = [t1]
    reply = "I will count once I have all the logs."
    while ntok(turns[-1]) < args.synthetic - 4000:
        nxt = turns[-1] + [dict(role="assistant", content=reply),
                           dict(role="user", content=f"Log {chr(65 + len(turns))}: {words(int(w * 0.42))}\n"
                                                     "Which word is the rarest across all logs so far?")]  # fmt: skip
        turns.append(nxt)
    print(f"[prefix_replay] synthetic session: prompt tokens per turn {[ntok(t) for t in turns]}", flush=True)
    run_session("synthetic", turns)

print(
    f"[prefix_replay] {n_req} requests, {n_div} divergences, {'ALL PASS' if not fails else 'FAIL: ' + ','.join(fails)}"
)
sys.exit(1 if fails else 0)
