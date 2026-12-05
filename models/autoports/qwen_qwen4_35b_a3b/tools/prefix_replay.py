#!/usr/bin/env python
"""Prefix-cache replay against a live server with prefix caching on: every request warm (prefix cache primed by the
session's previous turn) vs cold (after /reset_prefix_cache), greedy, token ids compared.

  --traj T.traj.json : the calls of a recorded mini-SWE-agent trajectory (messages up to each assistant turn)
  --synthetic N      : one synthetic multi-turn session grown to about N tokens (turn 1 sized so its cached prefix ends
                       on a 1024-multiple that is not a multiple of 8192; later turns cross the 32768 QSA bucket)

Per turn: warm with logprobs (the hit at the previous turn's cached prefix), warm device-sampled (production path; its
hit is this prompt's own cached prefix), cold device-sampled and cold with logprobs (each after /reset_prefix_cache).
Logprob requests sample on the host (top 2 returned). Noise: at every step before the logprob pair diverges,
|logprob_warm - logprob_cold| of the chosen token. Pass per pair (device ids and logprob ids): token-identical, or at
the first divergence the top-1 / top-2 gap is < --tie-gap (0.1 nat) on both warm and cold AND not above 3 x the 99th
percentile of the noise over the whole run (final verdict at the end). The 0.5 nat margin of REPORT's long-bucket
analysis is reported alongside, not gated on. Every divergence is recorded. One json line per turn to --out (and a
final summary line); exit 1 on any fail.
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
ap.add_argument("--tie-gap", type=float, default=0.1)
ap.add_argument("--out", required=True)
args = ap.parse_args()
cli = httpx.Client(base_url=args.url, timeout=7200)
outf = open(args.out, "a")
fails, n_req = [], 0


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


NOISE, DIVS = [], []  # per-step chosen-token |lp_w - lp_c| before divergence; one record per divergence


def first_div(a, b):
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if k is None and len(a) != len(b):
        k = min(len(a), len(b))
    return k


def run_turn(name, messages):
    global n_req
    lw_ids, lw = chat(messages, logprobs=True)  # warm: hit at the previous turn's cached prefix
    w_ids, wu = chat(messages)  # warm, device-sampled (hit at this prompt's own cached prefix)
    reset()
    c_ids, cu = chat(messages)  # cold, device-sampled
    reset()
    lc_ids, lc = chat(messages, logprobs=True)  # cold with logprobs; leaves this prompt cached for the next turn
    n_req += 1
    r = dict(name=name, prompt_tokens=wu["prompt"], cached_warm_lp=lw["cached"], cached_warm=wu["cached"],
             cached_cold=cu["cached"], n=len(w_ids), lp_matches_device_warm=lw_ids == w_ids,
             lp_matches_device_cold=lc_ids == c_ids)  # fmt: skip
    k_lp = first_div(lw_ids, lc_ids)
    lpw, lpc = lw["logprobs"] or [], lc["logprobs"] or []
    steps = len(lpw) if k_lp is None else k_lp
    noise = [abs(lpw[i]["logprob"] - lpc[i]["logprob"]) for i in range(min(steps, len(lpw), len(lpc)))]
    NOISE.extend(noise)
    r.update(noise_max=max(noise) if noise else None, noise_steps=len(noise))
    for tag, k in (("device", first_div(w_ids, c_ids)), ("logprob", k_lp)):
        r[f"div_{tag}"] = k
        if k is None:
            continue
        gw, gc = gap_at(lpw, k), gap_at(lpc, k)
        DIVS.append(dict(turn=name, pair=tag, step=k, gap_warm=gw, gap_cold=gc,
                         below_0p5=gw is not None and gc is not None and gw < 0.5 and gc < 0.5,
                         warm_tail=(w_ids if tag == "device" else lw_ids)[k : k + 8],
                         cold_tail=(c_ids if tag == "device" else lc_ids)[k : k + 8]))  # fmt: skip
        r[f"gap_{tag}"] = (gw, gc)
    outf.write(json.dumps(dict(t=time.time(), **r)) + "\n")
    outf.flush()
    print(f"[prefix_replay] {name}: {json.dumps(r)[:400]}", flush=True)


def run_session(name, turns):
    """turns: message lists, each extending the previous; turn 0 primes the cache"""
    reset()
    for t, msgs in enumerate(turns):
        if t == 0:
            _, u = chat(msgs)
            print(f"[prefix_replay] {name} turn 0: {u['prompt']} prompt tokens (primes the cache)", flush=True)
            continue
        run_turn(f"{name}/turn{t}", msgs)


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

srt = sorted(NOISE)
p99 = srt[min(len(srt) - 1, int(0.99 * len(srt)))] if srt else None
for d in DIVS:
    gw, gc = d["gap_warm"], d["gap_cold"]
    d["ok"] = (gw is not None and gc is not None and gw < args.tie_gap and gc < args.tie_gap
               and p99 is not None and max(gw, gc) <= 3 * p99)  # fmt: skip
    if not d["ok"]:
        fails.append(f"{d['turn']}:{d['pair']}@{d['step']}")
summ = dict(summary=True, turns=n_req, divergences=len(DIVS), noise_steps=len(srt), noise_p99=p99,
            noise_max=srt[-1] if srt else None, tie_gap=args.tie_gap, divs=DIVS, fails=fails)  # fmt: skip
outf.write(json.dumps(summ) + "\n")
print(f"[prefix_replay] noise p99 {p99} max {srt[-1] if srt else None} over {len(srt)} steps; divergences: "
      + json.dumps(DIVS)[:1500], flush=True)  # fmt: skip
print(
    f"[prefix_replay] {n_req} turns, {len(DIVS)} divergences, {'ALL PASS' if not fails else 'FAIL: ' + ','.join(fails)}"
)
sys.exit(1 if fails else 0)
