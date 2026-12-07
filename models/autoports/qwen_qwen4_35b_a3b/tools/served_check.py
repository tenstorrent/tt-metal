#!/usr/bin/env python
"""Served checks + speed against a live server (run by serve_run.sh with SERVED_CHECK=1; needs only httpx).

  batched == solo : N greedy prompts one at a time, then all at once (staggered starts) -> identical text
  idle slots      : one greedy prompt while other slots are idle == solo (inactive rows must not change results)
  reuse == cold   : a session (prompt -> reply -> next turn) warm (prefix cache) vs after /reset_prefix_cache
                    (cold) -> identical text; cached_tokens reported
  seeds           : same seed twice -> identical; different seed -> different (T=1, top_k 20, top_p 0.95)
  speed           : streaming TTFT and decode tok/s per user at concurrency 1 and --conc (total tok/s)
Writes one json line per check to --out (and prints a summary). Exit 1 on any mismatch.
"""

import argparse
import concurrent.futures as cf
import json
import random
import sys
import time

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", required=True)
ap.add_argument("--out", default="served_check.jsonl")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--max-tokens", type=int, default=64)
ap.add_argument("--conc", type=int, default=32)
ap.add_argument("--speed-tokens", type=int, default=256)
ap.add_argument("--speed-prompt-words", type=int, default=0, help="speed check: pad each prompt with ~N words of context")
ap.add_argument("--extra-conc", default="", help="comma list: more concurrency levels for the speed check")
ap.add_argument("--cross-first", type=int, default=4, help="cross check: requests in the first wave")
ap.add_argument("--cross-delay", type=float, default=2.0, help="cross check: s before the second wave joins")
ap.add_argument("--cross-tokens", type=int, default=192, help="cross check: max tokens per request")
ap.add_argument("--near-tie", type=float, default=0.1, help="cross check: top-1 / top-2 gap (nat) of a near tie")
ap.add_argument("--long-words", type=int, default=2500, help="words of the session prompt (> 2 x 1024 tokens)")
ap.add_argument("--skip", default="", help="comma list of checks to skip")
ap.add_argument("--server-log", default=None, help="vLLM server log: the backend line the adapter logs at initialize")
ap.add_argument(
    "--expect-backend", default=None, help="real | stub: refuse to report PASS unless the server log says so"
)
args = ap.parse_args()
BACKEND_CLASS = {"real": "Qwen4Generator", "stub": "Qwen4StubModel"}
if args.expect_backend is not None:  # no PASS from a server that runs another backend than the one asked for
    import re

    if not args.server_log:
        raise SystemExit("[served_check] --expect-backend needs --server-log")
    found = re.findall(r"QWEN4_BACKEND_CLASS=(\w+) backend=(\w+)", open(args.server_log, errors="replace").read())
    want = (BACKEND_CLASS[args.expect_backend], args.expect_backend)
    if not found or found[-1] != want:
        print(f"[served_check] backend: FAIL server reported {found[-1] if found else 'no backend line'}, expected "
              f"{want} -- refusing to run the checks", flush=True)  # fmt: skip
        raise SystemExit(1)
    print(f"[served_check] backend: {want[1]} ({want[0]}) reported by the server", flush=True)
skip = set(args.skip.split(",")) if args.skip else set()
# plain (not row-invariant) bucket stacks below PLAIN (the generator logs QWEN4_BUCKET_PLAIN_BELOW=k): requests that run
# on them part of the time are not bitwise to the larger stacks (user decision: a recorded known limit, evals the gate)
PLAIN = 1
if args.server_log:
    import re as _re

    _pb = _re.findall(r"QWEN4_BUCKET_PLAIN_BELOW=(\d+)", open(args.server_log, errors="replace").read())
    PLAIN = int(_pb[-1]) if _pb else 1
cli = httpx.Client(base_url=args.url, timeout=3600)
outf = open(args.out, "a")
fails = []

TOPICS = ["the history of the printing press", "how a heat pump works", "the rules of chess openings",
          "why the sky is blue", "the life cycle of a star", "how vaccines train the immune system",
          "the causes of the French revolution", "how a compiler turns code into machine instructions"]  # fmt: skip


def rec(name, ok, **kw):
    outf.write(json.dumps(dict(check=name, ok=ok, t=time.time(), **kw)) + "\n")
    outf.flush()
    print(f"[served_check] {name}: {'PASS' if ok else 'FAIL'} {json.dumps(kw)[:400]}", flush=True)
    if not ok:
        fails.append(name)


def rec_limit(name, ok, **kw):
    """a known limit: reported every run (KNOWN-LIMIT when it does not hold), not a pass and not counted as a failure"""
    outf.write(json.dumps(dict(check=name, ok=ok, known_limit=True, t=time.time(), **kw)) + "\n")
    outf.flush()
    print(f"[served_check] {name}: {'PASS' if ok else 'KNOWN-LIMIT'} {json.dumps(kw)[:400]}", flush=True)


def chat(messages, max_tokens, temperature=0.0, seed=None, top_k=None, top_p=None, **extra):
    body = dict(model=args.model, messages=messages, max_tokens=max_tokens, temperature=temperature, **extra)
    if seed is not None:
        body["seed"] = seed
    if top_k is not None:
        body["top_k"] = top_k
    if top_p is not None:
        body["top_p"] = top_p
    r = cli.post("/v1/chat/completions", json=body)
    r.raise_for_status()
    j = r.json()
    m = j["choices"][0]["message"]
    text = (m.get("reasoning_content") or m.get("reasoning") or "") + "|" + (m.get("content") or "")
    return text, j


def stream(messages, max_tokens, delay=0.0):
    time.sleep(delay)
    body = dict(model=args.model, messages=messages, max_tokens=max_tokens, temperature=0.0, stream=True,
                stream_options={"include_usage": True}, ignore_eos=True)  # fmt: skip
    t0 = time.time()
    times, usage = [], None
    with cli.stream("POST", "/v1/chat/completions", json=body) as r:
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            j = json.loads(line[6:])
            if j.get("usage"):
                usage = j["usage"]
            if j.get("choices") and (j["choices"][0].get("delta") or {}):
                d = j["choices"][0]["delta"]
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    times.append(time.time() - t0)
    n = (usage or {}).get("completion_tokens", len(times))
    ttft = times[0] if times else float("nan")
    dec = (n - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else float("nan")
    return dict(ttft=ttft, tok_s=dec, n=n, wall=time.time() - t0, prompt=(usage or {}).get("prompt_tokens"))


def msgs(topic):
    return [{"role": "user", "content": f"Explain {topic} in a few paragraphs."}]


# ---- batched == solo, idle slots
if "batched" not in skip:
    prompts = [msgs(TOPICS[i % len(TOPICS)]) for i in range(args.n)]
    solo = [chat(p, args.max_tokens)[0] for p in prompts]
    with cf.ThreadPoolExecutor(args.n) as ex:
        futs = [ex.submit(lambda p, d: (time.sleep(d), chat(p, args.max_tokens)[0])[1], p, 0.3 * i)
                for i, p in enumerate(prompts)]  # fmt: skip
        batched = [f.result() for f in futs]
    bad = [i for i in range(args.n) if batched[i] != solo[i]]
    # solo runs on a plain B 1 stack when PLAIN > 1, batched on a larger one: a recorded known limit then, not a gate
    (rec_limit if PLAIN > 1 else rec)("batched_equals_solo", not bad, mismatched=bad, solo0=solo[0][:200],
                                      batched0=batched[0][:200])  # fmt: skip
    # within one stack: the prompts sent at once (admitted in one scheduler step: every row decodes on the same bucket
    # from its first step), then again in reversed order (other neighbours, other slots): every row equal
    def at_once(ps):
        with cf.ThreadPoolExecutor(len(ps)) as ex:
            return list(ex.map(lambda p: chat(p, args.max_tokens)[0], ps))

    b1 = at_once(prompts)
    batched2 = list(reversed(at_once(list(reversed(prompts)))))
    bad2 = [i for i in range(args.n) if batched2[i] != b1[i]]
    rec("batched_equals_batched_reordered", not bad2, mismatched=bad2)
    again = chat(prompts[0], args.max_tokens)[0]
    rec("solo_repeat_equal", again == solo[0])

# ---- session reuse == cold
if "reuse" not in skip:
    words = " ".join(random.Random(7).choice(["alpha", "river", "stone", "cloud", "metal", "garden", "signal", "harbor"])
                     for _ in range(args.long_words))  # fmt: skip
    turn1 = [{"role": "user", "content": f"Here is a list of words: {words}\nCount how often 'river' appears."}]
    a1, _ = chat(turn1, 48)
    content1 = a1.split("|", 1)[1]
    turn2 = turn1 + [{"role": "assistant", "content": content1},
                     {"role": "user", "content": "Now name the rarest word in the list."}]  # fmt: skip
    warm, jw = chat(turn2, 48)
    cached = ((jw.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    try:
        cli.post("/reset_prefix_cache").raise_for_status()
    except Exception as e:  # noqa: BLE001
        print(f"[served_check] reset_prefix_cache: {e}")
    cold, jc = chat(turn2, 48)
    cached_cold = ((jc.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    rec("session_reuse_equals_cold", warm == cold, cached_warm=cached, cached_cold=cached_cold,
        prompt_tokens=(jw.get("usage") or {}).get("prompt_tokens"), warm=warm[:160], cold=cold[:160])  # fmt: skip

# ---- a bucket boundary crossed mid-generation (decode buckets): a first wave of --cross-first requests starts, the
# rest join --cross-delay s later (running count past 8: the B <= 8 stack -> the B 16 one mid-generation, and back as
# requests finish). The same staggered pattern twice: every output coherent (distinct 4-gram ratio) and equal across
# the two repeats. When --conc > --cross-first (max 8: the B 4 stack -> B 8 and back; max 16: B <= 8 -> B 16)
if "cross" not in skip and args.conc > args.cross_first:

    def wave(lp=False):
        n = min(args.conc, 12)
        prompts = [msgs(TOPICS[i % len(TOPICS)] + (" in detail" if i >= len(TOPICS) else "")) for i in range(n)]
        delays = [0.0 if i < args.cross_first else args.cross_delay + 0.2 * (i - args.cross_first) for i in range(n)]
        kw = dict(logprobs=True, top_logprobs=2) if lp else {}

        def one(p, d):
            time.sleep(d)
            text, j = chat(p, args.cross_tokens, **kw)
            if not lp:
                return text
            return [
                (t["token"], [x["logprob"] for x in t["top_logprobs"]]) for t in j["choices"][0]["logprobs"]["content"]
            ]

        with cf.ThreadPoolExecutor(n) as ex:
            futs = [ex.submit(one, p, d) for p, d in zip(prompts, delays)]
            return [f.result() for f in futs]

    def coherent(t):
        w = t.split()
        grams = [tuple(w[i : i + 4]) for i in range(max(0, len(w) - 3))]
        return len(w) >= 20 and (len(set(grams)) / max(1, len(grams))) > 0.5

    # device-sampled (the served default): coherent across the crossing, twice
    o1, o2 = wave(), wave()
    bad_coh = [i for i in range(len(o1)) if not coherent(o1[i]) or not coherent(o2[i])]
    rec("cross_bucket_coherent", not bad_coh, incoherent=bad_coh, sample=o1[-1][:200])
    # strict repeat equality (device-sampled): a request that crosses the 8 -> 16 switch under load is not reproducible
    # run to run (B 16 is not bitwise to B <= 8; fix: RB 16 row invariance with B <= 8). Reported every run, not a pass
    diff = [i for i in range(len(o1)) if o1[i] != o2[i]]
    rec_limit("cross_bucket_repeat_equal", not diff, differ=len(diff), n=len(o1), mismatched=diff,
              note="buckets crossing 8 -> 16: B 16 not bitwise to B <= 8, crossing requests not reproducible run to run")  # fmt: skip
    # repeats: the stack a step runs on depends on when the second wave arrives, and the B 16 stack is not bitwise to
    # the B <= 8 ones (top-1 agreement ~98 %, AB_buckets.md), so equal tokens are not expected across the crossing. A's
    # near-tie rule, with each run's own logprobs (top 2: these waves are host-sampled): every pair is equal, or its
    # first differing token has a top-1 / top-2 gap < --near-tie nat in both runs
    l1, l2 = wave(True), wave(True)
    bad, ties = [], []
    for i, (x, y) in enumerate(zip(l1, l2)):
        k = next((k for k in range(min(len(x), len(y))) if x[k][0] != y[k][0]), None)
        if k is None:
            if len(x) != len(y):
                bad.append(dict(i=i, why="length", lens=[len(x), len(y)]))
            continue
        gaps = [(r[k][1][0] - r[k][1][1]) if len(r[k][1]) > 1 else 99.0 for r in (x, y)]
        (ties if max(gaps) < args.near_tie else bad).append(dict(i=i, at=k, tokens=[x[k][0], y[k][0]], gaps=gaps))
    # max_num_seqs > 8 with buckets: a miss across 8 <-> 16 is a recorded known limit (ruled acceptable by the user:
    # B 16 not bitwise to B <= 8); at max <= 8 (stacks bitwise to each other) it is a gate
    (rec_limit if args.conc > 8 or PLAIN > 1 else rec)("cross_bucket_repeat_near_tie", not bad, gate="A's near-tie rule (as warm vs cold and bucket down-switches): "
        f"equal, or top-1/2 gap < {args.near_tie} nat in both runs at the first difference; a miss fails between bitwise stacks, is a known limit across 8 <-> 16 or plain B < PLAIN stacks",
        n=len(l1), equal=len(l1) - len(bad) - len(ties), accepted_near_tie=len(ties), rejected=len(bad),
        failed=bad, near_ties=ties)  # fmt: skip

# ---- seeds
if "seeds" not in skip:
    p = msgs("a random animal and one fact about it")
    s1 = chat(p, 32, temperature=1.0, seed=1234, top_k=20, top_p=0.95)[0]
    s2 = chat(p, 32, temperature=1.0, seed=1234, top_k=20, top_p=0.95)[0]
    s3 = chat(p, 32, temperature=1.0, seed=(1 << 40) + 7, top_k=20, top_p=0.95)[0]
    u1 = chat(p, 32, temperature=1.0, top_k=20, top_p=0.95)[0]
    u2 = chat(p, 32, temperature=1.0, top_k=20, top_p=0.95)[0]
    rec("seeded_deterministic", s1 == s2, s1=s1[:120], s2=s2[:120])
    rec("seed_changes_output", s1 != s3, s3=s3[:120])
    rec("unseeded_vary", u1 != u2, u1=u1[:80], u2=u2[:80])

# ---- speed
if "speed" not in skip:
    _plain_msgs = msgs

    def msgs(topic):  # noqa: F811  (--speed-prompt-words: a longer prompt, e.g. ~600 tokens)
        m = _plain_msgs(topic)
        if args.speed_prompt_words:
            pad = " ".join(f"{TOPICS[i % len(TOPICS)]}." for i in range(args.speed_prompt_words // 5))
            m[0]["content"] = f"Background notes: {pad}\n\n" + m[0]["content"]
        return m

    r1 = stream(msgs(TOPICS[0]), args.speed_tokens)
    rec("speed_b1", True, **r1)
    for conc in [int(c) for c in args.extra_conc.split(",") if c] + [args.conc]:
        with cf.ThreadPoolExecutor(conc) as ex:
            t0 = time.time()
            rs = list(ex.map(lambda i: stream(msgs(TOPICS[i % len(TOPICS)]), args.speed_tokens), range(conc)))
            wall = time.time() - t0
        tot = sum(r["n"] for r in rs)
        per = sorted(r["tok_s"] for r in rs)
        rec(f"speed_b{conc}", True, per_user_tok_s_median=per[len(per) // 2], total_tok_s=tot / wall,
            ttft_median=sorted(r["ttft"] for r in rs)[len(rs) // 2], ttft_max=max(r["ttft"] for r in rs), wall=wall)  # fmt: skip

print(f"[served_check] {'ALL PASS' if not fails else 'FAIL: ' + ','.join(fails)}")
sys.exit(1 if fails else 0)
