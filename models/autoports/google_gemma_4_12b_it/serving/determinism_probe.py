#!/usr/bin/env python3
"""Served-check probe (served-check skill), stdlib only, against any OpenAI server. Greedy, token ids compared.

Checks:
  1. concurrent: N requests with staggered arrivals and different output lengths, run twice -> identical ids
  2. batched == solo: the same requests run one at a time; ids must equal the concurrent run (needs
     batch-invariant numerics; a mismatch means a bug, or document the fixed-order-reduction caveat)
  3. session reuse == cold: prompt P+ext after P (prefix-cache hit) vs after POST /reset_prefix_cache (cold)
  4. long session continuation: a long prompt (--long-tokens) continued with its own answer appended
Exit code 1 on any mismatch. Usage:
  determinism_probe.py --url http://127.0.0.1:8011 --model NAME [--n 10] [--out-len 64 --long-out-len 512]
      [--prompt-len 200] [--long-tokens 4000] [--vocab 30000] [--seed 7] [--out report.json]
Prompts are token-id slices of a natural-language corpus file (exact lengths, via /tokenize). For the gemma4 acceptance run use --n 10 --long-out-len 10000
--long-tokens 30000 (minutes).
"""
import argparse
import json
import random
import sys
import threading
import time
import urllib.request


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def gen(a, ids, n):
    r = post(
        a.url + "/v1/completions",
        {
            "model": a.model,
            "prompt": ids,
            "max_tokens": n,
            # no min_tokens: ignore_eos already fixes the length, and min_tokens makes vLLM sample on the host
            "temperature": 0,
            "ignore_eos": True,
            "return_token_ids": True,
        },
    )
    c = r["choices"][0]
    return c["token_ids"], r["usage"]


def top2_at(a, ids, pos, cold):
    """Greedy again with logprobs (host sampler: the same ids as the device sampler, which breaks exact ties at the
    lowest id as the host does): the two best logprobs at output position pos, warm (prefix cached) or cold."""
    if cold:
        try:
            post(a.url + "/reset_prefix_cache", {})
        except Exception:
            pass
    body = {
        "model": a.model,
        "prompt": ids,
        "max_tokens": pos + 1,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
        "logprobs": 2,
    }
    c = post(a.url + "/v1/completions", body)["choices"][0]
    top = (c.get("logprobs") or {}).get("top_logprobs") or []
    return {
        "token": c["token_ids"][pos] if len(c["token_ids"]) > pos else None,
        "top2": sorted(top[pos].items(), key=lambda kv: -kv[1])[:2] if len(top) > pos else None,
    }


def first_diff(x, y):
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out-len", type=int, default=64)
    ap.add_argument("--long-out-len", type=int, default=256)
    ap.add_argument("--prompt-len", type=int, default=200)
    ap.add_argument("--long-tokens", type=int, default=2000)
    ap.add_argument("--vocab", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--corpus",
        default="/home/ttuser/bringup-gemma4-12b-p300/vllm-tt-plugin/README.md",
        help="text file used for prompts",
    )
    ap.add_argument("--out", default="probe_report.json")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    # Natural-language prompts (random token ids give near-tied logits and flip greedy argmax on any numeric noise).
    text = open(a.corpus).read()
    corp = post(a.url + "/tokenize", {"model": a.model, "prompt": text})["tokens"]
    if len(corp) < a.long_tokens + 3000:
        corp = corp * (1 + (a.long_tokens + 3000) // len(corp))

    def slice_(n):
        o = rng.randrange(0, len(corp) - n)
        return corp[o : o + n]

    reqs = []
    for i in range(a.n):
        pl = a.prompt_len + rng.randrange(0, 100)
        ol = a.long_out_len if i == 0 else a.out_len + rng.randrange(0, a.out_len)  # request 0 is the long generation
        reqs.append((slice_(pl), ol))
    rep = {"time": time.strftime("%FT%TZ", time.gmtime()), "args": vars(a), "checks": {}}
    ok = True

    def concurrent():
        out = [None] * a.n

        def one(i, delay):
            time.sleep(delay)
            out[i] = gen(a, *reqs[i])[0]

        ths = [threading.Thread(target=one, args=(i, 0.15 * i)) for i in range(a.n)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        return out

    def reset():
        try:
            post(a.url + "/reset_prefix_cache", {})
            return True
        except Exception as e:  # needs VLLM_SERVER_DEV_MODE=1
            print("reset_prefix_cache failed:", e)
            return False

    reset()
    c1 = concurrent()
    reset()
    c2 = concurrent()
    d = [first_diff(x, y) for x, y in zip(c1, c2)]
    rep["checks"]["concurrent_twice_identical"] = {"pass": all(v is None for v in d), "first_diff": d}
    solo = []
    for r in reqs:
        reset()  # every phase cold, so cached-prefix numerics cannot mask or fake a mismatch
        solo.append(gen(a, *r)[0])
    d = [first_diff(x, y) for x, y in zip(c1, solo)]
    rep["checks"]["batched_equals_solo"] = {"pass": all(v is None for v in d), "first_diff": d, "n_users": a.n}

    # session reuse vs cold
    P = slice_(a.long_tokens)
    ext = slice_(60)
    ans, _ = gen(a, P, a.out_len)
    warm_ids, u = gen(a, P + ans + ext, a.out_len)
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    try:
        post(a.url + "/reset_prefix_cache", {})
        reset = True
    except Exception as e:
        reset = f"failed: {e}"
    cold_ids, u2 = gen(a, P + ans + ext, a.out_len)
    d = first_diff(warm_ids, cold_ids)
    rep["checks"]["session_reuse_equals_cold"] = {
        "pass": d is None,
        "first_diff": d,
        "cached_tokens_warm": cached,
        "cached_tokens_cold": (u2.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "reset": reset,
    }
    # control: a different prefix must differ from the cached continuation
    # long session: P continued as session, compare with a cold full prefill of the same text
    ans2, _ = gen(a, P, a.long_out_len)
    s_ids, _ = gen(a, P + ans2 + ext, a.out_len)
    try:
        post(a.url + "/reset_prefix_cache", {})
    except Exception:
        pass
    s_cold, _ = gen(a, P + ans2 + ext, a.out_len)
    d = first_diff(s_ids, s_cold)
    rep["checks"]["long_session_continuation_equals_cold"] = {
        "pass": d is None,
        "first_diff": d,
        "prompt_tokens": len(P) + len(ans2) + len(ext),
    }
    if d is not None:  # diagnosis only (the check stays failed): top-2 logprob gap at the first difference, both ways
        rep["checks"]["long_session_continuation_equals_cold"]["top2_at_diff"] = {
            "warm": top2_at(a, P + ans2 + ext, d, cold=False),
            "cold": top2_at(a, P + ans2 + ext, d, cold=True),
        }
    for k, v in rep["checks"].items():
        print(f"{'PASS' if v['pass'] else 'FAIL'} {k} {json.dumps({x: y for x, y in v.items() if x != 'pass'})}")
        ok &= v["pass"]
    json.dump(rep, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
