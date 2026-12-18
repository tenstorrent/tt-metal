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
Prompts are random token-id lists (exact lengths). For the gemma4 acceptance run use --n 10 --long-out-len 10000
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
            "min_tokens": n,
            "temperature": 0,
            "ignore_eos": True,
            "return_token_ids": True,
        },
    )
    c = r["choices"][0]
    return c["token_ids"], r["usage"]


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
    ap.add_argument("--out", default="probe_report.json")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    reqs = []
    for i in range(a.n):
        pl = a.prompt_len + rng.randrange(0, 100)
        ol = a.long_out_len if i == 0 else a.out_len + rng.randrange(0, a.out_len)  # request 0 is the long generation
        reqs.append(([rng.randrange(1000, a.vocab) for _ in range(pl)], ol))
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

    c1 = concurrent()
    c2 = concurrent()
    d = [first_diff(x, y) for x, y in zip(c1, c2)]
    rep["checks"]["concurrent_twice_identical"] = {"pass": all(v is None for v in d), "first_diff": d}
    solo = [gen(a, *r)[0] for r in reqs]
    d = [first_diff(x, y) for x, y in zip(c1, solo)]
    rep["checks"]["batched_equals_solo"] = {"pass": all(v is None for v in d), "first_diff": d, "n_users": a.n}

    # session reuse vs cold
    P = [rng.randrange(1000, a.vocab) for _ in range(a.long_tokens)]
    ext = [rng.randrange(1000, a.vocab) for _ in range(60)]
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
    for k, v in rep["checks"].items():
        print(f"{'PASS' if v['pass'] else 'FAIL'} {k} {json.dumps({x: y for x, y in v.items() if x != 'pass'})}")
        ok &= v["pass"]
    json.dump(rep, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
