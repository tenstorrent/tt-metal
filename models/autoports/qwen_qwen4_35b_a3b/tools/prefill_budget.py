"""Served prefill vs vLLM's chunked-prefill budget (--max-num-batched-tokens), against a live server (serve_run.sh
EVAL_CMD). Prompts are random token ids (unique per request: no prefix-cache hit), /v1/completions, streaming.
  ttft  : one user alone, prompt lengths --lens (reps each): TTFT = request sent -> first streamed token
  stall : --dec users decoding (short prompts, long ignore_eos outputs), then one --stall-len prompt; per decoding user
          the largest inter-token gap during the prefill and the median outside it; plus the steps.jsonl view
          (decode step gaps while prefill steps run) when --steps is given
One JSON line per measurement to --out; a summary at the end."""
import argparse
import json
import random
import statistics
import threading
import time

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", required=True)
ap.add_argument("--lens", default="128,4096,32768,131072")
ap.add_argument("--reps", default="5,3,2,2")
ap.add_argument("--dec", type=int, default=4)
ap.add_argument("--stall-len", type=int, default=32768)
ap.add_argument("--steps", default=None)
ap.add_argument("--out", default="prefill_budget.jsonl")
ap.add_argument("--tag", default="")
ap.add_argument("--no-stall", action="store_true")
ap.add_argument(
    "--switch",
    type=int,
    default=0,
    help="reps of: --switch-conc users decode together (bucket up), then one lone 150-token request",
)
ap.add_argument("--switch-conc", type=int, default=4)
ap.add_argument("--idle", type=int, default=0, help="reps of: --idle-s quiet seconds, then one lone 150-token request")
ap.add_argument("--idle-s", type=float, default=30.0)
ap.add_argument(
    "--suffix-reps",
    type=int,
    default=0,
    help="agentic: one --suffix-ctx prefix (cached), then this many "
    "requests of prefix + a fresh --suffix-len suffix; TTFT per rep (must not grow rep to rep)",
)
ap.add_argument("--suffix-ctx", type=int, default=32768)
ap.add_argument("--suffix-len", type=int, default=1024)
a = ap.parse_args()
rng = random.Random(1234)
fo = open(a.out, "a")


def emit(d):
    d["tag"] = a.tag
    fo.write(json.dumps(d) + "\n")
    fo.flush()
    print("[prefill_budget]", json.dumps(d), flush=True)


def prompt(n):
    return [rng.randrange(1000, 100000) for _ in range(n)]


def stream(ids, max_tokens, times=None):
    """returns (ttft s, n tokens); times: list that gets each streamed chunk's wall time"""
    body = dict(model=a.model, prompt=ids, max_tokens=max_tokens, temperature=0.0, stream=True, ignore_eos=True)
    t0 = time.time()
    ttft, n = None, 0
    with httpx.Client(base_url=a.url, timeout=1800) as cli, cli.stream("POST", "/v1/completions", json=body) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])
            if ch.get("choices") and ch["choices"][0].get("text") is not None:
                now = time.time()
                if ttft is None:
                    ttft = now - t0
                n += 1
                if times is not None:
                    times.append(now)
    return ttft, n


def reset_cache():
    try:
        httpx.post(a.url + "/reset_prefix_cache", timeout=60)
    except Exception as e:  # noqa: BLE001
        print("[prefill_budget] reset_prefix_cache failed:", e)


# warm-up (first prefill of each shape compiles)
for n in (512, 4096):
    stream(prompt(n), 2)
lens = [int(x) for x in a.lens.split(",")]
reps = [int(x) for x in a.reps.split(",")]
reps += [reps[-1]] * (len(lens) - len(reps))  # fewer reps than lens: the last count repeats
ttfts = {}
for n, r in zip(lens, reps):
    for i in range(r):
        reset_cache()
        time.sleep(0.5)
        q0 = time.time()
        t, _ = stream(prompt(n), 1)
        ttfts.setdefault(n, []).append(t)
        d = dict(kind="ttft", len=n, rep=i, ttft_s=round(t, 3))
        if a.steps:  # the adapter's steps in the request's window (host ms per step; t = step end)
            time.sleep(0.3)
            st = [json.loads(x) for x in open(a.steps)]
            w = [s for s in st if q0 < s["t"] < q0 + t + 0.2]
            d["steps"] = [(s["kind"], round(s["t"] - q0, 3), round(s.get("ms", -1), 1), s.get("ends")) for s in w][:40]
        emit(d)

# bucket switch: after a burst of concurrent users ends, does a lone request pay the decode-bucket switch (park /
# restore of the other stack) in its TTFT or in its first decode steps? Server log: "decode bucket -> B=..."
sw = []
for i in range(a.switch):
    reset_cache()
    th = [threading.Thread(target=stream, args=(prompt(150), 64)) for _ in range(a.switch_conc)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    time.sleep(1.0)
    times = []
    q0 = time.time()
    t, _ = stream(prompt(150), 8, times)
    d = dict(kind="switch", rep=i, conc=a.switch_conc, ttft_s=round(t, 3),
             tok_gaps_ms=[round(1e3 * (b - x), 1) for x, b in zip(times, times[1:])])  # fmt: skip
    if a.steps:
        time.sleep(0.3)
        st = [json.loads(x) for x in open(a.steps)]
        w = [s for s in st if q0 - 1.0 < s["t"] < (times[-1] if times else q0 + t) + 0.2]
        d["steps"] = [(s["kind"], round(s["t"] - q0, 3), round(s.get("ms", -1), 1), s.get("ends")) for s in w][:60]
    sw.append(t)
    emit(d)

# agentic suffix: a cached prefix, a fresh suffix per request
suf = []
if a.suffix_reps:
    reset_cache()
    pre = prompt(a.suffix_ctx)
    t, _ = stream(pre, 1)
    emit(dict(kind="suffix_prefix", ctx=a.suffix_ctx, ttft_s=round(t, 3)))
    for i in range(a.suffix_reps):
        q0 = time.time()
        t, _ = stream(pre + prompt(a.suffix_len), 1)
        d = dict(kind="suffix", rep=i, ctx=a.suffix_ctx, len=a.suffix_len, ttft_s=round(t, 3))
        if a.steps:
            time.sleep(0.3)
            st = [json.loads(x) for x in open(a.steps)]
            w = [s for s in st if q0 < s["t"] < q0 + t + 0.2]
            d["steps"] = [(s["kind"], round(s["t"] - q0, 3), round(s.get("ms", -1), 1), s.get("ends")) for s in w][:20]
        suf.append(t)
        emit(d)

# idle: a lone request after the server sat quiet (no request in flight) for --idle-s seconds
idl = []
for i in range(a.idle):
    reset_cache()
    time.sleep(a.idle_s)
    times = []
    q0 = time.time()
    t, _ = stream(prompt(150), 8, times)
    d = dict(kind="idle", rep=i, quiet_s=a.idle_s, ttft_s=round(t, 3),
             tok_gaps_ms=[round(1e3 * (b - x), 1) for x, b in zip(times, times[1:])])  # fmt: skip
    if a.steps:
        time.sleep(0.3)
        st = [json.loads(x) for x in open(a.steps)]
        w = [s for s in st if q0 - 1.0 < s["t"] < (times[-1] if times else q0 + t) + 0.2]
        d["steps"] = [(s["kind"], round(s["t"] - q0, 3), round(s.get("ms", -1), 1), s.get("ends")) for s in w][:60]
    idl.append(t)
    emit(d)

if a.no_stall:
    emit(dict(kind="summary", suffix_ttft_s=[round(x, 3) for x in suf], idle_ttft_s=[round(x, 3) for x in idl], switch_ttft_s=[round(x, 3) for x in sw],
              ttft_median_s={n: round(statistics.median(v), 3) for n, v in ttfts.items()}))  # fmt: skip
    raise SystemExit(0)
# stall: dec users decoding, then one long prompt
reset_cache()
times = [[] for _ in range(a.dec)]
th = [threading.Thread(target=stream, args=(prompt(256), 3000, times[i])) for i in range(a.dec)]
for t in th:
    t.start()
time.sleep(8)  # decoders in steady state
p0 = time.time()
lt, _ = stream(prompt(a.stall_len), 1)
p1 = time.time()
time.sleep(4)
for t in th:
    t.join()
per = []
for ts in times:
    gaps_in = [b - x for x, b in zip(ts, ts[1:]) if b > p0 and x < p1]
    gaps_out = [b - x for x, b in zip(ts, ts[1:]) if x > p1 + 0.5 or b < p0 - 0.5]
    per.append(dict(max_gap_ms=round(1e3 * max(gaps_in or [0]), 1), med_gap_ms=round(1e3 * statistics.median(gaps_out), 2),
                    tokens_in_window=sum(1 for x in ts if p0 < x < p1)))  # fmt: skip
res = dict(kind="stall", len=a.stall_len, dec=a.dec, ttft_s=round(lt, 3), window_s=round(p1 - p0, 3), users=per)
if a.steps:
    st = [json.loads(x) for x in open(a.steps)]
    dec = [s["t"] for s in st if s["kind"] == "decode" and p0 - 1 < s["t"] < p1 + 1]
    pf = [s for s in st if s["kind"] == "prefill" and p0 < s["t"] < p1 + 1]
    g = [b - x for x, b in zip(dec, dec[1:])]
    res["steps"] = dict(prefill_steps=len(pf), prefill_rows_ms=[round(s.get("ms", -1), 1) for s in pf][:80],
                        decode_steps=len(dec), max_decode_gap_ms=round(1e3 * max(g or [0]), 1),
                        median_decode_gap_ms=round(1e3 * statistics.median(g), 2) if g else None)  # fmt: skip
emit(res)
emit(dict(kind="summary", ttft_median_s={n: round(statistics.median(v), 3) for n, v in ttfts.items()},
          stall_max_gap_ms=max(u["max_gap_ms"] for u in per), stall_ttft_s=round(lt, 3)))  # fmt: skip
