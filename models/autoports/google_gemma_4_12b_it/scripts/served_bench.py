#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Served speed through the vLLM OpenAI server (stdlib only; streams /v1/completions with token-id prompts).

  python scripts/served_bench.py --url http://127.0.0.1:PORT --out DIR [--cases 128x128x1 4096x256x16 ...]

A case "PxOxC" sends C concurrent requests, each a fresh random prompt of exactly P tokens (distinct per request and
per run, so no prefix-cache hits: cold prefill), ignore_eos, O output tokens, greedy. Per request: TTFT (first streamed
token), decode ms/token after the first. Per case: mean TTFT, tokens/s per user (1000 / mean ms per token after the
first), total tokens/s (all output tokens / wall from first send to last token). "128x128x1" is also run warm: one
discarded warmup request first. Results: DIR/served_bench.json.
"""
import argparse
import http.client
import json
import os
import random
import threading
import time
import urllib.parse

VOCAB_LO, VOCAB_HI = 1000, 200000  # ordinary text tokens (avoid special/control ids)


def one(url, model, prompt, max_tokens, out):
    u = urllib.parse.urlparse(url)
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": True,
        }
    )
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=7200)
    t0 = time.time()
    c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        out.update(error=f"HTTP {r.status}: {r.read()[:300]!r}")
        return
    times = []
    buf = b""
    while True:
        chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
        if not chunk:
            break
        buf += chunk
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1)
            line = ev.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                continue
            d = json.loads(data)
            if d.get("choices") and d["choices"][0].get("text") is not None:
                times.append(time.time())
    c.close()
    if not times:
        out.update(error="no tokens")
        return
    n = len(times)
    out.update(
        t_send=t0,
        t_last=times[-1],
        ttft_s=times[0] - t0,
        chunks=n,
        decode_ms_per_tok=(times[-1] - times[0]) / max(1, n - 1) * 1e3,
        times=times,
    )


def run_case(url, model, P, O, C, rng):
    res = [dict() for _ in range(C)]
    th = []
    for i in range(C):
        prompt = [rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(P)]
        t = threading.Thread(target=one, args=(url, model, prompt, O, res[i]))
        th.append(t)
    for t in th:
        t.start()
    for t in th:
        t.join()
    ok = [r for r in res if "error" not in r]
    errs = [r["error"] for r in res if "error" in r]
    if not ok:
        return {"prompt": P, "out": O, "users": C, "errors": errs}
    wall = max(r["t_last"] for r in ok) - min(r["t_send"] for r in ok)
    # steady decode: the window in which every request is past its first token and none has finished
    w0, w1 = max(r["times"][0] for r in ok), min(r["times"][-1] for r in ok)
    steady = None
    if w1 - w0 > 1.0:
        cnt = [sum(1 for t in r["times"] if w0 <= t <= w1) for r in ok]
        steady = {
            "window_s": w1 - w0,
            "tok_s_per_user": sum(cnt) / len(cnt) / (w1 - w0),
            "tok_s_total": sum(cnt) / (w1 - w0),
        }
    ms = sum(r["decode_ms_per_tok"] for r in ok) / len(ok)
    return {
        "prompt": P,
        "out": O,
        "users": C,
        "ttft_mean_s": sum(r["ttft_s"] for r in ok) / len(ok),
        "ttft_max_s": max(r["ttft_s"] for r in ok),
        "decode_ms_per_tok": ms,
        "tok_s_per_user": 1000.0 / ms,
        "tok_s_total": len(ok) * O / wall,
        "wall_s": wall,
        "steady": steady,
        "errors": errs,
    }


def wait_idle(url, timeout=1800):
    """Block until the server runs and queues no request (vllm:num_requests_running/waiting == 0 on /metrics), so a
    case never shares the device with leftovers from an earlier client (e.g. an API suite stopped by its timeout)."""
    u = urllib.parse.urlparse(url)
    t0 = time.time()
    while True:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
        c.request("GET", "/metrics")
        busy = 0.0
        for line in c.getresponse().read().decode().splitlines():
            if line.startswith(("vllm:num_requests_running", "vllm:num_requests_waiting")):
                busy += float(line.rsplit(" ", 1)[1])
        c.close()
        if busy == 0:
            return time.time() - t0
        if time.time() - t0 > timeout:
            raise RuntimeError(f"server still busy ({busy:.0f} requests) after {timeout} s")
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3, help="repeats of the 128x128x1 point")
    ap.add_argument(
        "--cases",
        nargs="+",
        default=[
            "128x128x1",
            "2048x64x1",
            "8192x64x1",
            "32768x64x1",
            "4096x256x1",
            "32768x256x1",
            "4096x256x16",
            "32768x256x16",
        ],
    )
    a = ap.parse_args()
    rng = random.Random(int(time.time()))
    os.makedirs(a.out, exist_ok=True)
    results = []
    for case in a.cases:
        P, O, C = (int(v) for v in case.split("x"))
        waited = wait_idle(a.url)
        if waited > 1:
            print(f"{case}: waited {waited:.0f} s for the server to go idle", flush=True)
        if case == "128x128x1":
            run_case(a.url, a.model, P, O, 1, rng)  # warmup (discarded)
            reps = [run_case(a.url, a.model, P, O, 1, rng) for _ in range(a.repeats)]
            r = dict(reps[-1])
            for k in ("ttft_mean_s", "decode_ms_per_tok", "tok_s_total"):
                r[k] = sum(x[k] for x in reps) / len(reps)
            r["tok_s_per_user"] = 1000.0 / r["decode_ms_per_tok"]
            r["warm"] = True
            r["repeats"] = len(reps)
            r["ttft_max_s"] = max(x["ttft_max_s"] for x in reps)
            r["reps_ttft_s"] = [x["ttft_mean_s"] for x in reps]
            r["reps_decode_ms_per_tok"] = [x["decode_ms_per_tok"] for x in reps]
        else:
            r = run_case(a.url, a.model, P, O, C, rng)
        print(json.dumps(r), flush=True)
        results.append(r)
        json.dump(results, open(os.path.join(a.out, "served_bench.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
