#!/usr/bin/env python
"""Workstream B served soak (F3s / C3): N agent-like sessions against a live server (serve_run.sh EVAL_CMD) for
--minutes. Each session starts at a random context in [--ctx-lo, --ctx-hi] tokens (its own document, raw token ids,
/v1/completions) and loops: send the conversation so far (prefix-cache hit on all but the new part), decode a random
--out-lo..--out-hi tokens (ignore_eos, card sampling), then append the output ids it got (as text re-encoded) plus a
'tool output' of --add-lo..--add-hi new document tokens. That gives frequent short prefills between multi-row decode
steps (the 12-07 B=4 / 59-core hangs came at a 4-row decode right after a 1-row prefill). A session restarts from its
start context when it would pass --ctx-max. Prints one line per finished request (progress for devjob's hang
watchdog) and a summary; any failed request is printed and counted (exit 1 if any).

  python tools/wsb_soak.py --url $URL --sessions 4 --minutes 30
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
ap.add_argument("--sessions", type=int, default=4)
ap.add_argument("--minutes", type=float, default=30)
ap.add_argument("--ctx-lo", type=int, default=12000)
ap.add_argument("--ctx-hi", type=int, default=30000)
ap.add_argument("--ctx-max", type=int, default=60000)
ap.add_argument("--out-lo", type=int, default=64)
ap.add_argument("--out-hi", type=int, default=768)
ap.add_argument("--add-lo", type=int, default=200)
ap.add_argument("--add-hi", type=int, default=3000)
ap.add_argument("--src", default="/home/ubuntu/bringup/tt-metal")
ap.add_argument("--out", default="wsb_soak.jsonl")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stream", action="store_true", help="stream and record client TTFT (ttft, s) per request")
a = ap.parse_args()

tokp = sorted(
    glob.glob("/home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json")
)[-1]
tok = Tokenizer.from_file(tokp)
files = sorted(glob.glob(f"{a.src}/**/*.md", recursive=True)) + sorted(
    glob.glob(f"{a.src}/models/**/*.py", recursive=True)
)
need = a.ctx_max + 200000
docs = []
for s in range(a.sessions):
    order = files[:]
    random.Random(2000 + s + 100 * a.seed).shuffle(order)
    ids = []
    for f in order:
        if len(ids) >= need:
            break
        try:
            t = open(f, errors="ignore").read()
        except OSError:
            continue
        if t.strip():
            ids += tok.encode(f"\n\n===== file {os.path.relpath(f, a.src)} =====\n{t}", add_special_tokens=False).ids
    docs.append(ids)
print(f"[soak] {a.sessions} sessions, documents {[len(d) for d in docs]} tokens", flush=True)

lock = threading.Lock()
stats = dict(req=0, fail=0, out_tok=0, prompt_tok=0, cached=0)
t_end = time.time() + 60 * a.minutes
fo = open(a.out, "a")


def session(s):
    rng = random.Random(a.seed * 1000 + s)
    doc = docs[s]
    while time.time() < t_end:
        start = rng.randint(a.ctx_lo, a.ctx_hi)
        conv, dpos = doc[:start], start
        while time.time() < t_end and len(conv) < a.ctx_max:
            n_out = rng.randint(a.out_lo, a.out_hi)
            body = dict(model=a.model, prompt=conv, max_tokens=n_out, temperature=1.0, top_p=0.95, top_k=20,
                        ignore_eos=True, return_token_ids=True)  # fmt: skip
            t0, ttft = time.time(), None
            try:
                if a.stream:
                    body.update(stream=True, stream_options=dict(include_usage=True))
                    parts, u = [], {}
                    with httpx.stream("POST", f"{a.url}/completions", json=body,
                                      timeout=httpx.Timeout(900, connect=60)) as r:  # fmt: skip
                        r.raise_for_status()
                        for line in r.iter_lines():
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            j = json.loads(line[6:])
                            if j.get("usage"):
                                u = j["usage"]
                            for c in j.get("choices") or []:
                                if ttft is None:
                                    ttft = time.time() - t0
                                parts.append(c.get("text") or "")
                    text = "".join(parts)
                else:
                    r = httpx.post(f"{a.url}/completions", json=body, timeout=httpx.Timeout(900, connect=60))
                    r.raise_for_status()
                    j = r.json()
                    text = j["choices"][0]["text"]
                    u = j.get("usage") or {}
                ok = True
            except Exception as e:  # noqa: BLE001
                ok, text, u = False, "", {}
                print(f"[soak] s{s} FAILED after {time.time() - t0:.1f} s at ctx {len(conv)}: {e!r}", flush=True)
            dt = time.time() - t0
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            with lock:
                stats["req"] += 1
                stats["fail"] += 0 if ok else 1
                stats["out_tok"] += u.get("completion_tokens", 0)
                stats["prompt_tok"] += u.get("prompt_tokens", 0)
                stats["cached"] += cached
                n = stats["req"]
            row = dict(t=t0, s=s, ok=ok, ctx=len(conv), out=u.get("completion_tokens"), cached=cached, dt=round(dt, 2))
            if ttft is not None:
                row["ttft"] = round(ttft, 3)
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            print(f"[soak] #{n} s{s} ctx {len(conv)} cached {cached} out {u.get('completion_tokens')} {dt:.1f} s "
                  f"{'ok' if ok else 'FAIL'}", flush=True)  # fmt: skip
            if not ok:
                return
            add = rng.randint(a.add_lo, a.add_hi)
            conv = conv + tok.encode(text, add_special_tokens=False).ids + doc[dpos : dpos + add]
            dpos += add


th = [threading.Thread(target=session, args=(s,)) for s in range(a.sessions)]
for t in th:
    t.start()
for t in th:
    t.join()
print(f"[soak] done: {json.dumps(stats)}", flush=True)
raise SystemExit(1 if stats["fail"] else 0)
