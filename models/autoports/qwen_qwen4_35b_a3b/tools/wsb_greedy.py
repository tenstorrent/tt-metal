#!/usr/bin/env python
"""Workstream B served greedy probe: a few fixed prompts (raw token ids of this checkout's docs, deterministic) at
temperature 0, --n tokens each; writes {name: token ids} to --out and, with --ref (an earlier --out), prints per prompt
whether the greedy tokens match and the first differing position. A cheap cross-build check, not a numerics gate.

  python tools/wsb_greedy.py --out a.json [--ref b.json]
"""
import argparse
import glob
import json
import os

import httpx
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--url", default=os.environ.get("URL", "http://127.0.0.1:8000/v1"))
ap.add_argument("--model", default=os.environ.get("MODEL_NAME", "Qwen/Qwen4-35B-A3B"))
ap.add_argument("--src", default="/home/ubuntu/bringup/tt-metal")
ap.add_argument("--lens", default="200,2000,32000,131000")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--out", required=True)
ap.add_argument("--ref", default="")
a = ap.parse_args()

tokp = sorted(
    glob.glob("/home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json")
)[-1]
tok = Tokenizer.from_file(tokp)
lens = [int(x) for x in a.lens.split(",")]
ids = []
for f in sorted(glob.glob(f"{a.src}/models/autoports/**/*.md", recursive=True)) + sorted(
    glob.glob(f"{a.src}/docs/**/*.md", recursive=True)
):
    if len(ids) >= max(lens):
        break
    ids += tok.encode(open(f, errors="ignore").read(), add_special_tokens=False).ids
res = {}
for n in lens:
    body = dict(model=a.model, prompt=ids[:n], max_tokens=a.n, temperature=0.0, ignore_eos=True, return_token_ids=True)
    j = httpx.post(f"{a.url}/completions", json=body, timeout=httpx.Timeout(1800, connect=60)).json()
    c = j["choices"][0]
    res[f"p{n}"] = c.get("token_ids") or tok.encode(c["text"], add_special_tokens=False).ids
    print(f"[greedy] p{n}: {c['text'][:80]!r}", flush=True)
json.dump(res, open(a.out, "w"))
if a.ref and os.path.exists(a.ref):
    ref = json.load(open(a.ref))
    for k, v in res.items():
        r = ref.get(k)
        if r is None:
            continue
        d = next((i for i, (x, y) in enumerate(zip(v, r)) if x != y), None)
        print(f"[greedy] {k}: {'MATCH' if d is None else f'differs from token {d}'} ({len(v)} tokens)", flush=True)
