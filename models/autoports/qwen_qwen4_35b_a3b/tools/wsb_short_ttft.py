#!/usr/bin/env python
"""Workstream B short-prompt TTFT on an idle server: --reps distinct prompts (no prefix-cache hit) per length, streaming,
max_tokens 1; prints the median / p90 client TTFT per length (localhost: ~ server-side + a few ms).

  python tools/wsb_short_ttft.py --lens 150,700,2000 --reps 10 [--out x.json]
"""
import argparse
import glob
import json
import os
import time

import httpx
import numpy as np
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--url", default=os.environ.get("URL", "http://127.0.0.1:8000/v1"))
ap.add_argument("--model", default=os.environ.get("MODEL_NAME", "Qwen/Qwen4-35B-A3B"))
ap.add_argument("--src", default="/home/ubuntu/bringup/tt-metal")
ap.add_argument("--lens", default="150,700,2000")
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--out", default="")
a = ap.parse_args()
tok = Tokenizer.from_file(
    sorted(
        glob.glob("/home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json")
    )[-1]
)
ids = []
for f in sorted(glob.glob(f"{a.src}/models/**/*.py", recursive=True)):
    if len(ids) > 400000:
        break
    ids += tok.encode(open(f, errors="ignore").read(), add_special_tokens=False).ids
res, off = {}, 0
for n in [int(x) for x in a.lens.split(",")]:
    tt = []
    for r in range(a.reps + 1):  # rep 0: warm-up (compile / first use of the bucket), not counted
        p = ids[off : off + n]
        off += n + 7
        body = dict(model=a.model, prompt=p, max_tokens=1, temperature=0.0, stream=True)
        t0 = time.time()
        with httpx.stream("POST", f"{a.url}/completions", json=body, timeout=600) as rs:
            for line in rs.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]" and json.loads(line[6:]).get("choices"):
                    break
        if r:
            tt.append(time.time() - t0)
    res[n] = tt
    print(
        f"[short_ttft] {n} tok: median {np.median(tt):.3f} s  p90 {np.percentile(tt, 90):.3f} s  (n={len(tt)})",
        flush=True,
    )
if a.out:
    json.dump(res, open(a.out, "w"))
