#!/usr/bin/env python
"""One long-context request against a live server (serve_run.sh EVAL_CMD): a needle-in-a-haystack chat prompt of about
--tokens tokens (filler: this checkout's own text files, in a fixed order; a pass phrase planted at --depth), streamed.
Reports prompt tokens (server usage), TTFT, decode tok/s (tokens after the first / time after the first), the answer
and whether it contains the pass phrase. Writes one json line to --out.

  python tools/long_request.py --url http://127.0.0.1:8000/v1 --model Qwen/Qwen4-35B-A3B --tokens 1040000
"""
import argparse
import glob
import json
import os
import random
import time

import httpx
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--url", default=os.environ.get("URL", "http://127.0.0.1:8000/v1"))
ap.add_argument("--model", default=os.environ.get("MODEL_NAME", "Qwen/Qwen4-35B-A3B"))
ap.add_argument("--tokens", type=int, default=1040000, help="prompt size (tokenizer count of the user text)")
ap.add_argument("--depth", type=float, default=0.1, help="where the pass phrase goes (fraction of the filler)")
ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--thinking", action="store_true", help="leave thinking on (default: enable_thinking false)")
ap.add_argument("--tokenizer", default=None, help="tokenizer.json (default: the HF snapshot's tokenizer-compat)")
ap.add_argument("--src", default="/home/ubuntu/bringup/tt-metal", help="filler: text files under this tree")
ap.add_argument("--out", default="long_request.jsonl")
ap.add_argument("--timeout", type=float, default=4 * 3600)
a = ap.parse_args()

tokp = (
    a.tokenizer
    or sorted(
        glob.glob(
            os.path.expanduser(
                "/home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json"
            )
        )
    )[-1]
)
tok = Tokenizer.from_file(tokp)

# filler: markdown / python files of the checkout, sorted (deterministic), each prefixed by its path
files = sorted(glob.glob(f"{a.src}/**/*.md", recursive=True)) + sorted(
    glob.glob(f"{a.src}/models/**/*.py", recursive=True)
)
parts, n = [], 0
for f in files:
    try:
        t = open(f, errors="ignore").read()
    except OSError:
        continue
    if not t.strip():
        continue
    seg = f"\n\n===== file {os.path.relpath(f, a.src)} =====\n{t}"
    k = len(tok.encode(seg, add_special_tokens=False).ids)
    if n + k > a.tokens:
        break
    parts.append(seg)
    n += k
rng = random.Random(7)
words = ["amber", "falcon", "quartz", "meadow", "copper", "lantern", "harbor", "violet", "summit", "willow"]
phrase = "-".join(rng.choice(words) for _ in range(4)) + f"-{rng.randint(100, 999)}"
needle = f"\n\nIMPORTANT NOTE: the secret pass phrase is {phrase}. Remember it.\n\n"
at = int(len(parts) * a.depth)
parts.insert(at, needle)
question = (
    "\n\nThe text above is a large collection of source files. Somewhere in it there is a secret pass phrase. "
    "Reply with the pass phrase only, then one sentence naming any one file path that appears in the text."
)
user = "".join(parts) + question
n_user = len(tok.encode(user, add_special_tokens=False).ids)
print(f"[long] files {len(parts) - 1}, user text {n_user} tokens, needle at part {at}, phrase {phrase}", flush=True)

body = dict(
    model=a.model,
    messages=[{"role": "user", "content": user}],
    max_tokens=a.max_tokens,
    temperature=0.0,
    stream=True,
    stream_options={"include_usage": True},
)
if not a.thinking:
    body["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
t0 = time.time()
first, last, ntok, text, reason, usage, finish = None, None, 0, "", "", None, None
with httpx.Client(timeout=httpx.Timeout(a.timeout, connect=60)) as c:
    with c.stream("POST", f"{a.url}/chat/completions", json=body) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    now = time.time()
                    first = first or now
                    last = now
                    ntok += 1
                    text += d.get("content") or ""
                    reason += d.get("reasoning_content") or d.get("reasoning") or ""
                finish = ch.get("finish_reason") or finish
t1 = time.time()
gen = (usage or {}).get("completion_tokens", ntok)
res = dict(
    prompt_tokens=(usage or {}).get("prompt_tokens"),
    user_text_tokens=n_user,
    ttft_s=round(first - t0, 2) if first else None,
    decode_tok_s=round((gen - 1) / (last - first), 2) if first and last and last > first else None,
    completion_tokens=gen,
    total_s=round(t1 - t0, 2),
    finish=finish,
    phrase=phrase,
    found=phrase in text or phrase in reason,
    answer=text[:2000],
    reasoning=reason[:2000],
)
print(json.dumps(res, indent=1), flush=True)
open(a.out, "a").write(json.dumps(res) + "\n")
print("PASS" if res["found"] else "FAIL (pass phrase not in the answer)")
