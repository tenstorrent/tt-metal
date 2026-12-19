"""Full-context served check: one request of ~N prompt tokens (numbered filler lines, one planted fact near the start),
asking for the fact at the end; prints prompt tokens, TTFT, decode ms/token and whether the answer holds the fact.

usage: python long_ctx.py --url http://127.0.0.1:8011/v1 --tokens 250000 [--depth 0.1] [--model google/gemma-4-12B-it]
"""
import argparse
import json
import random
import time

import requests

COLORS = ["red", "blue", "green", "amber", "violet", "silver", "olive", "teal", "coral", "ivory", "black", "white"]
THINGS = ["box", "jar", "crate", "bag", "case", "drum", "tin", "bin", "chest", "basket"]


def build(n_tokens, depth, seed=0, tok_per_line=18.1):
    rng = random.Random(seed)
    n = int(n_tokens / tok_per_line)
    lines = [
        f"Record {i}: the {rng.choice(THINGS)} on shelf {rng.randint(1, 999)} is {rng.choice(COLORS)}."
        for i in range(n)
    ]
    code = rng.randint(100000, 999999)
    lines.insert(int(n * depth), f"Important: the access code for the north gate is {code}.")
    body = "\n".join(lines)
    q = "What is the access code for the north gate? Answer with the number only."
    return f"Here is a long inventory log.\n\n{body}\n\n{q}", str(code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    ap.add_argument("--tokens", type=int, default=250000)
    ap.add_argument("--depth", type=float, default=0.1)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    prompt, code = build(a.tokens, a.depth)
    body = {
        "model": a.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": a.max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.time()
    ttft, text, usage, n_chunks, t_last = None, "", None, 0, None
    with requests.post(f"{a.url}/chat/completions", json=body, stream=True, timeout=a.timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    text += piece
                    n_chunks += 1
                    t_last = time.time()
    pt = usage["prompt_tokens"] if usage else None
    ct = usage["completion_tokens"] if usage else None
    dec = (t_last - t0 - ttft) / max(1, ct - 1) * 1e3 if (ct and ttft and t_last) else float("nan")
    ok = code in text
    print(f"prompt_tokens={pt} completion_tokens={ct} TTFT={ttft:.1f}s decode={dec:.1f} ms/token depth={a.depth}")
    print(f"answer={text.strip()[:200]!r} expected={code} -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
