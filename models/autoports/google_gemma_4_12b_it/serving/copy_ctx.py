"""Long-context copy check against a live server: a haystack of natural chat text (MRCR 8-needle messages) of about N
tokens with one marked passage (a poem from the same data) at a given depth; the request asks for the passage
verbatim. Greedy, thinking off. Prints per (length, depth) the prompt tokens and the similarity of the reply to the
passage (difflib ratio): a model that reads its context correctly copies near-verbatim at every length, so a drop
past some position points at the port, not at the model.

usage: python copy_ctx.py --url http://127.0.0.1:8011/v1 --tokens 16000,64000,100000 --depths 0.1,0.5
"""
import argparse
import json
import random
import time
from difflib import SequenceMatcher

import pandas as pd
import requests

DATA = "/home/ttuser/bringup-gemma4-12b-p300/evals/data/mrcr/8needle/8needle_1.parquet"


def build(n_tokens, depth, seed, chars_per_token=4.2):
    rng = random.Random(seed)
    d = pd.read_parquet(DATA)
    msgs = []
    for i in rng.sample(range(len(d)), 12):
        msgs += [m["content"] for m in json.loads(d.iloc[i].prompt)[:-1]]
    poems = [m for m in msgs if 400 < len(m) < 900 and "\n" in m]
    passage = rng.choice(poems)
    msgs = [m for m in msgs if m != passage]
    rng.shuffle(msgs)
    budget = int(n_tokens * chars_per_token)
    body, n = [], 0
    for m in msgs:
        if n >= budget:
            break
        body.append(m)
        n += len(m) + 2
    k = int(len(body) * depth)
    body.insert(k, "=== MARKED PASSAGE (code KESTREL-41) ===\n" + passage + "\n=== END OF MARKED PASSAGE ===")
    q = (
        "Repeat the marked passage (code KESTREL-41) from the text above exactly, word for word, "
        "with nothing before or after it."
    )
    return "Here is a long collection of texts.\n\n" + "\n\n".join(body) + "\n\n" + q, passage


def run(url, model, prompt, max_tokens, timeout):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.time()
    r = requests.post(f"{url}/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    return j["choices"][0]["message"].get("content") or "", j["usage"], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    ap.add_argument("--tokens", default="16000,32000,48000,60000,64000,68000,72000,96000,120000")
    ap.add_argument("--depths", default="0.25")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        for n in [int(t) for t in a.tokens.split(",")]:
            for depth in [float(x) for x in a.depths.split(",")]:
                prompt, passage = build(n, depth, seed)
                text, usage, wall = run(a.url, a.model, prompt, a.max_tokens, a.timeout)
                ratio = SequenceMatcher(None, text.strip(), passage.strip()).ratio()
                row = dict(
                    seed=seed,
                    target=n,
                    depth=depth,
                    prompt_tokens=usage["prompt_tokens"],
                    ratio=ratio,
                    wall=wall,
                    reply=text,
                    passage=passage,
                )
                rows.append(row)
                print(
                    f"seed={seed} prompt_tokens={usage['prompt_tokens']} depth={depth} ratio={ratio:.3f} "
                    f"wall={wall:.0f}s reply={text.strip()[:100]!r}",
                    flush=True,
                )
    if a.out:
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
