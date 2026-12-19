#!/usr/bin/env python3
"""Greedy on the device sampler vs greedy on the host sampler, same request (stdlib only, against the served model).

A request with logprobs makes vLLM sample its whole decode batch on the host (from the device logits); without, the
device sampler picks the token. Both are greedy (temperature 0), so the ids must agree unless the two break ties (or
round the logits) differently. Runs each of N prompts both ways, alone, and reports the first differing position and,
from the host run's logprobs, the gap between the top two candidates there.
usage: host_device_greedy.py --url http://127.0.0.1:8011 --model NAME [--n 6] [--out-len 2000] [--prompt-len 200]
"""
import argparse
import json
import random
import urllib.request


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def gen(a, ids, n, logprobs):
    body = {
        "model": a.model,
        "prompt": ids,
        "max_tokens": n,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    if logprobs:
        body["logprobs"] = 2
    c = post(a.url + "/v1/completions", body)["choices"][0]
    return c["token_ids"], c.get("logprobs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out-len", type=int, default=2000)
    ap.add_argument("--prompt-len", type=int, default=200)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    base = "The history of science is the study of the development of science and scientific knowledge. " * 40
    ids = post(a.url + "/tokenize", {"model": a.model, "prompt": base})["tokens"]
    diffs = 0
    for k in range(a.n):
        s = rng.randrange(0, max(1, len(ids) - a.prompt_len))
        p = ids[s : s + a.prompt_len]
        p = [p[0]] + [rng.randrange(1000, 30000)] + p[2:]  # a different prompt each time
        dev, _ = gen(a, p, a.out_len, False)
        host, lp = gen(a, p, a.out_len, True)
        fd = next((i for i, (x, y) in enumerate(zip(dev, host)) if x != y), None)
        info = ""
        if fd is not None:
            diffs += 1
            top = (lp or {}).get("top_logprobs") or []
            if fd < len(top) and top[fd]:
                vals = sorted(top[fd].values(), reverse=True)
                info = f" host top-2 logprobs there {vals[:2]} (gap {vals[0] - vals[1]:.4f})" if len(vals) > 1 else ""
        print(f"prompt {k}: first difference device vs host greedy at {fd}{info}", flush=True)
    print(json.dumps({"prompts": a.n, "differing": diffs}))


if __name__ == "__main__":
    main()
