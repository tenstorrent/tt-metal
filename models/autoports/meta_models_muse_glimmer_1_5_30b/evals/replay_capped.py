# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""What did a reply hold that the tool parser left out? Continues one served conversation from the last words the client saw, N times with
fixed seeds, and keeps the raw text and token ids. python replay_capped.py IDS.json REPLY.json OUT.json [--port P] [--n 8] [--max 12000]
IDS: the prompt's token ids; REPLY: {"reply": the message the client got}. Seed 0 is asked twice, with its prefix cached and after
/reset_prefix_cache: equal ids show that what the cache held was right."""
import argparse, collections, concurrent.futures as cf, json, time, urllib.request
from transformers import AutoTokenizer

a = argparse.ArgumentParser(); a.add_argument("ids"); a.add_argument("reply"); a.add_argument("out"); a.add_argument("--tokenizer", required=True)
a.add_argument("--port", type=int, default=8000); a.add_argument("--n", type=int, default=8); a.add_argument("--max", type=int, default=12000); a = a.parse_args()
tok, m = AutoTokenizer.from_pretrained(a.tokenizer), json.load(open(a.reply))["reply"]
known = " to=self<|message|>" + m["reasoning"] + "<|eom|><|start|>assistant to=commentary<|message|>" + m["content"] + "<|eom|><|start|>assistant to=bash<|message|>"
ids = json.load(open(a.ids)) + tok(known, add_special_tokens=False).input_ids


def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=3600).read()


def ask(seed):
    t = time.time()
    r = json.loads(post("/v1/completions", dict(model="meta-models/Muse-Glimmer-1.5-30B", prompt=ids, max_tokens=a.max, temperature=1.0, top_p=0.95, top_k=64, seed=seed,
                                               skip_special_tokens=False, return_token_ids=True)))
    c = r["choices"][0]
    return dict(seed=seed, ids=c["token_ids"], text=c["text"], finish=c["finish_reason"], seconds=time.time() - t)


def period(x):
    """the shortest p so that the last 600 tokens repeat with period p, or 0"""
    t = x[-600:]
    return next((p for p in range(1, 200) if len(t) == 600 and t[p:] == t[:-p]), 0)


out = [ask(0)]
with cf.ThreadPoolExecutor(4) as ex:
    out += ex.map(ask, range(1, a.n))
post("/reset_prefix_cache", {})
cold = ask(0)
print("seed 0 with the prefix cached and cold:", "same ids" if cold["ids"] == out[0]["ids"] else "DIFFERENT")
json.dump(dict(prompt_tokens=len(ids), known=known, replies=out, cold=cold), open(a.out, "w"))
for r in out:
    print(f"seed {r['seed']}: {len(r['ids'])} tokens, {r['finish']}, {len(r['ids']) / r['seconds']:.0f} tokens/s, period of the end {period(r['ids'])}, "
          f"commonest {collections.Counter(r['ids']).most_common(2)}\n   start {r['text'][:300]!r}\n   end {r['text'][-200:]!r}")
