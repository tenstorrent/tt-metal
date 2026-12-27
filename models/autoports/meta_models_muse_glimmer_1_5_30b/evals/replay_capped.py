# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""What did a reply hold that the tool parser left out? Continues one served conversation from the last words the client saw, N times with
fixed seeds, and keeps the raw text and token ids.
python replay_capped.py IDS.json REPLY.json OUT.json --tokenizer DIR [--first SEED] [--n 8] [--users 4] [--max 12000] [--force FILE] [--cold]
IDS: the prompt's token ids; REPLY: {"reply": the message the client got}; --force: text put behind it, to ask what follows a rare start;
--cold: the first seed once more after /reset_prefix_cache: equal ids show that what the cache held was right."""
import argparse, collections, concurrent.futures as cf, json, time, urllib.request
from transformers import AutoTokenizer

a = argparse.ArgumentParser(); a.add_argument("ids"); a.add_argument("reply"); a.add_argument("out"); a.add_argument("--tokenizer", required=True)
a.add_argument("--port", type=int, default=8000); a.add_argument("--first", type=int, default=0); a.add_argument("--n", type=int, default=8)
a.add_argument("--users", type=int, default=4); a.add_argument("--max", type=int, default=12000); a.add_argument("--force"); a.add_argument("--cold", action="store_true"); a = a.parse_args()
tok, m = AutoTokenizer.from_pretrained(a.tokenizer), json.load(open(a.reply))["reply"]
known = " to=self<|message|>" + m["reasoning"] + "<|eom|><|start|>assistant to=commentary<|message|>" + m["content"] + "<|eom|><|start|>assistant to=bash<|message|>"
known += open(a.force).read() if a.force else ""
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


out = [ask(a.first)]  # alone: the others then find the prompt in the cache
with cf.ThreadPoolExecutor(a.users) as ex:
    out += ex.map(ask, range(a.first + 1, a.first + a.n))
if a.cold:
    post("/reset_prefix_cache", {})
    print("the first seed with the prefix cached and cold:", "same ids" if ask(a.first)["ids"] == out[0]["ids"] else "DIFFERENT")
json.dump(dict(prompt_tokens=len(ids), known=known, replies=out), open(a.out, "w"))
n = sorted(len(r["ids"]) for r in out)
closed = sum("</atem:invoke>" in r["text"] for r in out)
print(f"REPLAY {len(out)} replies of {n[0]} to {n[-1]} tokens, median {n[len(n) // 2]}; {closed} hold a complete call, {sum(r['finish'] == 'length' for r in out)} reached the cap of {a.max}, {sum(period(r['ids']) > 0 for r in out)} end in a loop")
for r in [r for r in out if r["finish"] == "length" or "</atem:invoke>" not in r["text"] or len(r["ids"]) > 3 * n[len(n) // 2]][:12] or out[:2]:
    print(f"seed {r['seed']}: {len(r['ids'])} tokens, {r['finish']}, {len(r['ids']) / r['seconds']:.0f} tokens/s, period of the end {period(r['ids'])}, "
          f"commonest {collections.Counter(r['ids']).most_common(2)}\n   start {r['text'][:300]!r}\n   end {r['text'][-200:]!r}")
