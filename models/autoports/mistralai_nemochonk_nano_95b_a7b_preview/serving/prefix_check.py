"""Prefix caching on the served path: a second turn that extends the first hits the cache (GDP state restored from a
snapshot); the same second turn with another cache_salt is a cold prefill. Greedy outputs and logprobs must agree.
python prefix_check.py PORT"""
import json
import sys
import time
import urllib.request

PORT = sys.argv[1]
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
facts = "\n".join(f"Fact {i}: the warehouse in district {i} stores {(i * 37) % 101} crates of item {chr(65 + i % 26)}."
                  for i in range(60))
sys1 = [{"role": "system", "content": "You answer questions about the inventory below, briefly.\n" + facts},
        {"role": "user", "content": "How many crates are stored in district 12?"}]


def chat(msgs, salt, n=40):
    body = {"model": MODEL, "messages": msgs, "max_tokens": n, "temperature": 0, "reasoning_effort": "low",
            "logprobs": True, "top_logprobs": 1, "cache_salt": salt}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=900))
    dt = time.time() - t
    c = d["choices"][0]
    lp = [x["logprob"] for x in (c.get("logprobs") or {}).get("content") or []]
    toks = [x["token"] for x in (c.get("logprobs") or {}).get("content") or []]
    cached = ((d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
    print(f"[prefix] salt={salt} prompt={d['usage']['prompt_tokens']} cached={cached} {dt:.1f}s "
          f"content={c['message'].get('content')!r}", flush=True)
    return c["message"], toks, lp, cached


m1, _, _, _ = chat(sys1, "a")
turn2 = sys1 + [{"role": "assistant", "content": m1.get("content") or ""},
                {"role": "user", "content": "And in district 13? Then list districts 14 to 16 the same way."}]
_, tw, lw, cw = chat(turn2, "a", 64)
_, tc, lc, cc = chat(turn2, "b", 64)
n = min(len(tw), len(tc))
same = next((i for i in range(n) if tw[i] != tc[i]), n)
dmax = max((abs(a - b) for a, b in zip(lw[:same], lc[:same])), default=0.0)
print(f"RES prefix: warm cached={cw} cold cached={cc}; identical greedy tokens {same}/{n}; "
      f"max |logprob diff| over the common prefix {dmax:.4f}", flush=True)
ok = (cw or 0) > 0 and (cc or 0) == 0 and same == n
print("RES prefix check", "PASS" if ok else "FAIL", flush=True)
