#!/usr/bin/env python3
"""Prefill phase trace client (v4): cold ~66k prompts x2 with tail-only off, x2 on (flag file /tmp/qwen4_tail_only, needs QWEN4_PREFILL_TRACE=1 on the server), a mid-size prefix-hit pair off/on.
Each request greedy, max_tokens 48; prints status, prompt_tokens, cached_tokens, elapsed, text head.  Usage: client.py URL OUT.json [tokens=66000]"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_spec_client_v1 as V1  # noqa: E402

url, out = sys.argv[1], sys.argv[2]
target = int(sys.argv[3]) if len(sys.argv) > 3 else 66000
FLAG = "/tmp/qwen4_tail_only"
SYL = ["ka", "to", "mi", "re", "su", "lo", "an", "el", "or", "vi", "da", "pe", "ni", "zu", "ba", "fo"]


def words(seed, n):
    r = random.Random(seed)
    return " ".join("".join(r.choice(SYL) for _ in range(r.randint(1, 3))) for _ in range(n))


def ask(text):
    return V1.chat(url, text + "\n\nQuestion: repeat the first word of the text above, then count to five.", 48)


def mk(nonce, nw, seed):
    return f"Document {nonce}. " + words(seed, nw)


res = []


def run(label, text, tail):
    (os.path.exists(FLAG) and tail is False) and os.remove(FLAG)
    if tail:
        open(FLAG, "w").close()
    r = ask(text)
    r["label"], r["tail_only"] = label, bool(tail)
    res.append(r)
    print(
        f"{label:14s} tail={int(bool(tail))} st={r['status']} prompt={r['prompt_tokens']} cached={r['cached_tokens']} {r['elapsed_s']}s out={r['content'][:60]!r}",
        flush=True,
    )
    return r


run("calib", mk("c", 3000, 1), False)
tpw = res[0]["prompt_tokens"] / 3000
nw = int(target / tpw)
print(f"tokens/word {tpw:.3f} -> {nw} words for ~{target}", flush=True)
body = words(
    7, nw
)  # identical body for every cold request: only the nonce at the start changes the page keys (hit = 0)
for lab, nonce, tail in [
    ("cold_off_1", "a1", False),
    ("cold_off_2", "a2", False),
    ("cold_on_1", "b1", True),
    ("cold_on_2", "b2", True),
]:
    run(lab, f"Document {nonce}. " + body, tail)
mw = int(12000 / tpw)
mid = words(11, mw)
run("mid_off_cold", "Document m1. " + mid, False)
run("mid_off_hit", "Document m1. " + mid + " " + words(12, int(2000 / tpw)), False)
mid2 = words(13, mw)
run("mid_on_cold", "Document m2. " + mid2, True)
run("mid_on_hit", "Document m2. " + mid2 + " " + words(14, int(2000 / tpw)), True)
os.path.exists(FLAG) and os.remove(FLAG)
json.dump(res, open(out, "w"), indent=1)
ok = all(r["status"] == 200 for r in res)
print("STEP prefill_trace", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 8)
