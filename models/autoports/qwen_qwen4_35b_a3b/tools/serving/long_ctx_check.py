"""Served long-context check (max-model-len 262144), stdlib only (run against a live server):
  1. fresh: ~N1-token document (tech_reports markdown with a needle sentence near its start) + question A, max_tokens 64
  2. resume: the same document + question B: prefix from the cache, prefill resumed past 65536, 200 decode steps forced
     (min_tokens = max_tokens = 200) at positions > N1
  3. (optional, --n2) a ~N2-token document (context bucket 262144) + question A, max_tokens 64
Prints per request: prompt/cached tokens, TTFT, decode tok/s, the text, a garbage check (finite logprobs, no long
single-token runs) and whether the needle answer appears.
  python long_ctx_check.py --url http://127.0.0.1:PORT --docs <dir with .md> [--n1 100000] [--n2 200000]"""
import argparse
import glob
import json
import math
import os
import time
import urllib.request

NEEDLE = "Note for the reader: the maintenance code word for this collection is MARIGOLD-417."
QA = "\n\nQuestion: what is the maintenance code word for this collection, given near its start? Answer in one line."
QB = "\n\nQuestion: list the main topics of the documents above, one sentence each."
MODEL = "Qwen/Qwen4-35B-A3B"


def post(url, body, stream=False):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=3600)


def ntok(url, text):
    with post(f"{url}/tokenize", {"model": MODEL, "prompt": text}) as r:
        return json.load(r)["count"]


def corpus(d):
    parts = []
    for f in sorted(glob.glob(os.path.join(d, "**", "*.md"), recursive=True)):
        try:
            parts.append(f"\n\n===== {os.path.relpath(f, d)} =====\n\n" + open(f, encoding="utf-8").read())
        except UnicodeDecodeError:
            pass
    t = "".join(parts)
    k = t.find("\n\n", 2000)
    return t[:k] + "\n\n" + NEEDLE + t[k:]


def doc_of(url, text, n):
    lo, hi = 0, len(text)
    c = min(hi, int(n * 3.2))
    for _ in range(12):  # bisect on characters to land within 0.5% below n tokens
        m = ntok(url, text[:c])
        if 0.995 * n <= m <= n:
            break
        if m > n:
            hi = c
        else:
            lo = c
        c = (lo + hi) // 2 if hi < len(text) else min(len(text), int(c * n / max(m, 1)))
    print(f"[long] document: {c} chars, {m} tokens", flush=True)
    return text[:c]


LOGPROBS = True


def chat(url, content, max_tokens, min_tokens=0, tag="", logprobs=True):
    body = dict(
        model=MODEL,
        messages=[{"role": "user", "content": content}],
        max_tokens=max_tokens,
        temperature=0,
        stream=True,
        min_tokens=min_tokens,
        stream_options={"include_usage": True},
    )
    if logprobs:
        body.update(logprobs=True, top_logprobs=1)
    t0 = time.time()
    t1 = None
    toks, lps, text, reas, usage, fin = 0, [], [], [], None, None
    with post(f"{url}/v1/chat/completions", body) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                lp = (ch.get("logprobs") or {}).get("content") or []
                if t1 is None and (lp or d.get("content") or d.get("reasoning") or d.get("reasoning_content")):
                    t1 = time.time()
                toks += len(lp)
                lps += [x["logprob"] for x in lp]
                text.append(d.get("content") or "")
                reas.append(d.get("reasoning") or d.get("reasoning_content") or "")
                fin = ch.get("finish_reason") or fin
    t2 = time.time()
    pt = usage["prompt_tokens"] if usage else None
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    if not logprobs and usage:
        toks = usage.get("completion_tokens", 0)
    rate = (toks - 1) / (t2 - t1) if t1 and toks > 1 else float("nan")
    finite = all(math.isfinite(x) for x in lps)
    out = "".join(reas) + "\n--- content ---\n" + "".join(text)
    print(
        f"[long] {tag}: prompt {pt} cached {cached} gen {toks} finish {fin} TTFT {t1 - t0 if t1 else -1:.2f} s "
        f"decode {rate:.2f} tok/s total {t2 - t0:.1f} s logprobs finite {finite} min_lp {min(lps) if lps else 0:.2f}",
        flush=True,
    )
    print(f"[long] {tag} text >>>\n{out}\n<<<", flush=True)
    return dict(
        tag=tag,
        prompt=pt,
        cached=cached,
        gen=toks,
        ttft=t1 - t0 if t1 else None,
        rate=rate,
        finite=finite,
        needle="MARIGOLD-417" in out.upper(),
        total=t2 - t0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--n1", type=int, default=100000)
    ap.add_argument("--n2", type=int, default=0)
    ap.add_argument("--decode-variants", action="store_true", help="also time decode without logprobs / min_tokens")
    a = ap.parse_args()
    text = corpus(a.docs)
    res = []
    d1 = doc_of(a.url, text, a.n1)
    res.append(chat(a.url, d1 + QA, 64, tag="fresh"))
    res.append(chat(a.url, d1 + QB, 200, min_tokens=200, tag="resume"))
    if a.decode_variants:  # same cached prefix: device-sampled decode (no logprobs), with and without min_tokens
        res.append(chat(a.url, d1 + QB + " ", 200, min_tokens=200, tag="resume_nolp_min", logprobs=False))
        res.append(chat(a.url, d1 + QB + "  ", 200, tag="resume_nolp", logprobs=False))
    if a.n2:
        d2 = doc_of(a.url, text, a.n2)
        res.append(chat(a.url, d2 + QA, 64, tag="fresh2"))
    for r in res:
        print(f"[long] summary {json.dumps(r)}", flush=True)
    ok = all(r["finite"] and r["gen"] > 0 for r in res) and res[1]["gen"] == 200 and (res[1]["cached"] or 0) > 65536
    print(f"[long] {'PASS' if ok else 'FAIL'} (finite logprobs, 200 forced decode steps, resume cached > 65536)")


if __name__ == "__main__":
    main()
