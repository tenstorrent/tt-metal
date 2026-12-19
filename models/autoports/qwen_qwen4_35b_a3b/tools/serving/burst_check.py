"""Served B=32 burst check (stdlib client): N distinct prompts sent at once (decode bucket 32 with N > 8), greedy,
max_tokens each, device-sampled (no logprobs). Per request: finish reason, tokens, a repetition score (share of
distinct token 4-grams; a loop drives it toward 0) and the opening text for reading. Prints aggregate tok/s and the
server's preemption counter before and after. Fails (exit 1) on a request error, an empty reply, or a 4-gram
distinct share below --min-distinct.
  python burst_check.py --url http://127.0.0.1:PORT [--n 28] [--max-tokens 500]"""
import argparse
import json
import re
import sys
import threading
import time
import urllib.request

MODEL = "Qwen/Qwen4-35B-A3B"
TOPICS = [
    "how a hash table handles collisions",
    "why the sky is blue",
    "how TCP congestion control works",
    "the causes of the French Revolution",
    "how vaccines train the immune system",
    "the difference between a process and a thread",
    "how photosynthesis stores energy",
    "what a Fourier transform does",
    "how a bill becomes law in the United States",
    "why ice floats on water",
    "how public-key cryptography works",
    "the plot of Hamlet",
    "how a transistor switches",
    "what causes the seasons on Earth",
    "how garbage collection works in Java",
    "the rules of chess castling",
    "how a refrigerator moves heat",
    "why the Roman Empire split in two",
    "how gradient descent trains a neural network",
    "how plate tectonics forms mountains",
    "the water cycle",
    "how a compiler turns source code into machine code",
    "what inflation is and how central banks fight it",
    "how bees communicate the location of flowers",
    "how GPS determines a position",
    "the history of the printing press",
    "how DNA replication works",
    "how a binary search works, with an example",
    "why prime numbers matter in cryptography",
    "how an electric motor turns",
    "how black holes form",
    "the main ideas of stoic philosophy",
]


def metric(url, name):
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=30) as r:
            for line in r.read().decode().splitlines():
                if line.startswith(name):
                    return float(line.rsplit(" ", 1)[1])
    except Exception as e:  # noqa: BLE001
        print(f"[burst] metrics unavailable: {e}")
    return None


def run(url, mt, prompt):
    body = dict(
        model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=mt, temperature=0, return_token_ids=True
    )
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        x = json.load(r)
    ch = x["choices"][0]
    m = ch["message"]
    text = (m.get("reasoning") or m.get("reasoning_content") or "") + " | " + (m.get("content") or "")
    return dict(text=text, ids=ch.get("token_ids") or [], fin=ch["finish_reason"], t=time.time() - t0, usage=x["usage"])


def distinct4(ids):
    g = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    return len(set(g)) / len(g) if g else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--n", type=int, default=28)
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--min-distinct", type=float, default=0.5)
    a = ap.parse_args()
    pre0 = metric(a.url, "vllm:num_preemptions_total")
    res, err = [None] * a.n, [None] * a.n

    def job(i):
        try:
            res[i] = run(a.url, a.max_tokens, f"Explain {TOPICS[i % len(TOPICS)]} in a few paragraphs.")
        except Exception as e:  # noqa: BLE001
            err[i] = repr(e)

    T0 = time.time()
    th = [threading.Thread(target=job, args=(i,)) for i in range(a.n)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    wall = time.time() - T0
    pre1 = metric(a.url, "vllm:num_preemptions_total")
    bad, gen = 0, 0
    for i in range(a.n):
        if err[i] or res[i] is None:
            print(f"[burst] req {i} ERROR {err[i]}")
            bad += 1
            continue
        r = res[i]
        d4 = distinct4(r["ids"])
        n = r["usage"]["completion_tokens"]
        gen += n
        ok = n > 0 and d4 >= a.min_distinct
        bad += 0 if ok else 1
        head = re.sub(r"\s+", " ", r["text"])[:220]
        print(
            f"[burst] req {i} {'ok' if ok else 'BAD'} fin {r['fin']} tokens {n} distinct4 {d4:.2f} {r['t']:.1f} s :: {head}"
        )
    print(
        f"[burst] {a.n} requests, {gen} tokens in {wall:.1f} s = {gen / wall:.1f} tok/s aggregate; "
        f"preemptions {pre0} -> {pre1}; bad {bad}"
    )
    if pre0 is not None and pre1 is not None and pre1 > pre0:
        print("[burst] NOTE preemptions during the burst")
    print("[burst] PASS" if bad == 0 else "[burst] FAIL")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
