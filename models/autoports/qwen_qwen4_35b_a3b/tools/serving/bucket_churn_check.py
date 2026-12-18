"""Decode-bucket churn check (stdlib client): users join and leave so the decode batch goes 2 -> 5 -> 1 while the
first request is still generating (buckets 2 -> 8 -> 1 with QWEN4_DECODE_BUCKETS=1,2,4,8,16,32). Greedy; each
request is then re-run alone and its text compared with the churned run (identical, or the first differing token
index: batch composition changes MoE numerics, SERVING_NOTES 7.2.2). Prints every text for reading.
  python bucket_churn_check.py --url http://127.0.0.1:PORT"""
import argparse
import json
import threading
import time
import urllib.request

MODEL = "Qwen/Qwen4-35B-A3B"
JOBS = [  # (start delay s, max_tokens, prompt)
    (0.0, 700, "Explain step by step how a hash table handles collisions, with a short Python example."),
    (0.0, 260, "Write a short story (about 150 words) about a lighthouse keeper who finds a message in a bottle."),
    (6.0, 120, "List five prime numbers greater than 100 and explain how you checked one of them."),
    (6.0, 120, "What is the capital of Australia, and why is it not Sydney? Answer in three sentences."),
    (6.0, 120, "Translate 'good morning, how are you?' into French, Spanish and German."),
]


def run(url, mt, prompt):
    body = dict(
        model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=mt, temperature=0, return_token_ids=True
    )
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        x = json.load(r)
    ch = x["choices"][0]
    m = ch["message"]
    return dict(
        text=(m.get("reasoning") or m.get("reasoning_content") or "")
        + "\n--- content ---\n"
        + (m.get("content") or ""),
        ids=ch.get("token_ids") or [],
        fin=ch["finish_reason"],
        t0=t0,
        t1=time.time(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    a = ap.parse_args()
    res = [None] * len(JOBS)
    T0 = time.time()

    def job(i):
        d, mt, p = JOBS[i]
        time.sleep(d)
        res[i] = run(a.url, mt, p)

    th = [threading.Thread(target=job, args=(i,)) for i in range(len(JOBS))]
    for x in th:
        x.start()
    for x in th:
        x.join()
    for i, r in enumerate(res):
        print(
            f"[churn] req {i}: {r['t0'] - T0:.1f}-{r['t1'] - T0:.1f} s, {len(r['ids'])} tokens, finish {r['fin']}",
            flush=True,
        )
    order = sorted(range(len(JOBS)), key=lambda i: res[i]["t1"])
    print(
        f"[churn] finish order {order}; req 0 alone after {res[order[-2]]['t1'] - T0:.1f} s "
        f"(ends {res[0]['t1'] - T0:.1f} s)",
        flush=True,
    )
    same = 0
    for i, (d, mt, p) in enumerate(JOBS):
        solo = run(a.url, mt, p)
        r = res[i]
        k = next((j for j, (x, y) in enumerate(zip(r["ids"], solo["ids"])) if x != y), None)
        eq = k is None and len(r["ids"]) == len(solo["ids"])
        same += eq
        print(
            f"[churn] req {i} churned vs solo: {'identical' if eq else f'first differ at token {k}'} "
            f"({len(r['ids'])}/{len(solo['ids'])})",
            flush=True,
        )
        print(f"[churn] req {i} text >>>\n{r['text']}\n<<<", flush=True)
        if not eq:
            print(f"[churn] req {i} solo text >>>\n{solo['text']}\n<<<", flush=True)
    print(f"[churn] done: {same}/{len(JOBS)} identical to solo")


if __name__ == "__main__":
    main()
