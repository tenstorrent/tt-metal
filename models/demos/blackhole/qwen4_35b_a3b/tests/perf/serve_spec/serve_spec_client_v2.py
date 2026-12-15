#!/usr/bin/env python3
"""serve_spec_client_v2.py (K-S, KS_B8_B16_SERVE.md, D-759): v1's text steps for any B.  Stdlib only; reuses v1 (and through it s2_client) unchanged.
  textn --lanes N   N short greedy chat requests at once (one per lane of the B = N server; 8 / 16 distinct prompts: the first four are v1's), thinking off, max_tokens n
  prefix | metrics  v1's, unchanged
Same exit codes / 'STEP' line / verdict rule as v1."""
import argparse
import json
import sys
import threading

import serve_spec_client_v1 as V1

EXTRA = [
    "Give a short recipe for pancakes with quantities.",
    "What is the difference between a process and a thread? Answer in four sentences.",
    "Write a haiku about winter, then explain its imagery in one sentence.",
    "Convert 72 degrees Fahrenheit to Celsius and show the formula.",
    "Name five uses of the binary search algorithm with one line each.",
    "Describe how a bill becomes law in a parliamentary system, briefly.",
    "Write a SQL query that returns the top three customers by total order value.",
    "Summarize the plot of Romeo and Juliet in five sentences.",
    "Explain what a hash map is and its average lookup cost.",
    "Write a bash one-liner that counts the lines of every .py file under a directory.",
    "Why do we have leap years? Answer in two short paragraphs.",
    "Give three tips for a first marathon.",
]
PROMPTS = (V1.PROMPTS + EXTRA)[:16]


def textn(a):
    if not 1 <= a.lanes <= len(PROMPTS):
        raise SystemExit(f"--lanes {a.lanes}: 1..{len(PROMPTS)}")
    res, th = [None] * a.lanes, []
    for i, p in enumerate(PROMPTS[: a.lanes]):
        th.append(threading.Thread(target=lambda i=i, p=p: res.__setitem__(i, V1.chat(a.url, p, a.n))))
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["textn", "prefix", "metrics"])
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--lanes", type=int, default=4)
    a = ap.parse_args()
    if a.step != "textn":
        sys.argv = [sys.argv[0], a.step, "--url", a.url, "--out", a.out, "--n", str(a.n)]
        return V1.main()
    res = textn(a)
    ok = all(r["status"] == 200 and r["content"].strip() and (r["completion_tokens"] or 0) > 0 for r in res)
    json.dump(
        dict(step="textn", lanes=a.lanes, results=res, verdict="PASS" if ok else "FAIL"), open(a.out, "w"), indent=1
    )
    tr = V1.C.transport(res)
    print(
        f"STEP textn {'PASS' if ok else 'FAIL'} {len(res)} requests, statuses {[r['status'] for r in res]}, tokens {[r['completion_tokens'] for r in res]}, {max(r['elapsed_s'] for r in res):.1f} s"
    )
    return {"HANG": 3, "DOWN": 4}.get(tr, 0)


if __name__ == "__main__":
    sys.exit(main())
