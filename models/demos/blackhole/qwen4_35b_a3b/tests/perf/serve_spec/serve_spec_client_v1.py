#!/usr/bin/env python3
"""serve_spec_client_v1.py (K-S, SERVE_SPEC_WINDOWS.md): the text steps of the first-boot window.  Stdlib only; reuses s2_client.py (HTTP, Hang / Down, /metrics) unchanged, like b8's eval_client.py.
  text4    FOUR short greedy chat requests at once (one per lane of the B = 4 server), thinking off, max_tokens N
  prefix   the same ~2K-token prompt twice in a row (the first fills the prefix store, the second must hit it), thinking off
  metrics  the engine's spec-decode counters (vllm:spec_decode_*) -> JSON, INFO only
Exit 0 the step ran (the verdict is inside) | 3 a request exceeded REQ_S (hang) | 4 server unreachable | 8 usage.  Last stdout line 'STEP <step> <PASS|FAIL> <detail>'.
Verdict = every request HTTP 200 with non-empty content (the AL / hit gates are the collector's: they read the server's round log)."""
import argparse
import json
import os
import sys
import threading
import time

S2 = os.environ.get("S2", "/home/ttuser/ssinghal/qwen4_program/b7/b7-serving/s2")
sys.path[:0] = [S2]
import s2_client as C  # noqa: E402

PROMPTS = [  # short, different first tokens, no shared prefix: four lanes, four cold prefills
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two doctests.",
    "Explain in plain words why the sky is blue, in three short paragraphs.",
    "List the planets of the solar system in order from the sun, one line each with one fact.",
    "Translate to French and then to German: 'The train to the airport leaves every twenty minutes.'",
]
LONG_SRC = "ttnn/server/wide.py"  # ~2K tokens of real text that ships with the tree (HERE/../../../)


def chat(url, text, n):
    body = dict(
        model=C.MODEL[0],
        messages=[dict(role="user", content=text)],
        max_tokens=n,
        temperature=0,
        chat_template_kwargs=dict(enable_thinking=False),
    )
    t0 = time.time()
    r = dict(
        status=0,
        err="",
        content="",
        finish=None,
        completion_tokens=None,
        prompt_tokens=None,
        cached_tokens=None,
        elapsed_s=0.0,
        t_submit=round(t0, 3),
    )
    try:
        st, j, raw = C.call(url, "POST", "/v1/chat/completions", body)
        r["status"] = st
        if st == 200 and j:
            ch, u = j["choices"][0], j.get("usage") or {}
            r.update(content=ch["message"].get("content") or "", finish=ch.get("finish_reason"), completion_tokens=u.get("completion_tokens"), prompt_tokens=u.get("prompt_tokens"),
                     cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens"))  # fmt: skip
        else:
            r["err"] = raw[:300]
    except C.Hang as e:
        r["err"] = "HANG " + str(e)
    except C.Down as e:
        r["err"] = "DOWN " + str(e)
    r["elapsed_s"] = round(time.time() - t0, 2)
    return r


def long_prompt():
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "../../../", LONG_SRC)).read()[:7500]
    return f"Here is a Python module:\n\n{src}\n\nSummarize in five bullet points what this module does."


def text4(a):
    res, th = [None] * 4, []
    for i, p in enumerate(PROMPTS):
        th.append(threading.Thread(target=lambda i=i, p=p: res.__setitem__(i, chat(a.url, p, a.n))))
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res


def prefix(a):
    p = long_prompt()
    return [chat(a.url, p, a.n), chat(a.url, p, a.n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["text4", "prefix", "metrics"])
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=192)
    a = ap.parse_args()
    if a.step == "metrics":
        m = C.metrics(a.url)
        json.dump(dict(step="metrics", metrics=m), open(a.out, "w"), indent=1)
        print(f"STEP metrics {'PASS' if m else 'FAIL'} {m}")
        return 0
    res = dict(text4=text4, prefix=prefix)[a.step](a)
    ok = all(r["status"] == 200 and r["content"].strip() and (r["completion_tokens"] or 0) > 0 for r in res)
    json.dump(dict(step=a.step, results=res, verdict="PASS" if ok else "FAIL"), open(a.out, "w"), indent=1)
    tr = C.transport(res)
    print(f"STEP {a.step} {'PASS' if ok else 'FAIL'} {len(res)} requests, statuses {[r['status'] for r in res]}, tokens {[r['completion_tokens'] for r in res]}, cached {[r['cached_tokens'] for r in res]}, "
          f"{max(r['elapsed_s'] for r in res):.1f} s")  # fmt: skip
    return {"HANG": 3, "DOWN": 4}.get(tr, 0)


if __name__ == "__main__":
    sys.exit(main())
