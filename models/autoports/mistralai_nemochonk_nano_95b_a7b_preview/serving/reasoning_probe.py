"""Evidence for the API-test failures with empty content: the exact payloads of test_penalties / test_stop /
test_non_uniform_seeding, with reasoning effort low and absent, recording finish_reason, token counts, the reasoning's
length and tail, the content head, and a loop score (share of repeated 8-word windows in the reasoning; a degenerate
loop scores near 1, normal prose near 0).  python3 reasoning_probe.py PORT OUT.json"""
import json
import sys
import time

import requests

PORT, OUT = sys.argv[1], sys.argv[2]
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


def loop_score(text):
    w = text.split()
    grams = [" ".join(w[i : i + 8]) for i in range(max(0, len(w) - 7))]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


CASES = []
for prompt in ("Write a very repetitive story.", "Write a creative story about a dragon named Blaze."):
    for seed in (1234, 1, 2):
        for pen in (None, ("presence_penalty", 1.2), ("repetition_penalty", 1.5)):
            p = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.1, "max_tokens": 1024,
                 "seed": seed}
            if pen:
                p[pen[0]] = pen[1]
            CASES.append(("penalty", p))
CASES.append(("stop", {"messages": [{"role": "user", "content": "Count to 5 and then say 'StopIt'."}],
                       "stop": ["Stop"], "max_tokens": 1024}))
CASES.append(("stop_nostop", {"messages": [{"role": "user", "content": "Count to 5 and then say 'StopIt'."}],
                              "max_tokens": 1024}))
for seed in (1, 0):
    CASES.append(("seeding", {"messages": [{"role": "user", "content": "Generate a list of 10 random colors."}],
                              "max_tokens": 50, "temperature": 0.9, "seed": seed}))
    CASES.append(("seeding_1024", {"messages": [{"role": "user", "content": "Generate a list of 10 random colors."}],
                                   "max_tokens": 1024, "temperature": 0.9, "seed": seed}))

rows = []
for effort in ("low", None):
    for kind, payload in CASES:
        p = dict(payload, model=MODEL)
        if effort:
            p["reasoning_effort"] = effort
        t = time.time()
        r = requests.post(URL, json=p, timeout=1800).json()
        ch = r["choices"][0]
        m = ch["message"]
        reas = m.get("reasoning") or m.get("reasoning_content") or ""
        row = dict(kind=kind, effort=effort, payload={k: v for k, v in p.items() if k not in ("messages", "model")},
                   prompt=payload["messages"][0]["content"], finish_reason=ch.get("finish_reason"),
                   usage=r.get("usage"), reasoning_chars=len(reas), reasoning_loop_score=round(loop_score(reas), 3),
                   reasoning_head=reas[:300], reasoning_tail=reas[-400:], content=(m.get("content") or "")[:400],
                   content_is_empty=not (m.get("content") or "").strip(), seconds=round(time.time() - t, 1))
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("kind", "effort", "finish_reason", "reasoning_chars",
                                                "reasoning_loop_score", "content_is_empty")}
                         | {"payload": row["payload"], "completion_tokens": (r.get("usage") or {}).get("completion_tokens")}),
              flush=True)
        json.dump(rows, open(OUT, "w"), indent=1)
summary = {}
for r in rows:
    k = (r["kind"], r["effort"])
    s = summary.setdefault(str(k), dict(n=0, empty=0, length=0, loops=0))
    s["n"] += 1
    s["empty"] += r["content_is_empty"]
    s["length"] += r["finish_reason"] == "length"
    s["loops"] += r["reasoning_loop_score"] > 0.3
print("RES summary", json.dumps(summary, indent=0))
