#!/usr/bin/env python3
"""serve_spec_imgsmoke_v3.py (D-779 chip validation): N concurrent image requests (first sample of N different benchmarks/prompts, order.json), eval_client's request body unchanged.
PASS = every one HTTP 200 with a non-empty answer.  Prints each answer head + the gold so a human can judge 'sane'.  Exit 0 ok | 8 FAIL."""
import json
import sys
import threading

sys.path.insert(0, "/home/ttuser/ssinghal/qwen4_program/b8/b8-vision/eval")
import eval_client as E  # noqa: E402

url, out, sub = sys.argv[1], sys.argv[2], "/home/ttuser/ssinghal/qwen4_program/b8/b8-vision/eval/subsets"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 4
ss, order = E.load(sub), json.load(open(f"{sub}/order.json"))
pick, seen = [], set()
for i in order:  # varied: one per benchmark, then a second ChartQA/RealworldQA if fewer than N benchmarks
    if ss[i]["bench"] not in seen:
        seen.add(ss[i]["bench"])
        pick.append(ss[i])
pick = pick[:N]
res = [None] * len(pick)


def go(k):
    res[k] = E.one(url, sub, pick[k])


th = [threading.Thread(target=go, args=(k,)) for k in range(len(pick))]
[t.start() for t in th]
[t.join() for t in th]
ok = all(r["status"] == 200 and (r["content"] + r["reasoning"]).strip() for r in res)
for r, s in zip(res, pick):
    print(
        f"  {r['id']} st={r['status']} toks={r['completion_tokens']} {r['elapsed_s']}s gold={s['gold']!r} ans={(r['content'] or r['reasoning'])[:120]!r}"
    )
json.dump(dict(step="imgsmoke4", results=res, verdict="PASS" if ok else "FAIL"), open(out, "w"), indent=1)
print(
    f"STEP imgsmoke4 {'PASS' if ok else 'FAIL'} {len(res)} concurrent requests, statuses {[r['status'] for r in res]}"
)
sys.exit(0 if ok else 8)
