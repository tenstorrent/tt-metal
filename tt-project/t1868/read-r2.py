#!/usr/bin/env python3
"""read-r2.py <dir with <arm>/results.jsonl> <arm>...: task 1868 R2 rows, one compact line per arm, and voice minus twin."""
import json, statistics as st, sys
root, arms = sys.argv[1], sys.argv[2:]
med = {}
for a in arms:
    try:
        rows = [json.loads(l) for l in open(f"{root}/{a}/results.jsonl") if l.strip()]
    except OSError:
        print(f"{a}: no rows"); continue
    t = [r for r in rows if r.get("kind") == "timed"]
    if not t:
        print(f"{a}: {len(rows)} rows, none timed"); continue
    w = [r["wall_s"] for r in t]
    fw = [(r["step_end_s"][-1] - r["step_end_s"][0]) / (len(r["step_end_s"]) - 1) for r in t]
    sec = {k: round(st.median(r["sections_s"][k] for r in t), 3) for k in t[0]["sections_s"]}
    m = st.median(w); med[a] = m; r0 = t[len(t) // 2]
    extra = {k: [r.get(k) for r in t] for k in ("load1", "load1_end", "aiclk") if k in t[0]}
    print(f"{a}: seeds {[r['seed'] for r in t]} wall {w} median {m:.3f} | forwards {len(t[0]['step_end_s'])} steady {st.median(fw):.3f} s"
          f" first {st.median(r['step_end_s'][0] for r in t):.3f} | sections {sec} sum {sum(sec.values()):.3f} | seq {t[0].get('seq')} | {json.dumps(extra)[:300]}")
for tw, vo in (("a", "c"), ("a4", "c4")):
    if tw in med and vo in med:
        print(f"voice {vo} minus twin {tw}: {med[vo] - med[tw]:+.3f} s")
