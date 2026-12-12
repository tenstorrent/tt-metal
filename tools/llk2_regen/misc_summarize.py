#!/usr/bin/env python3
"""usage: misc_summarize.py <out dir> ... -- per case: verdict, bit_exact, pcc, max_rel, and which compute kernels the B (TT_LLK2=1) trace ran as 2.0."""
import json, sys, glob, os

for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(f))
        outs = r.get("outputs") or []
        parts = []
        for o in outs:
            c, m = o.get("checks", {}), o.get("metrics", {})
            parts.append(
                "%s be=%s pcc=%s rel=%s"
                % (
                    o.get("verdict"),
                    m.get("bit_exact"),
                    (c.get("pcc") or {}).get("value"),
                    (c.get("max_rel") or {}).get("value"),
                )
            )
        name = r.get("name") or os.path.basename(f)[:-5]
        llk2 = set()
        for k in glob.glob(os.path.join(d, "trace_" + name, "kernels-*.jsonl")):
            for line in open(k):
                e = json.loads(line)
                if e.get("llk2") and "source" in e:
                    llk2.add(e["id"] + "<-" + os.path.basename(e["source"]))
        err = (r.get("error") or "")[:120]
        print(f"{name:22s} {r.get('verdict')!s:5s} {' | '.join(parts)} llk2={sorted(llk2)} {err}")
