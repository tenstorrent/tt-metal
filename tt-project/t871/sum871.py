"""t871: one line of what the blx04 jobs of ab871.sh measured so far (chain871.sh posts it as a note). Reads
/home/smarton/fasth3/data/t871/ab: growth/growth.jsonl, out_<arm>/results.jsonl, ids/status.txt."""
import json
import os
import statistics
import sys

A = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t871/ab"


def rows(p):
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


g = {(r["arm"], r["id"]): r for r in rows(f"{A}/growth/growth.jsonl") if "id" in r}
parts = []
for i in sorted({k[1] for k in g}):
    a, b = g.get(("c1", i)), g.get(("c2", i))
    s = ", ".join(f"{n} {r['result'][:40]} pcc {r['pcc_ref']:.5f}" for n, r in (("c1", a), ("c2", b)) if r)
    same = "bit-identical" if a and b and a["md5"] == b["md5"] else "DIFFERENT outputs" if a and b else "one arm only"
    parts.append(f"{i}: {s}, c1 vs c2 {same}")
ms = {}
for arm in ("rt", "c1", "c2"):
    r = {x["case"]: x for x in rows(f"{A}/out_{arm}/results.jsonl")}
    for c in ("9600/sparse:sol:s5l24", "9600/dense"):
        if c in r:
            v = r[c]["all_ms"]
            ms.setdefault(c.split("/")[1], []).append(f"{arm} {r[c]['op_ms']:.3f} (n={len(v)}, sd {statistics.pstdev(v):.3f})")
for c, v in ms.items():
    parts.append(f"op ms a call {c}: " + ", ".join(v))
p = f"{A}/ids/status.txt"
if os.path.exists(p):
    st = [x.split()[-1] for x in open(p) if x.strip()]
    parts.append(f"ids on c2: {st.count('PASSED')} passed, {st.count('FAILED') + st.count('ERROR')} failed, {st.count('SKIPPED')} skipped of 15")
print("; ".join(parts) or "nothing measured yet")
