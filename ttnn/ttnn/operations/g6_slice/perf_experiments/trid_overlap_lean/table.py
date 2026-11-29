"""table.py <json>...: one row per case, one column per json (median ns), plus each / first."""
import json, sys, os

J = [(os.path.basename(p).replace(".json", ""), json.load(open(p))) for p in sys.argv[1:]]
cases = list(J[0][1])
print("case   " + " ".join(f"{t[:14]:>14}" for t, _ in J))
for c in cases:
    vals = [j.get(c, {}).get("median") for _, j in J]
    oks = ["" if j.get(c, {}).get("ok") else "!" for _, j in J]
    b = vals[0]
    print(f"{c:6} " + " ".join(f"{(v or 0):8.0f}{o:1}{(v / b if v and b else 0):5.3f}" for v, o in zip(vals, oks)))
