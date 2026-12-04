"""runs.py tag [tag ...]: per (case, variant) every run's dkd and real_go plus medians over all tags' runs, delta vs base."""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

res = Path(__file__).resolve().parent.parent / "results"
data = defaultdict(lambda: defaultdict(list))
order_c, order_v = [], []
for t in sys.argv[1:]:
    for r in json.loads((res / f"perf_{t}.json").read_text())["rows"]:
        assert r["exact"] or r.get("ablate"), r["case"]
        data[r["case"]][r["variant"]].append((r["ns"], r["real_go"]))
        order_c += [r["case"]] if r["case"] not in order_c else []
        order_v += [r["variant"]] if r["variant"] not in order_v else []
for c in order_c:
    print(c)
    b = statistics.median(x[0] for x in data[c]["base"]) if "base" in data[c] else None
    bg = statistics.median(x[1] for x in data[c]["base"]) if "base" in data[c] else None
    for v in order_v:
        if v not in data[c]:
            continue
        xs = data[c][v]
        m = statistics.median(x[0] for x in xs)
        g = statistics.median(x[1] for x in xs)
        d = f"{100 * (m - b) / b:+6.1f}%  go {100 * (g - bg) / bg:+6.1f}%" if b and v != "base" else ""
        print(f"   {v:12s} dkd med={m:6.0f} {[int(x[0]) for x in xs]}  go med={g:6.0f} {[int(x[1]) for x in xs]}  {d}")
