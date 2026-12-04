"""summarize.py tag1 tag2 ... : median over runs (results/perf_<tag>.json) per (case, variant), delta vs base."""
import json, statistics, sys
from pathlib import Path

res = Path(__file__).resolve().parent.parent / "results"
runs = [json.loads((res / f"perf_{t}.json").read_text())["rows"] for t in sys.argv[1:]]
data, order_c, order_v = {}, [], []
for rows in runs:
    for r in rows:
        if r["case"] not in order_c:
            order_c.append(r["case"])
        if r["variant"] not in order_v:
            order_v.append(r["variant"])
        assert r["exact"], r
        data.setdefault((r["case"], r["variant"]), []).append(r["ns"])
for c in order_c:
    base = statistics.median(data[(c, "base")]) if (c, "base") in data else None
    print(c)
    for v in order_v:
        if (c, v) not in data:
            continue
        vals = data[(c, v)]
        m = statistics.median(vals)
        d = f"{100 * (m - base) / base:+6.1f}%  {m - base:+6.0f} ns" if base and v != "base" else ""
        print(f"   {v:11s} med={m:8.0f}  runs={[int(x) for x in vals]}  {d}")
