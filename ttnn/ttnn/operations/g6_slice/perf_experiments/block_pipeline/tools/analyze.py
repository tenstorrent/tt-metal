"""analyze.py <tag>...: per-id table of results/sweep_<tag>.json medians (ratio vs the first tag), sorted by pages/core."""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0/"
rows = {r["idx"]: r for r in json.load(open(ROOT + "generated/meta/g6_slice/analysis/rows.json"))}
tags = sys.argv[1:]
data = [json.load(open(f"{HERE}/../results/sweep_{t}.json")) for t in tags]
ids = sorted(data[0], key=lambda k: (rows[int(k[1:])]["pages"], k))
print("id      ppc reg        mem   dtype      " + " ".join(f"{t[-10:]:>10}" for t in tags))
gm = [0.0] * len(tags)
n = 0
for k in ids:
    r = rows[int(k[1:])]
    b = data[0][k]["median"]
    cells = []
    for i, d in enumerate(data):
        v = d.get(k, {}).get("median")
        okv = d.get(k, {}).get("ok")
        if v is None:
            cells.append(f"{'-':>10}")
            continue
        cells.append(f"{v:6.0f}{'' if okv else '!'}/{v / b:.2f}" if i else f"{v:10.0f}")
        if i and b:
            gm[i] += math.log(v / b)
    n += 1
    print(
        f"{k:7} {math.ceil(r['pages'] / 110):3} {r['reg'][:10]:10} {r['mem'][-4:]:5} {r['dtype'][:9]:9} "
        + " ".join(cells)
    )
print("geomean ratio vs first:", " ".join(f"{t}={math.exp(g / n):.3f}" for t, g in zip(tags, gm)))
