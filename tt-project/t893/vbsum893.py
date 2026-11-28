"""t893: VBench at 4 forwards against 8 forwards, per cell and dimension, from the logs of vblist893.py's lines.

Per cell and dimension: the mean at 8 and at 4 forwards over the seeds both have, the mean gap (4 minus 8), the
worst seed's gap, and the spread of the 8-forward clips over seeds (standard deviation), which is the scale a gap is
read against. "worse" marks a mean gap below minus that spread or below -0.01, whichever is larger in size.
Writes /home/smarton/fasth3/data/t893/vbsum893.json and prints the table.
Usage: vbsum893.py
"""
import json
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells893 as C  # noqa: E402

got = C.scores()
out = {}
for c in C.cells():
    rows = {}
    for dim in C.DIMS:
        pairs = [(got[C.key(c, 8, s)][dim], got[C.key(c, 4, s)][dim], s) for s in C.SEEDS
                 if dim in got.get(C.key(c, 8, s), {}) and dim in got.get(C.key(c, 4, s), {})]
        if not pairs:
            continue
        a = [p[0] for p in pairs]
        b = [p[1] for p in pairs]
        gaps = [y - x for x, y, _ in pairs]
        mean = lambda v: sum(v) / len(v)
        sd = (sum((x - mean(a)) ** 2 for x in a) / max(1, len(a) - 1)) ** 0.5
        worst = min(range(len(gaps)), key=lambda i: gaps[i])
        rows[dim] = dict(
            n=len(pairs), f8=mean(a), f4=mean(b), gap=mean(gaps), worst=gaps[worst], worst_seed=pairs[worst][2], sd8=sd,
            below=sum(g < 0 for g in gaps), worse=bool(mean(gaps) < -max(sd, 0.01)), seeds=[p[2] for p in pairs], gaps=gaps,
        )
    out[c["id"]] = rows
    print(f"{c['id']} ({c['title']}; {c['source']})")
    for dim, r in rows.items():
        print(f"  {dim:24s} n={r['n']} 8 fwd {r['f8']:.4f}  4 fwd {r['f4']:.4f}  gap {r['gap']:+.4f}  worst seed {r['worst_seed']} {r['worst']:+.4f}"
              f"  spread of 8 fwd {r['sd8']:.4f}  seeds below {r['below']}/{r['n']}{'  WORSE' if r['worse'] else ''}")
tmp = C.R / "vbsum893.json.tmp"
tmp.write_text(json.dumps(out, indent=1))
tmp.rename(C.R / "vbsum893.json")
