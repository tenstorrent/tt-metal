"""t890: VBench of Sol, held and mask-held clips against dense (and held, mask-held against Sol), per dimension.

Per arm, reference and dimension: the means over the clips both have (same prompt and seed), the mean gap (arm minus
reference), the worst clip's gap, and the spread of the reference's clips (standard deviation), which is the scale a
gap is read against. "worse" marks a mean gap below minus that spread or below -0.01, whichever is larger in size.
Writes /home/smarton/fasth3/data/t890/vbsum890.json and prints the table.
Usage: vbsum890.py
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells890 as C  # noqa: E402

got = C.scores()
mean = lambda v: sum(v) / len(v)
out = {}
for ref, arms in (("dense", ("sol", "held", "maskheld")), ("sol", ("held", "maskheld"))):
    for arm in arms:
        rows = {}
        for dim in C.DIMS:
            pairs = [(got[C.key(ref, p, s)][dim], got[C.key(arm, p, s)][dim], f"{p}_s{s}") for p, s in C.CLIPS
                     if dim in got.get(C.key(ref, p, s), {}) and dim in got.get(C.key(arm, p, s), {})]
            if not pairs:
                continue
            a, b = [p[0] for p in pairs], [p[1] for p in pairs]
            gaps = [y - x for x, y, _ in pairs]
            sd = (sum((x - mean(a)) ** 2 for x in a) / max(1, len(a) - 1)) ** 0.5
            worst = min(range(len(gaps)), key=lambda i: gaps[i])
            rows[dim] = dict(
                n=len(pairs), ref=mean(a), arm=mean(b), gap=mean(gaps), worst=gaps[worst], worst_clip=pairs[worst][2], sd_ref=sd,
                below=sum(g < 0 for g in gaps), worse=bool(mean(gaps) < -max(sd, 0.01)), clips=[p[2] for p in pairs], gaps=gaps,
            )
        out[f"{arm}_vs_{ref}"] = rows
        if rows:
            print(f"{arm} against {ref}")
        for dim, r in rows.items():
            print(f"  {dim:24s} n={r['n']} {ref} {r['ref']:.4f}  {arm} {r['arm']:.4f}  gap {r['gap']:+.4f}  worst {r['worst_clip']} {r['worst']:+.4f}"
                  f"  spread of {ref} {r['sd_ref']:.4f}  clips below {r['below']}/{r['n']}{'  WORSE' if r['worse'] else ''}")
out["clips"] = {k: v for k, v in got.items()}
C.save(C.R / "vbsum890.json", out)
