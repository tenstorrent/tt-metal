"""bg916.py <rows.jsonl>: background-stability rows of t916 from tt-project/t990/bgstab.py, one line per pair and
one per cell, by the sheet's rule (private/background-stability/TOOL): a pair counts when both cameras move 0.5 px
a frame or more and within 3x of each other; it is outside when ratio_own - 1 is over LIMIT, or when the arm keeps
under 0.7 of the reference's static share (reference 0.15 or more)."""
import json
import sys
from collections import defaultdict

LIMIT = 0.5  # twice dense's seed-to-seed SD/mean: "about 0.3 to 0.5" on the sheet; the loose end, said in the report

rows = [json.loads(ln) for ln in open(sys.argv[1]) if ln.strip()]
cells = defaultdict(list)
print("pair                          ref swim  arm swim(own)  ratio_own  cam ref/arm  static ref/arm  iou   verdict")
for r in rows:
    n, kind, seed, cmp_ = r["label"].split(".")
    if not r.get("valid"):
        print(f"{r['label']:29s} invalid: {r.get('why') or 'no fit'}")
        cells[(n, kind, cmp_)].append(None)
        continue
    d, a = r["dense"], r["arm"]
    cd, ca = d["cam_px"], a["cam_px"]
    counts = min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * min(cd, ca)
    ratio = r.get("ratio_own")
    low_static = d["static_frac"] >= 0.15 and a["static_frac"] < 0.7 * d["static_frac"]
    outside = counts and ((ratio is not None and ratio - 1 > LIMIT) or low_static)
    verdict = "outside" if outside else ("level" if counts else "not counted (camera)")
    own = a.get("own", {}).get("swim_mean")
    print(
        f"{r['label']:29s} {d['swim_mean']:8.3f}  {own if own is not None else float('nan'):13.3f}  "
        f"{ratio if ratio is not None else float('nan'):9.2f}  {cd:5.2f}/{ca:5.2f}  "
        f"{d['static_frac']:6.2f}/{a['static_frac']:5.2f}  {a['mask_iou']:4.2f}  {verdict}"
    )
    cells[(n, kind, cmp_)].append((ratio, counts, outside))
print()
print("cell                    pairs counted  mean ratio_own  outside")
for (n, kind, cmp_), v in sorted(cells.items()):
    ok = [x for x in v if x and x[1] and x[0] is not None]
    mean = sum(x[0] for x in ok) / len(ok) if ok else float("nan")
    print(f"{n}.{kind}.{cmp_:16s} {len(ok)} of {len(v)}        {mean:6.2f}          {sum(1 for x in ok if x[2])}")
