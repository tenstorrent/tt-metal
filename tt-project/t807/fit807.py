#!/usr/bin/env python3
"""t807: the taus at which the card schedule (no dense layer) keeps 13% and 10% of the key blocks. Host only.

  fit807.py <cell folder, e.g. .../out/v1/eros8_f158> <fit.json>

Reads the measured share kept (`density.mean` of the cold gen) of card13 (tau 1.13), card10 (tau 1.28), the probes
p@<tau> and earlier hit arms c@<tau>, interpolates log(share) over tau between the two nearest points (the ends
extend their last segment), and prints HIT=c@<tau>[+c@<tau>]: one arm per target whose card arm is more than 3
points off it (13% for card13, 10% for card10). Writes the points and the picks to <fit.json>.
"""
import json
import math
import sys
from pathlib import Path

TARGETS = (("card13", 0.13), ("card10", 0.10))
TAU = {"card13": 1.13, "card10": 1.28}


def share(d):
    f = d / "results.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    m = [r["density"]["mean"] for r in rows if r.get("kind") == "cold" and "mean" in r.get("density", {})]
    return m[-1] if m else None


def tau_for(points, target):
    pts = sorted(points)
    if len(pts) < 2:
        return None
    seg = None
    for a, b in zip(pts, pts[1:]):
        if min(a[1], b[1]) <= target <= max(a[1], b[1]):
            seg = (a, b)
            break
    if seg is None:  # outside the measured range: extend the nearer end segment
        seg = (pts[0], pts[1]) if target > pts[0][1] else (pts[-2], pts[-1])
    (t0, s0), (t1, s1) = seg
    if s0 <= 0 or s1 <= 0 or s0 == s1:
        return None
    t = t0 + (math.log(target) - math.log(s0)) * (t1 - t0) / (math.log(s1) - math.log(s0))
    return round(min(max(t, 0.0), 4.0), 2)


def main():
    cell, out = Path(sys.argv[1]), Path(sys.argv[2])
    points = {}
    for d in sorted(p for p in cell.iterdir() if p.is_dir()):
        name = d.name
        tau = TAU.get(name) or (float(name[2:]) if name[:2] in ("p@", "c@") else None)
        s = share(d)
        if tau is not None and s is not None:
            points[name] = (tau, s)
    res = {"cell": str(cell), "points": points, "hit": {}}
    arms = []
    for card, target in TARGETS:
        have = points.get(card)
        if have is None:
            res["hit"][card] = "no measured share: no hit arm"
            continue
        if abs(have[1] - target) <= 0.03:
            res["hit"][card] = f"measured {have[1]:.3f}, within 3 points of {target}: no hit arm"
            continue
        tau = tau_for(list(points.values()), target)
        if tau is None:
            res["hit"][card] = "too few points"
            continue
        arm = f"c@{tau}"
        res["hit"][card] = {"target": target, "measured": have[1], "tau": tau, "arm": arm}
        if arm not in arms and arm not in points:
            arms.append(arm)
    out.write_text(json.dumps(res, indent=1))
    print("HIT=" + "+".join(arms))


if __name__ == "__main__":
    main()
