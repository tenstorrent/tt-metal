#!/usr/bin/env python3
"""bgtable1442.py ROWS.jsonl: the background-stability rows of task 1442 as a table.

Rows come from tt-project/t990/bgstab.py --pairs (dense = the 49-forward clip of the 50-step file).
Prints per pair the camera motion, the static share and the swim (px a frame of background motion
that is not the camera's) of dense and of the arm in its own mask, with ratio_own, then the
three-seed means per arm. The sheet's rule needs both cameras at 0.5 px a frame or more: a pair
under that is marked 'still camera (outside the sheet's rule)'.
"""
import json
import sys
from collections import defaultdict


def main():
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    print("background stability against the 49-forward clip (bgstab.py of task 990; swim = px a frame, the arm in its own mask)")
    print(f"  {'pair':8} {'cam50':>6} {'camArm':>6} {'static50':>8} {'staticArm':>9} {'swim50':>7} {'swimArm':>7} {'ratio_own':>9} {'mask_iou':>8} {'stride':>6}  rule")
    by = defaultdict(list)
    for r in rows:
        d, a = r["dense"], r["arm"]
        own = a.get("own", {})
        counts = d["cam_px"] >= 0.5 and a["cam_px"] >= 0.5
        kept = a["static_frac"] / d["static_frac"] if d["static_frac"] else float("nan")
        rule = "counts" if counts else "still camera (outside the sheet's rule)"
        print(f"  {r['label']:8} {d['cam_px']:6.3f} {a['cam_px']:6.3f} {d['static_frac']:8.3f} {a['static_frac']:9.3f} "
              f"{d['swim_mean']:7.4f} {own.get('swim_mean', float('nan')):7.4f} {r['ratio_own']:9.3f} {a.get('mask_iou', float('nan')):8.3f} {d['stride']:6d}  {rule}")
        arm = r["label"].split("-")[0]
        by[arm].append((d["swim_mean"], own.get("swim_mean", float("nan")), r["ratio_own"], kept))
    print("three-seed means")
    for arm, v in by.items():
        n = len(v)
        m = [sum(x[i] for x in v) / n for i in range(4)]
        print(f"  {arm:4} n={n}  swim50 {m[0]:.4f}  swimArm {m[1]:.4f}  ratio_own {m[2]:.3f}  static share kept {m[3]:.3f}")


if __name__ == "__main__":
    main()
