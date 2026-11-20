#!/usr/bin/env python3
# t707: VBench summary of #702's A/B (ring-SDPA matmuls at LoFi against HiFi2), 10Eros H3 as served.
# Reads the "VB {json}" line of each <dir>/<arm>_<tag>.log that vb707.sh wrote and prints, per mode and dimension:
# the mean of each arm, the lofi-hifi2 gap (paired by clip), hifi2's seed-to-seed sd (within case, pooled) and the
# standard error of the paired gap. Verdict rule, fixed before the data was seen:
#   within spread  : |gap| <= seed sd
#   worse / better : |gap| > seed sd and |gap| > 2 x gap se, by the gap's sign (all five dimensions: higher is better,
#                    dynamic_degree is reported but a change in it is not better or worse by itself)
#   outside spread, not significant : |gap| > seed sd but |gap| <= 2 x gap se
import itertools, json, sys
from pathlib import Path

import numpy as np

DIMS = ["subject_consistency", "background_consistency", "motion_smoothness", "dynamic_degree", "imaging_quality"]
MODES, CASES, SEEDS = ("t2v", "fl2v"), ("ex1", "ex2"), (0, 1, 2, 3, 4)


def load(d):
    out = {}
    for p in sorted(Path(d).glob("*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                r = json.loads(line[3:])
                out[r["tag"]] = r
    return out


def pooled_sd(groups):
    ss = sum(((np.asarray(g) - np.mean(g)) ** 2).sum() for g in groups)
    dof = sum(len(g) - 1 for g in groups)
    return float(np.sqrt(ss / dof)) if dof > 0 else float("nan")


def main():
    d = Path(sys.argv[1])
    vb = load(d)
    res, lines, missing = {}, [], []
    lines.append("t707 VBench: lofi against hifi2, 10Eros H3 as served, ex1 and ex2 x seeds 0-4 (10 clips per arm and mode)")
    lines.append(f"{'mode':5} {'dimension':23} {'hifi2':>8} {'lofi':>8} {'gap':>9} {'seed sd':>8} {'gap se':>8} {'n':>3}  verdict")
    for mode in MODES:
        for dim in DIMS:
            groups, gaps, h, l = [], [], [], []
            for case in CASES:
                g = []
                for s in SEEDS:
                    tag = f"{mode}_{case}_s{s}"
                    a, b = vb.get(f"hifi2_{tag}"), vb.get(f"lofi_{tag}")
                    if a is None or b is None:
                        if dim == DIMS[0]:
                            missing.append(tag)
                        continue
                    g.append(a[dim]); h.append(a[dim]); l.append(b[dim]); gaps.append(b[dim] - a[dim])
                if len(g) > 1:
                    groups.append(g)
            if len(gaps) < 2:
                continue
            sd, gap = pooled_sd(groups), float(np.mean(gaps))
            se = float(np.std(gaps, ddof=1) / np.sqrt(len(gaps)))
            if abs(gap) <= sd:
                verdict = "within spread"
            elif abs(gap) > 2 * se:
                verdict = "lower" if gap < 0 else "higher"
            else:
                verdict = "outside spread, not significant"
            res[f"{mode}_{dim}"] = {"hifi2": float(np.mean(h)), "lofi": float(np.mean(l)), "gap": gap, "seed_sd": sd,
                                    "gap_se": se, "n": len(gaps), "verdict": verdict,
                                    "per_case": {c: {"hifi2": float(np.mean([vb[f"hifi2_{mode}_{c}_s{s}"][dim] for s in SEEDS if f"hifi2_{mode}_{c}_s{s}" in vb and f"lofi_{mode}_{c}_s{s}" in vb] or [np.nan])),
                                                     "lofi": float(np.mean([vb[f"lofi_{mode}_{c}_s{s}"][dim] for s in SEEDS if f"hifi2_{mode}_{c}_s{s}" in vb and f"lofi_{mode}_{c}_s{s}" in vb] or [np.nan]))} for c in CASES}}
            lines.append(f"{mode:5} {dim:23} {np.mean(h):8.4f} {np.mean(l):8.4f} {gap:+9.4f} {sd:8.4f} {se:8.4f} {len(gaps):3d}  {verdict}")
    lines.append("")
    lines.append("per case (mean of 5 seeds): " + "; ".join(
        f"{k} " + " ".join(f"{c} {v['per_case'][c]['hifi2']:.4f}->{v['per_case'][c]['lofi']:.4f}" for c in CASES) for k, v in res.items()))
    if missing:
        lines.append(f"MISSING {len(missing)} clip pairs: {' '.join(missing)}")
    lines.append("")
    lines.append("per clip (hifi2 -> lofi):")
    for mode, case, s in itertools.product(MODES, CASES, SEEDS):
        tag = f"{mode}_{case}_s{s}"
        a, b = vb.get(f"hifi2_{tag}"), vb.get(f"lofi_{tag}")
        if a and b:
            lines.append(f"  {tag:14} " + "  ".join(f"{dim[:10]} {a[dim]:.4f}->{b[dim]:.4f}" for dim in DIMS))
    (d / "vbench.json").write_text(json.dumps({"summary": res, "missing": missing, "clips": vb}, indent=1))
    (d / "vbench.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
