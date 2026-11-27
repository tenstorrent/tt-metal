#!/usr/bin/env python3
# t769: VBench summary of each arm against the base arm, by #707's rule (vbsum707.py: its loader, pooled seed sd and
# verdicts, fixed before any t769 data was seen):
#   within spread  : |gap| <= the base arm's seed-to-seed sd
#   lower / higher : |gap| > seed sd and |gap| > 2 x the paired gap's se
#   outside spread, not significant : |gap| > seed sd but |gap| <= 2 x gap se
# Usage: vbsum769.py <dir of <arm>_<tag>.log> <base arm> <arm>...   writes vbench_<arm>.txt and .json there.
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t707"))
from vbsum707 import CASES, DIMS, MODES, SEEDS, load, pooled_sd

DIMS = [d for d in DIMS if d != "dynamic_degree"]  # vb769.py does not score it


def compare(vb, base, arm):
    res, missing = {}, []
    lines = [f"t769 VBench: {arm} against {base}, 10Eros H3 as served, ex1 and ex2 x seeds 0-4 (10 clips per arm and mode)"]
    lines.append(f"{'mode':5} {'dimension':23} {base[:8]:>8} {arm[:8]:>8} {'gap':>9} {'seed sd':>8} {'gap se':>8} {'n':>3}  verdict")
    for mode in MODES:
        for dim in DIMS:
            groups, gaps, h, l = [], [], [], []
            for case in CASES:
                g = []
                for s in SEEDS:
                    tag = f"{mode}_{case}_s{s}"
                    a, b = vb.get(f"{base}_{tag}"), vb.get(f"{arm}_{tag}")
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
            res[f"{mode}_{dim}"] = {base: float(np.mean(h)), arm: float(np.mean(l)), "gap": gap, "seed_sd": sd,
                                    "gap_se": se, "n": len(gaps), "verdict": verdict}
            lines.append(f"{mode:5} {dim:23} {np.mean(h):8.4f} {np.mean(l):8.4f} {gap:+9.4f} {sd:8.4f} {se:8.4f} {len(gaps):3d}  {verdict}")
    if missing:
        lines.append(f"MISSING {len(missing)} clip pairs: {' '.join(missing)}")
    return res, missing, lines


def main():
    d, base, arms = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    vb, rc = load(d), 0
    for arm in arms:
        res, missing, lines = compare(vb, base, arm)
        (d / f"vbench_{arm}.json").write_text(json.dumps({"summary": res, "missing": missing}, indent=1))
        (d / f"vbench_{arm}.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines) + "\n")
        rc = rc or int(bool(missing))
    return rc


if __name__ == "__main__":
    sys.exit(main())
