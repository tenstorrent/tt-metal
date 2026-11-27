#!/usr/bin/env python3
"""t807: VBench summary of the v1.0 Sol arms against dense (from t707/vbsum707.py). Host only.

  vbsum807.py <vb dir>     reads the "VB {json}" line of each <cell>_<arm>_s<seed>.<set>.log that vb807.sh wrote

Per cell, arm and dimension: the mean of dense and of the arm over the seeds both have, the arm-dense gap (paired by
seed), dense's seed-to-seed sd and the standard error of the paired gap. Rule, fixed before any figure was seen
(#707's rule; all dimensions here: higher is better):
  within spread                   : |gap| <= dense's seed sd
  lower / higher                  : |gap| > seed sd and |gap| > 2 x gap se, by the gap's sign
  outside spread, not significant : |gap| > seed sd but |gap| <= 2 x gap se
An arm's VBench line passes when no dimension is `lower` or `outside spread, not significant` with a negative gap.
Writes <vb dir>/vbench.json, prints markdown.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness"]


def main():
    d = Path(sys.argv[1])
    vb = {}
    for p in sorted(d.glob("*.log")):
        m = re.match(r"(eros\d_f\d+)_(.+)_s(\d+)\.(\w+)\.log$", p.name)
        if not m:
            continue
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                r = json.loads(line[3:])
                vb.setdefault((m[1], m[2]), {}).setdefault(int(m[3]), {}).update({k: v for k, v in r.items() if k != "tag"})
    out = []
    for cell in sorted({c for c, _ in vb}):
        dense = vb.get((cell, "dense"), {})
        print(f"\n### VBench, v1 {cell} (arm against dense, paired by seed)\n")
        print("| arm | dimension | n | dense | arm | gap | dense seed sd | gap se | verdict |")
        print("|---|---|---|---|---|---|---|---|---|")
        for arm in sorted(a for c, a in vb if c == cell and a != "dense"):
            ok, n_dims = True, 0
            for dim in DIMS:
                seeds = sorted(s for s in vb[(cell, arm)] if dim in vb[(cell, arm)][s] and dim in dense.get(s, {}))
                dvals = [dense[s][dim] for s in sorted(dense) if dim in dense[s]]
                if len(seeds) < 2 or len(dvals) < 2:
                    continue
                a = np.array([vb[(cell, arm)][s][dim] for s in seeds])
                b = np.array([dense[s][dim] for s in seeds])
                gap, sd = float(np.mean(a - b)), float(np.std(dvals, ddof=1))
                se = float(np.std(a - b, ddof=1) / np.sqrt(len(seeds)))
                if abs(gap) <= sd:
                    verdict = "within spread"
                elif abs(gap) > 2 * se:
                    verdict = "lower" if gap < 0 else "higher"
                else:
                    verdict = "outside spread, not significant"
                if gap < 0 and verdict != "within spread":
                    ok = False
                n_dims += 1
                row = {"cell": cell, "arm": arm, "dim": dim, "n": len(seeds), "dense": float(b.mean()), "arm_mean": float(a.mean())}
                row.update(gap=gap, seed_sd=sd, gap_se=se, verdict=verdict, per_seed={s: float(x) for s, x in zip(seeds, a - b)})
                out.append(row)
                print(f"| {arm} | {dim} | {len(seeds)} | {b.mean():.4f} | {a.mean():.4f} | {gap:+.4f} | {sd:.4f} | {se:.4f} | {verdict} |")
            if n_dims:
                out.append({"cell": cell, "arm": arm, "vbench_pass": ok, "dims": n_dims})
                print(f"| {arm} | **all {n_dims} dimensions** | | | | | | | {'pass' if ok else 'not within spread'} |")
    (d / "vbench.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
