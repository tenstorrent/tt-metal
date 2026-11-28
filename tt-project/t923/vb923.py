"""t923: VBench list and summary, Sol (NVIDIA's policy) against dense on FastH3 Preview v1 at 10 s (from t916's vb916.py).

  vb923.py list   prints the fasth3-score list file's path (dense and Sol clips of both jobs that exist)
  vb923.py sum    writes /home/smarton/fasth3/data/t923/vb/vbench.{txt,json} and prints the text

Rule (t707's): within spread: |gap| <= dense's seed sd; lower/higher: |gap| > seed sd and > 2 x the paired gap's
standard error; else outside spread, not significant. dynamic_degree is left out (19 min a clip).
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "t707")]
from vbsum707 import load, pooled_sd  # noqa: E402

ROOT = Path("/home/smarton/fasth3/data/t923/out/hifi")
VB = Path("/home/smarton/fasth3/data/t923/vb")
DIMS = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness")
TASKS = {"t2v": "text", "i2v": "image"}
ARMS = ("dense", "sol")
SEEDS = (0, 1, 2, 3, 4)


def tag(arm, task, seed):
    return f"t923.{arm}.{task}_s{seed}"


def clip(arm, task, seed):
    return ROOT / arm / f"{task}_s{seed}.mp4"


def rows(vb, tasks):
    """Per dimension: means, the paired gap Sol - dense, dense's pooled seed sd, the gap's se, n, verdict."""
    out = {}
    for dim in DIMS:
        groups, gaps = [], []
        for task in tasks:
            pairs = [(vb[tag("dense", task, s)][dim], vb[tag("sol", task, s)][dim]) for s in SEEDS
                     if all(dim in vb.get(tag(a, task, s), {}) for a in ARMS)]
            if pairs:
                groups.append([p[0] for p in pairs])
                gaps += [p[1] - p[0] for p in pairs]
        if not gaps:
            continue
        base = [x for g in groups for x in g]
        gap = st.fmean(gaps)
        sd = pooled_sd(groups)
        se = st.stdev(gaps) / len(gaps) ** 0.5 if len(gaps) > 1 else float("nan")
        if abs(gap) <= sd:
            verdict = "within spread"
        elif abs(gap) > 2 * se:
            verdict = "higher" if gap > 0 else "lower"
        else:
            verdict = "outside spread, not significant"
        out[dim] = dict(dense=st.fmean(base), sol=st.fmean(base) + gap, gap=gap, seed_sd=sd, gap_se=se, n=len(gaps), verdict=verdict)
    return out


def main():
    VB.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:2] == ["list"]:
        (VB / "logs").mkdir(exist_ok=True)
        lines = [f"{clip(a, t, s)} {tag(a, t, s)} {','.join(DIMS)} {VB / 'logs' / (tag(a, t, s) + '.log')}"
                 for t in TASKS for s in SEEDS for a in ARMS if clip(a, t, s).exists()]
        (VB / "list.txt").write_text("\n".join(lines) + "\n")
        print(VB / "list.txt")
        return
    vb = load(str(VB / "logs"))
    res, text = {}, []
    for name, tasks in (("text + image jobs", tuple(TASKS)), ("text job", ("t2v",)), ("image job", ("i2v",))):
        r = rows(vb, tasks)
        res[name] = r
        text.append(f"{name}: Sol (NVIDIA's policy) against dense, paired by seed")
        text.append(f"  {'dimension':24s} {'dense':>7s} {'Sol':>7s} {'gap':>8s} {'seed sd':>8s} {'gap se':>8s} {'n':>3s}  verdict")
        for dim, x in r.items():
            text.append(f"  {dim:24s} {x['dense']:7.4f} {x['sol']:7.4f} {x['gap']:+8.4f} {x['seed_sd']:8.4f} {x['gap_se']:8.4f} {x['n']:3d}  {x['verdict']}")
        if not r:
            text.append("  no scored pair")
    worse = sorted({d for r in res.values() for d, x in r.items() if x["verdict"] == "lower"})
    scored = sum(1 for t in TASKS for s in SEEDS for a in ARMS if tag(a, t, s) in vb)
    text.append(f"clips scored: {scored} of {len(TASKS) * len(SEEDS) * len(ARMS)}. dynamic_degree not scored (19 min a clip).")
    text.append("VBench verdict: " + ("Sol lower than dense on " + ", ".join(worse) if worse else "Sol not worse than dense on any scored dimension"))
    (VB / "vbench.txt").write_text("\n".join(text) + "\n")
    (VB / "vbench.json").write_text(json.dumps(dict(rows=res, lower=worse, scored=scored), indent=1))
    print("\n".join(text))


if __name__ == "__main__":
    main()
