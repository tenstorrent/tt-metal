#!/usr/bin/env python3
# t916: VBench of LightX2V with LoFi ring attention matmuls against HiFi2 (same seeds), through fasth3-score.
#   vb916.py list <tip|d2|dense>  writes <vb>/list.<group>: a line per clip both arms have (subject, background, imaging,
#                              motion_smoothness), logs under <vb>/logs/
#   vb916.py sum               writes <vb>/vbench.txt and .json from the logs: per cell (2 seeds) and pooled over the
#                              cells of each Sol setting, by #707's rule (t707/vbsum707.py):
#   within spread  : |gap| <= the HiFi2 arm's seed-to-seed sd
#   lower / higher : |gap| > seed sd and |gap| > 2 x the paired gap's se
#   outside spread, not significant : |gap| > seed sd but |gap| <= 2 x gap se
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t707"))
from vbsum707 import load, pooled_sd

OUT = Path("/home/smarton/fasth3/data/t916/out")
VB = Path("/home/smarton/fasth3/data/t916/vb")
DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness"]
GROUPS = [(sol, n, task) for sol in ("tip", "d2", "dense") for n in (243, 158) for task in ("t2v", "fl2v")]
SECONDS = {243: "10 s", 158: "6 s"}


def tag(arm, sol, n, task, seed):
    return f"t916.{arm}.{sol}_f{n}_{task}_s{seed}"


def clip(arm, sol, n, task, seed):
    return OUT / arm / f"f{n}" / sol / f"{task}_s{seed}.mp4"


def rows(vb, cells):
    """Per dimension over the given cells: means, gap, pooled seed sd of HiFi2, gap se, n, verdict."""
    out = {}
    for dim in DIMS:
        groups, h, l = [], [], []
        for sol, n, task in cells:
            g = []
            for s in (0, 1):
                a, b = vb.get(tag("hifi", sol, n, task, s)), vb.get(tag("lofi", sol, n, task, s))
                if a is None or b is None or dim not in a or dim not in b:
                    continue
                g.append(a[dim]); h.append(a[dim]); l.append(b[dim])
            if len(g) > 1:
                groups.append(g)
        if len(h) < 2:
            continue
        gaps = np.asarray(l) - np.asarray(h)
        sd, gap, se = pooled_sd(groups), float(gaps.mean()), float(gaps.std(ddof=1) / np.sqrt(len(gaps)))
        verdict = "within spread" if abs(gap) <= sd else ("lower" if gap < 0 else "higher") if abs(gap) > 2 * se else "outside spread, not significant"
        out[dim] = dict(hifi=float(np.mean(h)), lofi=float(np.mean(l)), gap=gap, seed_sd=sd, gap_se=se, n=len(h), verdict=verdict)
    return out


def main():
    if sys.argv[1] == "list":
        sol = sys.argv[2]
        (VB / "logs").mkdir(parents=True, exist_ok=True)
        lines = []
        for g in (g for g in GROUPS if g[0] == sol):
            for s in (0, 1):
                if all(clip(arm, *g, s).exists() for arm in ("hifi", "lofi")):
                    lines += [f"{clip(arm, *g, s)} {tag(arm, *g, s)} {','.join(DIMS)} {VB / 'logs' / (tag(arm, *g, s) + '.log')}" for arm in ("hifi", "lofi")]
        (VB / f"list.{sol}").write_text("".join(x + "\n" for x in lines))
        print(f"{VB / f'list.{sol}'}: {len(lines)} clips")
        return
    vb = load(VB / "logs")
    res, lines = {}, ["t916 VBench: LightX2V, LoFi ring attention matmuls against HiFi2, same seeds (0 and 1)"]
    head = f"{'cells':22} {'dimension':23} {'HiFi2':>8} {'LoFi':>8} {'gap':>9} {'seed sd':>8} {'gap se':>8} {'n':>3}  verdict"
    pools = [(f"all {sol} cells", [g for g in GROUPS if g[0] == sol]) for sol in ("tip", "d2", "dense")]
    pools += [(f"{sol} {SECONDS[n]}", [g for g in GROUPS if g[:2] == (sol, n)]) for sol in ("tip", "d2", "dense") for n in (243, 158)]
    pools += [(f"{sol} {SECONDS[n]} {task}", [(sol, n, task)]) for sol, n, task in GROUPS]
    lines.append(head)
    for name, cells in pools:
        r = rows(vb, cells)
        if r:
            res[name] = r
            lines += [f"{name:22} {d:23} {x['hifi']:8.4f} {x['lofi']:8.4f} {x['gap']:+9.4f} {x['seed_sd']:8.4f} {x['gap_se']:8.4f} {x['n']:3d}  {x['verdict']}"
                      for d, x in r.items()]
    want = [tag(arm, *g, s) for g in GROUPS for s in (0, 1) for arm in ("hifi", "lofi")]
    lines.append(f"clips scored: {sum(t in vb for t in want)} of {len(want)}; a row needs both arms of a seed")
    (VB / "vbench.json").write_text(json.dumps(res, indent=1))
    (VB / "vbench.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


main()
