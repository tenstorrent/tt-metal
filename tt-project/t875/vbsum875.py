#!/usr/bin/env python3
"""t875: VBench table of one cell from the `VB {json}` lines of fasth3-score's logs
(/home/smarton/fasth3/data/t875/vb/<cell>_<arm>_s<seed>[.<pass>].log; a clip's passes are merged).
Per arm: the mean over its seeds, and against the default on the same seeds the mean gap and the worst seed.
"lower" marks a mean gap under -0.01 (dynamic degree, 0 or 1 a clip: fewer moving clips than the default).
usage: vbsum875.py <cell>   (prints the table and writes vbsum-<cell>.txt and .json)
"""
import json
import re
import statistics
import sys
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t875")
DIMS = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness", "dynamic_degree")
SHORT = ("subject", "background", "imaging", "motion", "dynamic")
cell = sys.argv[1]
got = {}  # arm -> seed -> {dim: value}
for p in sorted((R / "vb").glob(f"{cell}_f*_k*_s*.log")):
    arm, seed = re.fullmatch(rf"{cell}_(f\d+_k\d+(?:s\d+)?)_s(\d+)(?:\.\w+)?", p.stem).groups()
    for line in p.read_text(errors="replace").splitlines():
        if line.startswith("VB "):
            vals = {k: float(v) for k, v in json.loads(line[3:]).items() if k in DIMS and v is not None}
            got.setdefault(arm, {}).setdefault(int(seed), {}).update(vals)
base_arm = next((a for a in got if a.endswith("_k0")), None)
base = got.get(base_arm, {})
lines = [f"VBench, {cell}: mean of the seeds; against the default on the same seeds: (mean gap, worst seed); default's seed-to-seed sd in []"]
summary = {}
for arm in sorted(got, key=lambda a: (a != base_arm, a)):
    seeds, cells, lower = got[arm], [], []
    summary[arm] = {}
    for dim, short in zip(DIMS, SHORT):
        use = sorted(s for s in seeds if dim in seeds[s] and (arm == base_arm or dim in base.get(s, {})))
        if not use:
            cells.append(f"{short} -")
            continue
        mean = statistics.mean(seeds[s][dim] for s in use)
        text = f"{short} {mean:.4f} n={len(use)}"
        summary[arm][dim] = dict(mean=mean, n=len(use))
        if arm == base_arm:
            sd = statistics.stdev(seeds[s][dim] for s in use) if len(use) > 1 else 0.0
            summary[arm][dim]["sd"] = sd
            text += f" [{sd:.4f}]"
        else:
            gaps = [seeds[s][dim] - base[s][dim] for s in use]
            summary[arm][dim].update(gap=statistics.mean(gaps), worst=min(gaps))
            text += f" ({statistics.mean(gaps):+.4f}, worst {min(gaps):+.4f})"
            if statistics.mean(gaps) < -0.01:
                lower.append(short)
        cells.append(text)
    summary[arm]["lower"] = lower
    note = "" if arm == base_arm else ("   LOWER than the default: " + ", ".join(lower) if lower else "   not lower than the default on any mean")
    lines.append(f"  {arm:10} " + "  ".join(cells) + note)
(R / f"vbsum-{cell}.txt").write_text("\n".join(lines) + "\n")
(R / f"vbsum-{cell}.json").write_text(json.dumps(dict(cell=cell, arms=summary, clips=got), indent=1))
print("\n".join(lines))
