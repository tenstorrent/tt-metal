#!/usr/bin/env python3
"""t1006: VBench table from the `VB {json}` lines of fasth3-score's logs (<root>/vb/<arm>_s<seed>.<pass>.log; a
clip's passes are merged). Per arm: the mean over its seeds; against each reference arm on the same seeds the mean
gap and the worst seed. "LOWER" marks a mean gap under -0.01.
usage: vbsum1006.py <root>   (prints the table and writes <root>/vbsum.txt and vbsum.json)
       vbsum1006.py <root> --list <clip folder>   prints the score lines fasth3-score --list takes"""
import json
import re
import statistics
import sys
from pathlib import Path

R = Path(sys.argv[1])
ARMS = ("def", "sol", "full")
FAST = "subject_consistency,background_consistency,imaging_quality"
DIMS = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness")
SHORT = ("subject", "background", "imaging", "motion")
if sys.argv[2:3] == ["--list"]:
    (R / "vb").mkdir(parents=True, exist_ok=True)
    for part, dims in (("fast", FAST), ("ms", "motion_smoothness")):  # the quick rows of every clip first
        for seed in range(5):
            for arm in ARMS:
                clip = Path(sys.argv[3]) / f"{arm}_s{seed}.mp4"
                if clip.exists():
                    print(f"{clip} t1006_{arm}_s{seed} {dims} {R / 'vb' / f'{arm}_s{seed}.{part}.log'}")
    sys.exit(0)
got = {}  # arm -> seed -> {dim: value}
for p in sorted((R / "vb").glob("*_s*.log")):
    arm, seed = re.fullmatch(r"(\w+?)_s(\d+)\.\w+", p.stem).groups()
    for line in p.read_text(errors="replace").splitlines():
        if line.startswith("VB "):
            vals = {k: float(v) for k, v in json.loads(line[3:]).items() if k in DIMS and v is not None}
            got.setdefault(arm, {}).setdefault(int(seed), {}).update(vals)
lines = ["VBench: mean of the seeds [the arm's seed-to-seed sd]; against a reference arm on the same seeds: (mean gap, worst seed)"]
summary = {}
for arm in [a for a in ARMS if a in got]:
    cells = []
    summary[arm] = {}
    for dim, short in zip(DIMS, SHORT):
        vals = [got[arm][s][dim] for s in sorted(got[arm]) if dim in got[arm][s]]
        if not vals:
            cells.append(f"{short} -")
            continue
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        summary[arm][dim] = dict(mean=statistics.mean(vals), n=len(vals), sd=sd)
        cells.append(f"{short} {statistics.mean(vals):.4f} n={len(vals)} [{sd:.4f}]")
    lines.append(f"  {arm:5} " + "  ".join(cells))
for arm, ref in (("sol", "def"), ("sol", "full"), ("def", "full")):
    if arm not in got or ref not in got:
        continue
    cells, lower = [], []
    for dim, short in zip(DIMS, SHORT):
        use = sorted(s for s in got[arm] if dim in got[arm][s] and dim in got[ref].get(s, {}))
        if not use:
            cells.append(f"{short} -")
            continue
        gaps = [got[arm][s][dim] - got[ref][s][dim] for s in use]
        summary[arm].setdefault("against", {}).setdefault(ref, {})[dim] = dict(gap=statistics.mean(gaps), worst=min(gaps), n=len(use))
        cells.append(f"{short} ({statistics.mean(gaps):+.4f}, worst {min(gaps):+.4f}, n={len(use)})")
        if statistics.mean(gaps) < -0.01:
            lower.append(short)
    summary[arm].setdefault("lower", {})[ref] = lower
    lines.append(f"  {arm} against {ref}: " + "  ".join(cells) + ("   LOWER: " + ", ".join(lower) if lower else "   not lower on any mean"))
(R / "vbsum.txt").write_text("\n".join(lines) + "\n")
(R / "vbsum.json").write_text(json.dumps(dict(arms=summary, clips=got), indent=1))
print("\n".join(lines))
