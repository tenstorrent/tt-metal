#!/usr/bin/env python3
"""t914: VBench table per arm and cell against the default decode of the same latents (paired by seed).
Reads the `VB {json}` line of each log in /home/smarton/fasth3/data/t914/vb. Prints one row per arm, cell and
dimension: seeds paired, default mean, arm mean, mean of (arm - default), the worst seed's difference, and
`worse` when the mean difference is under -TOL (TOL is this task's own reading of "not worse": 0.005 on the
0-1 scale, half a VBench point). Writes out/vbtab.json. Model-free; run it again as clips finish."""
import glob, json, os, re, sys

VB = "/home/smarton/fasth3/data/t914/vb"
TOL = 0.005
ARMS = ("o32", "lofi", "both")
CELLS = ("eros10", "eros6", "hf10", "hf6")

scores = {}
for path in sorted(glob.glob(os.path.join(VB, "*.log"))):
    m = re.fullmatch(r"(default|o32|lofi|both)_(eros10|eros6|hf10|hf6)_s(\d+)\.log", os.path.basename(path))
    if not m:
        continue
    for line in open(path, errors="replace"):
        if line.startswith("VB "):
            row = json.loads(line[3:])
            scores[(m.group(1), m.group(2), int(m.group(3)))] = {k: v for k, v in row.items() if k != "tag"}
out = {"tol": TOL, "rows": []}
print(f"{'arm':5} {'cell':7} {'dimension':24} seeds  default    arm     diff    worst   flag")
for arm in ARMS:
    for cell in CELLS:
        seeds = sorted(s for (a, c, s) in scores if a == arm and c == cell and ("default", cell, s) in scores)
        if not seeds:
            print(f"{arm:5} {cell:7} no paired clip scored yet")
            continue
        for dim in sorted(scores[(arm, cell, seeds[0])]):
            ref = [scores[("default", cell, s)][dim] for s in seeds]
            got = [scores[(arm, cell, s)][dim] for s in seeds]
            diff = [g - r for g, r in zip(got, ref)]
            mean = sum(diff) / len(diff)
            flag = "worse" if mean < -TOL else "ok"
            out["rows"].append({"arm": arm, "cell": cell, "dim": dim, "seeds": seeds, "default": sum(ref) / len(ref),
                                "arm_mean": sum(got) / len(got), "diff": mean, "worst": min(diff), "flag": flag})
            print(f"{arm:5} {cell:7} {dim:24} {len(seeds):5d}  {sum(ref)/len(ref):.4f}  {sum(got)/len(got):.4f} "
                  f"{mean:+.4f} {min(diff):+.4f}  {flag}")
json.dump(out, open("/home/smarton/fasth3/data/t914/out/vbtab.json", "w"), indent=1)
print(f"scored: {len(scores)} of 56 clips")
