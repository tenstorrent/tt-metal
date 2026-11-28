#!/usr/bin/env python3
"""t914: VBench table per arm and cell against the default decode of the same latents (paired by seed).
Reads the `VB {json}` line of each log in /home/smarton/fasth3/data/t914/vb: `<arm>_<cell>_s<n>.log` and the
later part logs `.fast.log` (the three fast dimensions) and `.ms.log` (motion_smoothness), merged per clip; a
`.recheck.log` is a second scoring of one dimension of a clip and replaces the first value only in the `recheck`
rows it prints. Prints one row per arm, cell and dimension: seeds paired, default mean, arm mean, mean of
(arm - default), the worst seed's difference, and `worse` when the mean difference is under -TOL (TOL is this
task's own reading of "not worse": 0.005 on the 0-1 scale, half a VBench point). Writes out/vbtab.json with a
VBench verdict per cell: pass (every seed's fast dimensions in, none worse), fail, or pending. Model-free; run it
again as clips finish."""
import glob, json, os, re

VB = "/home/smarton/fasth3/data/t914/vb"
TOL = 0.005
ARMS = ("o32", "lofi", "both")
CELLS = {"eros10": 5, "eros6": 5, "hf10": 2, "hf6": 2}
FAST = ("subject_consistency", "background_consistency", "imaging_quality")

scores, recheck = {}, {}
for path in sorted(glob.glob(os.path.join(VB, "*.log"))):
    m = re.fullmatch(r"(default|o32|lofi|both)_(eros10|eros6|hf10|hf6)_s(\d+)(\.fast|\.ms|\.recheck)?\.log",
                     os.path.basename(path))
    if not m:
        continue
    key = (m.group(1), m.group(2), int(m.group(3)))
    for line in open(path, errors="replace"):
        if line.startswith("VB "):
            row = {k: v for k, v in json.loads(line[3:]).items() if k != "tag"}
            (recheck if m.group(4) == ".recheck" else scores).setdefault(key, {}).update(row)
out = {"tol": TOL, "rows": [], "recheck": [], "verdict": {}}
print(f"{'arm':5} {'cell':7} {'dimension':24} seeds  default    arm     diff    worst   flag")
for arm in ARMS:
    for cell, want in CELLS.items():
        dims = sorted({d for (a, c, s), row in scores.items() if a == arm and c == cell for d in row})
        if not dims:
            print(f"{arm:5} {cell:7} no clip scored yet")
            out["verdict"][f"{arm}-{cell}"] = "pending"
            continue
        flags, full = [], True
        for dim in dims:
            seeds = sorted(s for (a, c, s), row in scores.items() if a == arm and c == cell and dim in row
                           and dim in scores.get(("default", cell, s), {}))
            if dim in FAST and len(seeds) < want:
                full = False
            if not seeds:
                continue
            ref = [scores[("default", cell, s)][dim] for s in seeds]
            got = [scores[(arm, cell, s)][dim] for s in seeds]
            diff = [g - r for g, r in zip(got, ref)]
            mean = sum(diff) / len(diff)
            flag = "worse" if mean < -TOL else "ok"
            flags.append(flag)
            out["rows"].append({"arm": arm, "cell": cell, "dim": dim, "seeds": seeds, "default": sum(ref) / len(ref),
                                "arm_mean": sum(got) / len(got), "diff": mean, "worst": min(diff),
                                "worst_seed": seeds[diff.index(min(diff))], "flag": flag})
            print(f"{arm:5} {cell:7} {dim:24} {len(seeds):5d}  {sum(ref)/len(ref):.4f}  {sum(got)/len(got):.4f} "
                  f"{mean:+.4f} {min(diff):+.4f}  {flag}")
        full = full and all(d in dims for d in FAST)
        out["verdict"][f"{arm}-{cell}"] = "fail" if "worse" in flags and full else "pass" if full else "pending"
for (arm, cell, seed), row in sorted(recheck.items()):
    for dim, value in row.items():
        first = scores.get((arm, cell, seed), {}).get(dim)
        out["recheck"].append({"arm": arm, "cell": cell, "seed": seed, "dim": dim, "first": first, "again": value})
        print(f"recheck {arm:7} {cell:7} s{seed} {dim:24} first {first if first is None else round(first, 4)} "
              f"again {value:.4f}")
json.dump(out, open("/home/smarton/fasth3/data/t914/out/vbtab.json", "w"), indent=1)
print("VBench verdict:", " ".join(f"{k}={v}" for k, v in out["verdict"].items()))
print(f"scored: {len(scores)} of 56 clips (any dimension)")
