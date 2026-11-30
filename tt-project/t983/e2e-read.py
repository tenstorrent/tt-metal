#!/usr/bin/env python3
"""t983: one line per record of an e2e out folder (run983.sh): e2e-read.py <out folder>.
Clip rows: arm, seed, every scalar field, steps reused, sum of step seconds. Then the warm-up record, ARM and whether
`complete` exists."""
import glob, json, os, sys

out = sys.argv[1]
for f in sorted(glob.glob(os.path.join(out, "gen_*.json"))):
    d = json.load(open(f))
    row = {k: v for k, v in d.items() if not isinstance(v, (dict, list))}
    if isinstance(d.get("steps"), list):
        row["n_steps"], row["steps_sum_s"] = len(d["steps"]), round(sum(d["steps"]), 2)
    if "rungs" in d:
        row["rungs"], row["left_out"] = d["rungs"], d.get("left_out")
    print(os.path.basename(f), json.dumps(row, sort_keys=True))
print("ARM:", open(os.path.join(out, "ARM")).read().strip() if os.path.exists(os.path.join(out, "ARM")) else None)
print("complete:", os.path.exists(os.path.join(out, "complete")))
