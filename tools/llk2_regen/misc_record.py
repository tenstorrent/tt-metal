#!/usr/bin/env python3
"""usage: misc_record.py <commit> <out dir> [case ...] -- record each non-negative compare result in <out dir> as a
`regen item attempt` (correctness phase) on the item named by the case's meta.kernel; --dry prints the commands."""
import glob, json, os, subprocess, sys

REGEN = "/localdev/pmilenkovic/llk2-model-regen/bin/regen"
RUN = "/localdev/pmilenkovic/llk2-model-regen/runs/wan22_t2v_qb2-20261211-2106"
dry = "--dry" in sys.argv
args = [a for a in sys.argv[1:] if a != "--dry"]
commit, out, only = args[0], args[1], set(args[2:])
for f in sorted(glob.glob(os.path.join(out, "*.json"))):
    r = json.load(open(f))
    name = r.get("name") or ""
    if name.startswith(("neg_", "negk_")) or (only and name not in only):
        continue
    item = (r.get("meta") or {}).get("kernel")
    if not item:
        print("skip (no meta.kernel)", f)
        continue
    cmd = [REGEN, "item", "attempt", RUN, item, "--commit", commit, "--evidence", f, "--phase", "correctness"]
    outs = r.get("outputs") or []
    if r.get("verdict") in ("pass", "fail") and outs:
        pcc = min(o["checks"].get("pcc", {}).get("value", 1.0) for o in outs)
        rel = max(o["checks"].get("max_rel", {}).get("value", 0.0) for o in outs)
        mabs = max(o.get("metrics", {}).get("max_abs") or 0.0 for o in outs)
        ulp = [o["checks"]["ulp"]["value"] for o in outs if "ulp" in o["checks"]]
        nf = max(o["checks"].get("nonfinite", {}).get("value", 0) for o in outs)
        cmd += [
            "--pcc",
            str(pcc),
            "--max-rel",
            str(rel),
            "--max-abs",
            str(mabs),
            "--nonfinite",
            str(nf),
            "--meets",
            "auto",
        ]
        if ulp:
            cmd += ["--ulp", str(max(ulp))]
        if all(o.get("metrics", {}).get("bit_exact") for o in outs):
            cmd.append("--bit-exact")
    else:
        cmd += ["--outcome", "crash"]
    cmd += ["--wall-s", str(round((r.get("b") or {}).get("wall_s") or 0, 2))]
    print(" ".join(cmd[3:]))
    if not dry:
        subprocess.run(cmd, check=False)
