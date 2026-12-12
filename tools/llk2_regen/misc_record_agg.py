#!/usr/bin/env python3
"""usage: misc_record_agg.py <commit> <out dir> [--dry] -- one `regen item attempt` per variant item over all
non-negative cases in <out dir> (worst pcc / max_rel / max_abs / ulp over the variant's shapes; bit-exact only if all
are); the evidence is the out dir's summary.txt. mm_3bfb4bd3_t* cases also count for the mcast tail item when the
B trace ran mcast_tail_reservation as 2.0."""
import glob, json, os, subprocess, sys

REGEN = "/localdev/pmilenkovic/llk2-model-regen/bin/regen"
RUN = "/localdev/pmilenkovic/llk2-model-regen/runs/wan22_t2v_qb2-20261211-2106"
TAIL = "k:matmul_mcast_tail_reservation_eec1acaf"
dry = "--dry" in sys.argv
commit, out = [a for a in sys.argv[1:] if a != "--dry"][:2]
agg = {}
for f in sorted(glob.glob(os.path.join(out, "*.json"))):
    r = json.load(open(f))
    name = r.get("name") or ""
    if name.startswith(("neg_", "negk_")):
        continue
    items = [(r.get("meta") or {}).get("kernel")]
    for k in glob.glob(os.path.join(out, "trace_" + name, "kernels-*.jsonl")):
        if any(json.loads(l).get("llk2") and "mcast_tail" in json.loads(l).get("source", "") for l in open(k)):
            items.append(TAIL)
    outs = r.get("outputs") or []
    for it in items:
        a = agg.setdefault(
            it, {"n": 0, "pcc": 1.0, "rel": 0.0, "abs": 0.0, "ulp": None, "nf": 0, "be": True, "ok": True, "wall": 0.0}
        )
        a["n"] += 1
        a["wall"] += (r.get("b") or {}).get("wall_s") or 0
        if r.get("verdict") not in ("pass", "fail") or not outs:
            a["ok"] = False
            continue
        for o in outs:
            c, m = o["checks"], o.get("metrics", {})
            a["pcc"] = min(a["pcc"], c.get("pcc", {}).get("value", 1.0))
            a["rel"] = max(a["rel"], c.get("max_rel", {}).get("value", 0.0))
            a["abs"] = max(a["abs"], m.get("max_abs") or 0.0)
            a["nf"] = max(a["nf"], c.get("nonfinite", {}).get("value", 0))
            if "ulp" in c:
                a["ulp"] = max(a["ulp"] or 0, c["ulp"]["value"])
            a["be"] = a["be"] and bool(m.get("bit_exact"))
ev = os.path.join(out, "summary.txt")
for it, a in sorted(agg.items()):
    cmd = [
        REGEN,
        "item",
        "attempt",
        RUN,
        it,
        "--commit",
        commit,
        "--evidence",
        ev,
        "--phase",
        "correctness",
        "--wall-s",
        str(round(a["wall"], 1)),
    ]
    if not a["ok"]:
        cmd += ["--outcome", "crash"]
    else:
        cmd += [
            "--pcc",
            str(a["pcc"]),
            "--max-rel",
            str(a["rel"]),
            "--max-abs",
            str(a["abs"]),
            "--nonfinite",
            str(a["nf"]),
            "--meets",
            "auto",
        ]
        if a["ulp"] is not None:
            cmd += ["--ulp", str(a["ulp"])]
        if a["be"]:
            cmd.append("--bit-exact")
    print(it, f"shapes={a['n']}", " ".join(cmd[6:]))
    if not dry:
        subprocess.run(cmd, check=False)
