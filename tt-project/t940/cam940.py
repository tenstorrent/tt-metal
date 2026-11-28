"""t940 camera-motion table: cam940.py <out folder>. Background rows (bg.jsonl; a clip counts when the background
tool calls it valid and its dense cam_px is above 0.3), the default path's cache reports, VBench means per arm."""
import glob
import json
import os
import sys

O = sys.argv[1]
rows = [json.loads(line) for line in open(f"{O}/bg.jsonl") if line.strip()]
tot = [0.0, 0.0, 0]
for r in rows:
    if not r.get("valid"):
        print(f'{r.get("label")}: not valid: {r.get("why") or r}')
        continue
    d, a = r["dense"], r["arm"]
    counts = d["cam_px"] > 0.3
    print(
        f'{r["label"]:14s} counts={counts} stride={r.get("stride")} cam_px {d["cam_px"]:.2f} / {a["cam_px"]:.2f} '
        f'static_frac {d.get("static_frac")} / {a.get("static_frac")} swim_mean {d["swim_mean"]:.3f} -> '
        f'{a["swim_mean"]:.3f} (x{r.get("ratio_mean")}) p95 {d["swim_p95"]:.3f} -> {a["swim_p95"]:.3f} '
        f'warp {d["warp_err"]:.2f} -> {a["warp_err"]:.2f}'
    )
    if counts:
        tot = [tot[0] + d["swim_mean"], tot[1] + a["swim_mean"], tot[2] + 1]
if tot[2]:
    print(f"counting clips {tot[2]}: swim_mean {tot[0] / tot[2]:.3f} -> {tot[1] / tot[2]:.3f} (x{tot[1] / tot[0]:.3f})")
for f in sorted(glob.glob(f"{O}/gen_*.json")):
    g = json.load(open(f))
    print(f'{g["tag"]:22s} cache={g["cache"]} wall {g["wall_s"]:.2f} reused {g.get("reused")} of {len(g["steps"])}'
          f' no_report={g.get("no_report", False)} first_in_job={g.get("first_in_job")}')
vb = {}
for f in glob.glob(f"{O}/vb/*.log"):
    for line in open(f, errors="replace"):
        if line.startswith("VB "):
            rec = json.loads(line[3:])
            tag = rec.pop("tag").removesuffix("_ms")
            vb.setdefault(tag, {}).update(rec)
dims = sorted({k for v in vb.values() for k in v})
for arm in ("off", "default"):
    for dim in dims:
        vals = [v[dim] for t, v in sorted(vb.items()) if t.endswith("_" + arm) and dim in v]
        if vals:
            print(f"vbench {arm:8s} {dim:24s} mean {sum(vals) / len(vals):.4f} n={len(vals)} " + " ".join(f"{x:.3f}" for x in vals))
