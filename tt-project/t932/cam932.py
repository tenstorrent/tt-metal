"""t932 camera-motion table: cam932.py <out folder>. Background rows (bg.jsonl of t990/bgstab.py: a pair counts when
the tool calls it valid, both cameras move at least 0.5 px a frame and within 3x of each other), then each clip's
record (wall, reused steps) and the pipeline's own `step cache: reused` lines in run.log."""
import glob
import json
import os
import statistics
import sys

O = sys.argv[1]
rows = [json.loads(line) for line in open(f"{O}/bg.jsonl") if line.strip()] if os.path.exists(f"{O}/bg.jsonl") else []
dense, arm, own = [], [], []
for r in rows:
    if not r.get("valid"):
        print(f'{r.get("label")}: not valid: {r.get("why") or {k: v for k, v in r.items() if k in ("dense", "arm")}}')
        continue
    d, a = r["dense"], r["arm"]
    lo, hi = sorted((d["cam_px"], a["cam_px"]))
    counts = lo >= 0.5 and hi <= 3 * lo
    keep = a["static_frac"] / d["static_frac"] if d.get("static_frac") else None
    print(
        f'{r["label"]:14s} counts={counts} cam_px {d["cam_px"]:.2f} / {a["cam_px"]:.2f} static share '
        f'{d.get("static_frac")} / {a.get("static_frac")} (kept {keep if keep is None else round(keep, 2)}, mask_iou '
        f'{a.get("mask_iou")}) swim_mean {d["swim_mean"]:.3f} -> {a["swim_mean"]:.3f} (x{r.get("ratio_mean")}, own mask '
        f'x{r.get("ratio_own")}) p95 {d["swim_p95"]:.3f} -> {a["swim_p95"]:.3f}'
    )
    if counts:
        dense.append(d["swim_mean"])
        arm.append(a["swim_mean"])
        own.append(r.get("ratio_own"))
if dense:
    line = f"counting pairs {len(dense)}: swim_mean {statistics.mean(dense):.3f} -> {statistics.mean(arm):.3f}"
    line += f" (x{statistics.mean(arm) / statistics.mean(dense):.3f})"
    if len(dense) > 1:
        line += f"; off arm seed-to-seed SD/mean {statistics.stdev(dense) / statistics.mean(dense):.2f}"
    got = [x for x in own if x is not None]
    if got:
        line += f"; own-mask ratio mean {statistics.mean(got):.3f} max {max(got):.3f}"
    print(line)
walls = {}
for f in sorted(glob.glob(f"{O}/gen_*.json")):
    g = json.load(open(f))
    if g.get("arm") == "warmup":
        print(f'warm-up: {json.dumps({k: v for k, v in g.items() if k not in ("host", "steps", "report")})[:400]}')
        continue
    sec = " ".join(f"{k} {v:.2f}" for k, v in (g.get("sections") or {}).items())
    print(
        f'{g["tag"]:24s} arm={g["arm"]:8s} wall {g["wall_s"]:.2f} reused {g.get("reused")} of {len(g["steps"])} '
        f'computed {g.get("computed_step_s")} reused {g.get("reused_step_s")} s/step first={g.get("first")} | {sec}'
    )
    if not g.get("first"):
        walls.setdefault(g["arm"], []).append(g["wall_s"])
for a, w in walls.items():
    print(f"steady clips {a}: n={len(w)} wall mean {statistics.mean(w):.2f} min {min(w):.2f} max {max(w):.2f}")
if os.path.exists(f"{O}/run.log"):
    lines = [x.strip() for x in open(f"{O}/run.log", errors="replace") if "step cache: reused" in x]
    print(f"run.log: {len(lines)} lines 'step cache: reused'")
    for x in lines:
        print("  " + x[-120:])
