#!/usr/bin/env python3
"""t1006: the clip seconds of each arm from a job's results.jsonl (drive_t1006.py), over its steady timed clips
(fasth3_ab.steady: not an arm's first clip, not one of the process's first two), and the reconcile line of each arm:
the four forwards + the stages around them = the whole clip, the residue named.
usage: sum1006.py <results.jsonl>   (the split table: fasth3_ab.py table <results.jsonl>)"""
import json
import statistics
import sys

import fasth3_ab

TARGET = 3.7
recs = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
mean = statistics.mean
out = {}
for arm in ("def", "sol", "full"):
    rs = [r for r in fasth3_ab.steady(recs) if r["arm"] == arm]
    if not rs:
        continue
    sec = {k: round(mean(r["sections_s"][k] for r in rs), 3) for k in rs[0]["sections_s"]}
    steps = [round(mean(r["step_s"][i] for r in rs), 3) for i in range(4)]
    clip = round(mean(r["wall_s"] for r in rs), 3)
    parts = {
        "prompt encode": round(mean(r["to_denoise_s"] for r in rs), 3),
        "4 forwards (each with its stage's set-up)": round(sum(steps), 3),
        "denoise after the last forward": round(sec["denoising"] - mean(r["step_end_s"][-1] for r in rs), 3),
        "decodes (audio + video)": round(sum(v for k, v in sec.items() if k not in ("denoising", "encoder")), 3),
    }
    parts["residue (between stages)"] = round(clip - sum(parts.values()), 3)
    out[arm] = {
        "clips": len(rs), "seeds": [r["seed"] for r in rs], "clip_s": clip,
        "clip_s_range": [min(r["wall_s"] for r in rs), max(r["wall_s"] for r in rs)],
        "step_s": steps, "sections_s": sec, "reconcile": parts,
        "export_s": round(mean(r["export_s"] for r in rs), 3),
        "sol_steps": sorted({json.dumps(r["sol_steps"]) for r in rs}),
        "lowres_lines": sorted({str(r["lowres_line"]) for r in rs}),
        "programs_added": sum(r["programs_added"] for r in rs), "capture_calls": sum(r["capture_calls"] for r in rs),
        "load1": [min(r["load1"] for r in rs), max(r["load1"] for r in rs)], "jobs": sorted({r["job"] for r in rs}),
    }
if "def" in out and "sol" in out:
    out["saved_s"] = {
        "sol against def": round(out["def"]["clip_s"] - out["sol"]["clip_s"], 3),
        "sol against def, 4th forward": round(out["def"]["step_s"][3] - out["sol"]["step_s"][3], 3),
        "gap of sol to %.1f s" % TARGET: round(out["sol"]["clip_s"] - TARGET, 3),
        "gap of def to %.1f s" % TARGET: round(out["def"]["clip_s"] - TARGET, 3),
    }
    if "full" in out:
        out["saved_s"]["sol against full (low-res off)"] = round(out["full"]["clip_s"] - out["sol"]["clip_s"], 3)
        out["saved_s"]["def against full (low-res off)"] = round(out["full"]["clip_s"] - out["def"]["clip_s"], 3)
print(json.dumps(out, indent=1))
