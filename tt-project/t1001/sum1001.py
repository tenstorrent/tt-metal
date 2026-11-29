#!/usr/bin/env python3
"""t1001: the clip seconds of each arm from a job's results.jsonl (drive_t1001.py), over its steady timed clips
(fasth3_ab.steady: not an arm's first clip, not one of the process's first two), and what the claim needs.
usage: sum1001.py <results.jsonl>   (the split table: fasth3_ab.py table <results.jsonl>)"""
import json
import statistics
import sys

import fasth3_ab

recs = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
out = {}
for arm in ("3", "2", "0"):
    rs = [r for r in fasth3_ab.steady(recs) if r["arm"] == arm]
    if not rs:
        continue
    out[arm] = {
        "clips": len(rs),
        "clip_s": round(statistics.mean(r["wall_s"] for r in rs), 3),
        "clip_s_range": [min(r["wall_s"] for r in rs), max(r["wall_s"] for r in rs)],
        "step_s": [round(statistics.mean(r["step_s"][i] for r in rs), 3) for i in range(4)],
        "sections_s": {k: round(statistics.mean(r["sections_s"][k] for r in rs), 3) for k in rs[0]["sections_s"]},
        "lowres_lines": sorted({str(r["lowres_line"]) for r in rs}),
        "programs_added": sum(r["programs_added"] for r in rs),
        "capture_calls": sum(r["capture_calls"] for r in rs),
        "load1": [min(r["load1"] for r in rs), max(r["load1"] for r in rs)],
        "jobs": sorted({r["job"] for r in rs}),
    }
if "3" in out and "2" in out and "0" in out:
    out["saved_s"] = {"3 against 2": round(out["2"]["clip_s"] - out["3"]["clip_s"], 3),
                      "3 against 0": round(out["0"]["clip_s"] - out["3"]["clip_s"], 3),
                      "gap to 3.7 s": round(out["3"]["clip_s"] - 3.7, 3)}
print(json.dumps(out, indent=1))
