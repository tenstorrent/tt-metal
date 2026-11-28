"""Print one clip length's lines of t864's results.jsonl: sum864.py <results.jsonl> <seconds>."""
import json
import statistics
import sys

recs = [json.loads(line) for line in open(sys.argv[1])]
sec = int(sys.argv[2])
KEYS = ("total", "device", "readback", "readback_join", "blend", "page_faults", "system_s")
for r in recs:
    if r.get("seconds") != sec:
        continue
    p = r.get("profile", {})
    if r["kind"] in ("clip_first", "clip"):
        print(r["kind"], "job", r["job"], r["utc"], "UTC load", r["load1"], "wall", r["wall_s"], "reserve ok", r["reserve_matches"])
        print("  sections", r["sections_s"], "starts", r["section_start_s"], "step ends", r["step_end_s"])
        print("  profile", p)
        print("  log", r["log"])
    elif r["kind"] == "decode":
        print(r["arm"], r["i"], "dropped" if r["dropped"] else "", {k: p.get(k) for k in KEYS}, "same", r["same"], "load", r["load1"])
    else:
        print(r)
for arm in ("base", "new"):
    d = [r["profile"] for r in recs if r.get("seconds") == sec and r["kind"] == "decode" and r["arm"] == arm and not r["dropped"]]
    if d:
        print(arm, "median of", len(d), {k: round(statistics.median(x[k] for x in d), 4) for k in KEYS})
