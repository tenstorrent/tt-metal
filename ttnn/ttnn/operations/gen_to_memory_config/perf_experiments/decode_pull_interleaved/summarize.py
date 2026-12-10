"""summarize.py <csv> <launches.jsonl>: per case and side, median device ns (launch 0 dropped)."""
import json, statistics, sys

sys.path.insert(0, "/localdev/pmilojevic/campaign/group6/ab/to_memory_config_r7")
from ab_parse import windows

wins = windows(sys.argv[1])
recs = [json.loads(l) for l in open(sys.argv[2])]
launches = [r for r in recs if r["event"] == "launch"]
wins = wins[len(wins) - len(launches) :]
out = {}
for r, w in zip(launches, wins):
    if r["launch"] == 0 or "error" in r:
        continue
    out.setdefault((r["case"], r["side"]), []).append(sum(float(x["DEVICE KERNEL DURATION [ns]"] or 0) for x in w))
for (c, s), v in sorted(out.items()):
    print(f"{c:8s} {s:6s} median={statistics.median(v):8.1f} min={min(v):8.1f} n={len(v)}")
for e in [r for r in recs if "error" in r]:
    print("ERROR", e["case"], e["side"], e["error"][:300])
