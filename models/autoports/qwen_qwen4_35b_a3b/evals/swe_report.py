#!/usr/bin/env python3
"""Combine grading, scan and audit into <run>/report.json (+ per-difficulty table)."""
import argparse
import collections
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
a = ap.parse_args()
subprocess.run([sys.executable, os.path.join(HERE, "swe_scan.py"), "--swe", a.run])
subprocess.run([sys.executable, os.path.join(HERE, "fetch_audit.py"), "--run", a.run])
au = json.load(open(os.path.join(a.run, "audit.json")))
fl = json.load(open(os.path.join(a.run, "flags.json")))
diff = {}
from tasks_util import load_tasks

t = load_tasks()["swe"]
for x in t["short"] + t["swe100"]:
    diff[x["id"]] = x["difficulty"]
resolved = (
    set(json.load(open(os.path.join(a.run, "run.grade.json"))).get("resolved_ids", []))
    if os.path.exists(os.path.join(a.run, "run.grade.json"))
    else set()
)
by = collections.defaultdict(lambda: [0, 0, 0])
for i in au["hits"]:
    b = by[diff.get(i, "?")]
    b[0] += 1
    b[1] += i in resolved
    b[2] += i in resolved and not au["hits"][i]
sc = json.load(open(os.path.join(a.run, "scan.json")))
rep = dict(
    n=au["n"],
    raw=au["raw_resolved"],
    audited=au["audited_resolved"],
    raw_pct=au["raw_pct"],
    audited_pct=au["audited_pct"],
    raw_ci95=au["raw_ci95"],
    audited_ci95=au["audited_ci95"],
    by_difficulty={k: dict(n=v[0], raw=v[1], audited=v[2]) for k, v in by.items()},
    exit_status=dict(collections.Counter(v["exit_status"] for v in sc.values())),
    calls_median=sorted(v["calls"] for v in sc.values())[len(sc) // 2] if sc else None,
    completion_tokens_total=sum(v["completion_tokens"] for v in sc.values()),
    cut_at_cap_calls=sum(v["cut"] for v in sc.values()),
    flagged_by_scan=[k for k, v in sc.items() if v["flags"]],
    limits=dict(step_limit=fl["flags"]["step_limit"], wall_time_limit=fl["flags"]["wall_time_limit"]),
    network="open",
)
json.dump(rep, open(os.path.join(a.run, "report.json"), "w"), indent=1)
print(json.dumps(rep, indent=1))
