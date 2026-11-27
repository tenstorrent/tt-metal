#!/usr/bin/env python3
"""t767: print an A/B of op_ms (median of replays) between two result folders, and the pytest summary of test folders.
Usage: read_ab.py <base out dir> <new out dir> [<test out dir>...]"""
import json, os, re, sys

def rows(d):
    p = os.path.join(d, "results.jsonl")
    return {r["case"]: r for r in map(json.loads, filter(str.strip, open(p)))} if os.path.exists(p) else {}

base, new = rows(sys.argv[1]), rows(sys.argv[2])
dense = base.get("9600/dense", base.get("6144/dense", {})).get("op_ms")
print(f"{'case':34} {'base':>8} {'new':>8} {'change':>8} {'new/dense':>9} {'new/ideal':>9}")
for c, r in new.items():
    b = base.get(c, {}).get("op_ms")
    n, d = r["op_ms"], r.get("density")
    ch = f"{(n / b - 1) * 100:+.1f}%" if b else "-"
    rd = f"{n / dense:.3f}" if dense else "-"
    ri = f"{n / (d * dense):.2f}x" if dense and d else "-"
    print(f"{c:34} {b or 0:8.3f} {n:8.3f} {ch:>8} {rd:>9} {ri:>9}  spread {min(r['all_ms']):.3f}-{max(r['all_ms']):.3f}")
if not new:
    print(f"no results in {sys.argv[2]}")
for d in sys.argv[3:]:
    p = os.path.join(d, "run.log")
    if not os.path.exists(p):
        print(f"{d}: no run.log")
        continue
    t = open(p, errors="replace").read()
    s = re.findall(r"=+ (.*(?:passed|failed|error).*) =+", t)
    f = re.findall(r"^(?:FAILED|ERROR) .*$", t, re.M)
    print(f"{os.path.basename(d)}: {s[-1] if s else 'no pytest summary'}")
    for l in f[:10]:
        print("  " + l[:200])
