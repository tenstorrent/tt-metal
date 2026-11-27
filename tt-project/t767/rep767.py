#!/usr/bin/env python3
"""t767: report of a fetched exabox batch (exa767.sh): same-job A/B pairs with traced and eager op time, nightly counts.
Usage: rep767.py <fetched run dir> [arm ...]   (default arm: s2nc)"""
import glob, json, os, sys

D = sys.argv[1]
ARMS = sys.argv[2:] or ["s2nc"]

def rows(d):
    p = os.path.join(d, "results.jsonl")
    return {r["case"]: r for r in map(json.loads, filter(str.strip, open(p)))} if os.path.exists(p) else {}

def f(x, w=8):
    return f"{x:{w}.3f}" if isinstance(x, (int, float)) else f"{'-':>{w}}"

for m in sorted(glob.glob(os.path.join(D, "**", "done.ab*"), recursive=True)):
    u, j, R = os.path.basename(m)[5:], open(m).read().strip(), os.path.dirname(m)
    base = rows(f"{R}/out_base_{u}_{j}")
    dense = next((r["op_ms"] for c, r in base.items() if c.endswith("/dense")), None)
    for a in ARMS:
        new = rows(f"{R}/out_{a}_{u}_{j}")
        print(f"\n== {u} ({j}) base against {a}; dense {f(dense).strip()} ms; times in ms (median of replays)")
        print(f"{'case':32} {'density':>7} {'base':>8} {a:>8} {'change':>7} {'base eager':>10} {a + ' eager':>10} {'eager-traced':>12} {'new/dense':>9} {'ideal':>6}")
        for c, b in base.items():
            n = new.get(c, {})
            d, bo, no = b.get("density"), b["op_ms"], n.get("op_ms")
            ch = f"{(no / bo - 1) * 100:+.1f}%" if no else "-"
            be = b.get("eager_op_ms")
            print(f"{c:32} {f(d, 7)} {f(bo)} {f(no)} {ch:>7} {f(be, 10)} {f(n.get('eager_op_ms'), 10)} {f(be - bo if be else None, 12)} "
                  f"{f((no or bo) / dense if dense else None, 9)} {f(d if d else None, 6)}  base spread {min(b['all_ms']):.2f}-{max(b['all_ms']):.2f}")
for p in sorted(glob.glob(os.path.join(D, "**", "nightly_*", "status.txt"), recursive=True)):
    d = os.path.dirname(p)
    st = [l.split() for l in open(p) if l.strip()]
    nr = [l.strip() for l in open(f"{d}/noresult.txt")] if os.path.exists(f"{d}/noresult.txt") else []
    ids = sum(1 for l in open(f"{d}/ids.txt") if l.strip()) if os.path.exists(f"{d}/ids.txt") else 0
    cnt = {s: sum(1 for x in st if x[-1] == s) for s in ("PASSED", "FAILED", "ERROR", "SKIPPED")}
    print(f"\n== {os.path.basename(d)}: {cnt} no result {len(nr)} of {ids} ids")
    for x in [x for x in st if x[-1] in ("FAILED", "ERROR")][:10] + [[l] for l in nr[:10]]:
        print("  " + " ".join(x)[:220])
for p in sorted(glob.glob(os.path.join(D, "**", "profile_log_device.csv.gz"), recursive=True)):
    print(f"\nprofile: {p} ({os.path.getsize(p) >> 20} MB): gunzip beside it, then reduce767.py <its folder>")
print("\nmarkers:", " ".join(sorted(os.path.basename(x) for k in ("done.*", "fail.*", "try.*") for x in glob.glob(os.path.join(D, "**", k), recursive=True))))
