#!/usr/bin/env python3
"""Task 1998: the mechanical checks of a finished job, before the next one is sent. Exit 0 = every check holds.
python3 gate1998.py <out/jN dir> <sparse arm or -> [<dense arm> ...]
Checks: the job's `done` file; 3 timed clips an arm; the sparse arm's clips log `attention: Sol-Attn (tau 1.13, dense steps 0`
and the dense arms' never log Sol; timed clips have no program cache misses; the sparse arm's frames differ from srv's."""
import json, sys
from pathlib import Path

out, sparse, dense = Path(sys.argv[1]), sys.argv[2], sys.argv[3:] or ["srv"]
rows = [json.loads(l) for l in open(out / "clips.jsonl")]
bad = []
if not (out / "done").exists():
    bad.append("no done file")
by = {}
for r in rows:
    by.setdefault(r["arm"], []).append(r)
for arm in dense + ([sparse] if sparse != "-" else []):
    t = [r for r in by.get(arm, []) if r.get("kind") == "timed"]
    if len(t) < 3:
        bad.append("%s: %d timed clips" % (arm, len(t)))
    m = sum(sum((r.get("misses") or {}).values()) for r in t)
    if m:
        bad.append("%s: %d program cache misses on timed clips" % (arm, m))
    text = " ".join(str(l) for r in by.get(arm, []) for l in (r.get("log") or []))
    if arm == sparse and "Sol-Attn (tau 1.13, dense steps 0" not in text:
        bad.append("%s: no 'attention: Sol-Attn (tau 1.13, dense steps 0' line" % arm)
    if arm != sparse and "Sol-Attn" in text:
        bad.append("%s: a Sol-Attn line in a dense arm" % arm)
if sparse != "-":
    sha = lambda arm: {r["seed"]: r["sha"] for r in by.get(arm, []) if r.get("kind") == "timed" and r.get("sha")}
    a, b = sha("srv"), sha(sparse)
    same = [s for s in a if s in b and a[s] == b[s]]
    if same or not (set(a) & set(b)):
        bad.append("%s: frames equal srv's on seeds %s (or no common seed)" % (sparse, same))
print("gate %s %s: %s" % (out.name, sparse, "ok" if not bad else "; ".join(bad)))
sys.exit(1 if bad else 0)
