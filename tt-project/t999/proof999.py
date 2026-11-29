"""t999: check the device job's records for the landing and write them as one proof file.
  python3 -I proof999.py <out dir> <full sha the job ran> <proof.json>
Exit 0: every cell is done on that sha, with 3 timed clips an arm, the same output digest in both arms for every seed
and no problem line. 3: the proof is not complete (the reasons are printed). 5: the output is the same, but the head's
median clip is more than 0.10 s slower than the base's in a cell (a run must judge that before a push)."""
import json
import statistics
import sys
from pathlib import Path

out, sha, dest = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
CELLS = {"f243_fl2v": "lx-fl2v-10s", "f243_i2v": "lx-i2v-10s", "f158_fl2v": "lx-fl2v-6s"}
med = statistics.median
bad, slow, proof = [], [], {"sha": sha, "cells": {}}


def cut(r):  # as post999.py
    den = next(v for k, v in r["section_start_s"].items() if "denois" in k)
    fs, se = r["fwd_start_s"], r["step_end_s"]
    fwd = sum(e - s for s, e in zip(fs, se))
    before = den + fs[0]
    pos = sum(secs for label, start, secs in r.get("parts", []) if "prepare_pos_embeds" in label and start < before)
    return dict(wall=r["wall_s"], before=before, fwd=fwd, rest=r["wall_s"] - before - fwd, pos=pos)


done = out / "all.done"
if not done.exists() or not done.read_text().startswith(sha):
    bad.append(f"all.done does not name {sha[:12]}: {done.read_text().strip() if done.exists() else 'missing'}")
else:
    proof["job"] = done.read_text().split()[-1]
if (out / "problems.txt").exists():
    bad.append("problems.txt: " + (out / "problems.txt").read_text().strip()[:600])
for cell, name in CELLS.items():
    f = out / cell / "results.jsonl"
    if not (out / cell / "done").exists() or not f.exists():
        bad.append(f"{cell}: not done")
        continue
    timed = [r for r in map(json.loads, (l for l in f.read_text().splitlines() if l.startswith("{"))) if r["kind"] == "timed"]
    c = proof["cells"][name] = {"cell": cell, "same": {}}
    for arm in ("base", "head"):
        rows = [r for r in timed if r["arm"] == arm]
        if len(rows) != 3:
            bad.append(f"{cell} {arm}: {len(rows)} timed clips, not 3")
            continue
        cs = [cut(r) for r in rows]
        c[arm] = {k: round(med(x[k] for x in cs), 4) for k in cs[0]}
        c[arm]["walls"] = [r["wall_s"] for r in rows]
        c[arm]["sections"] = {k: round(med(r["sections_s"].get(k, 0.0) for r in rows), 4) for k in rows[0]["sections_s"]}
        c[arm]["interpolations"] = [r["interpolations"] for r in rows]
        c[arm]["load1"] = [r.get("load1") for r in rows]
    for seed in sorted({r["seed"] for r in timed}):
        got = {r["arm"]: r["digest"] for r in timed if r["seed"] == seed}
        c["same"][str(seed)] = len(got) == 2 and got["base"] == got["head"]
        if not c["same"][str(seed)]:
            bad.append(f"{cell} seed {seed}: the arms' output differs or one is missing: {got}")
    if "base" in c and "head" in c and c["head"]["wall"] > c["base"]["wall"] + 0.10:
        slow.append(f"{cell}: head {c['head']['wall']:.3f} s against base {c['base']['wall']:.3f} s")
proof["bad"], proof["slow"] = bad, slow
Path(dest).write_text(json.dumps(proof, indent=1) + "\n")
print("\n".join(bad + slow) or f"proof complete on {sha[:12]}: same output in both arms, 3 cells x 3 seeds")
sys.exit(3 if bad else 5 if slow else 0)
