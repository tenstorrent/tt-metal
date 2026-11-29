#!/usr/bin/env python3
"""t999 read-out of test_t999_drive.py's results.jsonl (timed clips only; a cell's first clip and each arm's warm clip
are left out). Per cell and arm: each clip's wall seconds, the set-up before the first forward, the four forwards, the
rest (between forwards and after the last, decode included), and the time in prepare_pos_embeds; then the identity
check: per seed the two arms' output digest, and whether it equals task 974's on the code before the cut.
  post999.py [out dir]   (default /home/smarton/fasth3/data/t999/out)
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t999/out")
med = statistics.median


def cut(r):
    den = next(v for k, v in r["section_start_s"].items() if "denois" in k)
    fs, se = r["fwd_start_s"], r["step_end_s"]
    fwd = sum(e - s for s, e in zip(fs, se))
    before = den + fs[0]
    pos = sum(secs for label, start, secs in r.get("parts", []) if "prepare_pos_embeds" in label and start < before)
    return dict(wall=r["wall_s"], before=before, fwd=fwd, rest=r["wall_s"] - before - fwd, pos=pos)


for d in sorted(ROOT.glob("f*")):
    recs = [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines() if l.startswith("{")]
    timed = [r for r in recs if r["kind"] == "timed"]
    print(f"{d.name}: {len(recs)} clips, {len(timed)} timed, done={(d / 'done').exists()}")
    m = {}
    for arm in ("base", "head"):
        cs = [cut(r) for r in timed if r["arm"] == arm]
        if not cs:
            continue
        m[arm] = {k: med(c[k] for c in cs) for k in cs[0]}
        walls = " ".join(f"{c['wall']:.3f}" for c in cs)
        load = [r.get("load1") for r in timed if r["arm"] == arm]
        print(f"  {arm}: wall {walls} (median {m[arm]['wall']:.3f}) | set-up {m[arm]['before']:.3f} | forwards "
              f"{m[arm]['fwd']:.3f} | rest {m[arm]['rest']:.3f} | prepare_pos_embeds {m[arm]['pos'] * 1e3:.1f} ms | load1 {load}")
    if len(m) == 2:
        print("  head - base: " + " | ".join(f"{k} {m['head'][k] - m['base'][k]:+.3f}" for k in m["base"]))
    for seed in sorted({r["seed"] for r in timed}):
        got = {r["arm"]: r for r in timed if r["seed"] == seed}
        same = len(got) == 2 and got["base"]["digest"] == got["head"]["digest"]
        print(f"  seed {seed}: " + " ".join(f"{a}={r['digest']}" for a, r in sorted(got.items()))
              + f" same={same} as_t974={[r.get('t974_same') for _, r in sorted(got.items())]}")
p = ROOT / "problems.txt"
print("problems:", p.read_text().strip() if p.exists() else "none")
