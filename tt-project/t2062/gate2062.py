#!/usr/bin/env python3
"""Task 2062: the mechanical checks of a finished job, before its readers run. Exit 0 = every check holds.
python3 gate2062.py <out/jN dir> <arm> [<arm> ...]       (srv is always checked)
Checks: the job's `done` file; 3 timed clips an arm; timed clips have no program cache misses; each arm's forwards ran
dense or sparse as its WANT entry says (the row's sol_steps, which is the pipeline's own rule per forward; the lists'
lengths are the forwards of each stage; a row with sound_listed returns its refine pass's sound) and its
first pass ran at its latent size (the `low-res first stage` log line); a Sol arm logs `attention: Sol-Attn (tau 1.13,
dense steps 2` and a dense arm never logs Sol; every arm's frames differ from srv's on each seed."""
import json, sys
from pathlib import Path

D, S = True, False
WANT = {  # arm: (dense per small forward, dense per full forward, first pass latent rows x columns, Sol arm)
    "srv": ([D] * 8, [D] * 3, "32x56", False),
    "small03": ([D] * 8, [D] * 3, "26x46", False),
    "ssmall": ([D, D] + [S] * 6, [D] * 3, "32x56", True),
    "scard": ([D, D] + [S] * 6, [S] * 3, "32x56", True),
    # job j3, the count of forwards (no size, no Sol): the lists' lengths are the forwards a stage ran
    "w73a": ([D] * 7, [D] * 3, "32x56", False),
    "w63a": ([D] * 6, [D] * 3, "32x56", False),
    "w82a": ([D] * 8, [D] * 2, "32x56", False),
    # task 2062, job j1: the fast recipes (Euler), dense
    "fast31a": ([D] * 3, [D] * 1, "32x56", False),
    # task 2062, job j1: 4 + 1 and 5 + 1, and 3 + 1 with the colour step and the refine pass's sound sent by key
    "e41": ([D] * 4, [D] * 1, "32x56", False),
    "e51": ([D] * 5, [D] * 1, "32x56", False),
    "e31cs": ([D] * 3, [D] * 1, "32x56", False),
}
FIRST_SOUND = set()
out, arms = Path(sys.argv[1]), ["srv"] + [a for a in sys.argv[2:] if a != "srv"]
rows = [json.loads(l) for l in open(out / "clips.jsonl")]
bad = []
if not (out / "done").exists():
    bad.append("no done file")
by = {}
for r in rows:
    by.setdefault(r["arm"], []).append(r)
for arm in arms:
    small, full, latent, sol = WANT[arm]
    t = [r for r in by.get(arm, []) if r.get("kind") == "timed"]
    if len(t) < 3:
        bad.append("%s: %d timed clips" % (arm, len(t)))
    m = sum(sum((r.get("misses") or {}).values()) for r in t)
    if m:
        bad.append("%s: %d program cache misses on timed clips" % (arm, m))
    for r in by.get(arm, []):
        got = r.get("sol_steps") or []
        seen = ([d for s, d in got if s == "small"], [d for s, d in got if s == "full"])
        if seen != (small, full):
            bad.append("%s seed %s %s: forwards dense %s, wanted %s" % (arm, r.get("seed"), r.get("kind"), seen, (small, full)))
            break
    for r in by.get(arm, []):  # job j3's rows: the pipeline's own answer on whose sound the clip returns
        sl = r.get("sound_listed")
        if arm in FIRST_SOUND:  # task 2062: the tree's tables do not list this recipe, so its clip returns the first pass's sound
            if not sl or any(x[1] for x in sl):
                bad.append("%s seed %s %s: the first pass's sound was expected (%s)" % (arm, r.get("seed"), r.get("kind"), sl))
                break
            continue
        if sl is not None and not (sl and all(x[1] for x in sl)):
            bad.append("%s seed %s %s: the refine pass's sound is not listed (%s)" % (arm, r.get("seed"), r.get("kind"), sl))
            break
    text = " ".join(str(l) for r in by.get(arm, []) for l in (r.get("log") or []))
    if "forwards at latent %s" % latent not in text:
        bad.append("%s: no 'low-res first stage ... at latent %s' line" % (arm, latent))
    if sol and "Sol-Attn (tau 1.13, dense steps 2" not in text:
        bad.append("%s: no 'attention: Sol-Attn (tau 1.13, dense steps 2' line" % arm)
    if not sol and "Sol-Attn" in text:
        bad.append("%s: a Sol-Attn line in a dense arm" % arm)
sha = lambda arm: {r["seed"]: r["sha"] for r in by.get(arm, []) if r.get("kind") == "timed" and r.get("sha")}
for arm in arms[1:]:
    a, b = sha("srv"), sha(arm)
    same = [s for s in a if s in b and a[s] == b[s]]
    if same or not (set(a) & set(b)):
        bad.append("%s: frames equal srv's on seeds %s (or no common seed)" % (arm, same))
print("gate %s %s: %s" % (out.name, " ".join(arms[1:]), "ok" if not bad else "; ".join(bad)))
sys.exit(1 if bad else 0)
