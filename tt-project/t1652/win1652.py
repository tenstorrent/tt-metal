"""Task 1652 step 1: the per-block row-max window table from hook1652.py's rows.

Usage: win1652.py <out dir with win1652t/ and win1652e/> <qkgain-1643.txt>
Gate and kill rule: NOTES.md (commit 37e7a01b912f). S_b is the gain file's `bound_max` (never its tight_* columns).
A block qualifies when, over every read of both cells, hi <= S_b and S_b - lo <= 50.
Candidate B: the per-row bound minus the row max; a block fails B when more than 1 row in 10,000 is over 60 loose.
Candidate C: the row max minus the max over the first K chunk; a block fails C when any row is over 30.
"""
import glob
import json
import re
import sys

out, gain = sys.argv[1], sys.argv[2]
S = {}
for line in open(gain):
    if line.startswith("GAIN "):
        g = json.loads(line[5:])
        m = re.fullmatch(r"transformer_blocks\.(\d+)\.attn", g["block"])
        if m:
            S[int(m.group(1))] = float(g["bound_max"])
blocks = sorted(S)
assert len(blocks) == 47, len(blocks)
MS = {9216: 137.3 / 47, 9728: 155.1 / 47}  # task 1643: ms a forward the max pass costs, a block

rows, clips = [], {}
for f in sorted(glob.glob(f"{out}/win1652*/win.*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        rows.append(r)
        clips.setdefault((r["nl"], r["clip"], r["job"]), []).append(r)
print(f"reads: {len(rows)} in {len(clips)} clips")
for (nl, clip, job), rs in sorted(clips.items()):
    chk = [r["chk"] for r in rs if "chk" in r]
    print(
        f"  {clip} {job}: nl {nl}, logical {rs[0]['logical']}, {len(rs)} reads, forwards {sorted({r['fwd'] for r in rs})}, "
        f"rows {rs[0]['rows']}, ms a read {sum(r['ms'] for r in rs) / len(rs):.0f}, modes {rs[-1]['mode']}, "
        f"B min {min(r['B']['min'] for r in rs):.2f}, check {chk}"
    )
for f in sorted(glob.glob(f"{out}/win1652*/prof.*.json")):
    d = json.load(open(f))
    print(
        f"  {f.split('/')[-1]}: reads {d.get('reads')}, ring calls {d.get('calls')}, errors {d.get('errs')[:4]}, "
        f"calls at step ends {[m['calls'] for m in d.get('marks', [])][-8:]}, ended {d.get('ended')}"
    )

print(
    "\nblock  S_b      hi      lo  S_b-lo  width  data bound  B max   B>60 share  C max  C>30  local>30  qualifies  B ok  C ok"
)
tab = []
for c, b in enumerate(blocks):
    rs = [r for r in rows if r["call"] == c]
    if not rs:
        continue
    hi, lo = max(r["hi"] for r in rs), min(r["lo"] for r in rs)
    n = sum(r["B"]["n"] for r in rs)
    b60 = sum(r["B"]["gt60"] for r in rs)
    t = {
        "block": b,
        "S": S[b],
        "hi": hi,
        "lo": lo,
        "reads": len(rs),
        "bound_hi": max(r["bound_hi"] for r in rs),
        "Bmax": max(r["B"]["max"] for r in rs),
        "B60": b60 / n,
        "Cmax": max(r["C"]["max"] for r in rs),
        "C30": sum(r["C"]["gt30"] for r in rs),
        "Cl30": sum(r["Cl"]["gt30"] for r in rs),
        "cells": {
            nl: (max(r["hi"] for r in rs if r["nl"] == nl), min(r["lo"] for r in rs if r["nl"] == nl))
            for nl in sorted({r["nl"] for r in rs})
        },
    }
    t["A"] = hi <= S[b] and S[b] - lo <= 50
    t["A_cell"] = {nl: h <= S[b] and S[b] - l <= 50 for nl, (h, l) in t["cells"].items()}
    t["B"] = t["B60"] <= 1e-4
    t["C"] = t["C30"] == 0
    tab.append(t)
    print(
        f"{b:5d} {S[b]:8.1f} {hi:7.2f} {lo:7.2f} {S[b] - lo:7.2f} {hi - lo:6.2f} {t['bound_hi']:10.2f} {t['Bmax']:6.1f} "
        f"{t['B60']:11.6f} {t['Cmax']:6.1f} {t['C30']:5d} {t['Cl30']:9d}  {'yes' if t['A'] else 'no':9s}  "
        f"{'yes' if t['B'] else 'no':4s}  {'yes' if t['C'] else 'no'}"
    )

nA, nB, nC = (sum(t[k] for t in tab) for k in "ABC")
first = {
    "blocks_read": len(tab),
    "qualify": nA,
    "qualify_blocks": [t["block"] for t in tab if t["A"]],
    "B_ok": nB,
    "B_fail": len(tab) - nB,
    "C_ok": nC,
    "C_fail_blocks": [t["block"] for t in tab if not t["C"]],
    "width_le_50": sum(t["hi"] - t["lo"] <= 50 for t in tab),
    "above_S": [t["block"] for t in tab if t["hi"] > t["S"]],
    "bound_above_S": [t["block"] for t in tab if t["bound_hi"] > t["S"] + 0.5],
}
for nl, ms in MS.items():
    q = sum(t["A_cell"].get(nl, False) for t in tab)
    first[f"nl{nl}"] = {
        "qualify": q,
        "ms_a_forward": round(q * ms, 1),
        "s_a_clip": round(q * ms * 6 / 1000, 3),
        "C_s_a_clip_if_all": round(nC * ms * 6 / 1000 * 31 / 32, 3),
    }
first["kill"] = bool(nA < 19 and len(tab) - nB > 27)
print("\nFIRST1652 " + json.dumps(first))
