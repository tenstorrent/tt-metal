#!/usr/bin/env python3
"""vb1372.py (task 1372): three-seed VBench means of part A's clips from the fasth3-score logs, and the sentence for
the answer's verdict line. Reading fixed 2026-12-05 19:20 PST, before any score existed: an arm is "worse" on a
dimension when its three-seed mean is more than 0.01 under the comparison row's (dimensions are on a 0-1 scale).
usage: vb1372.py <vb log dir> <out sentence file>"""
import glob, json, os, sys

vb, out = sys.argv[1], sys.argv[2]
ARMS = [("served Mystic 8+3", "v1tm025-ex4s-10-f8-2p"), ("LightX2V 4+3 LCM", "v1nm025lx-ex4s-10-f4-2p"),
        ("Euler-small", "v1nm025lx-ex4s-10-f4-2m"), ("LightX2V one pass", "v1nm025lx-ex4s-10-f4-eu"),
        ("HyperFlow one pass", "v1nm025hf-ex4s-10-f8-eu")]
DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness"]
NAMES = {"subject_consistency": "subject consistency", "background_consistency": "background consistency",
         "imaging_quality": "imaging quality", "motion_smoothness": "motion smoothness"}
vals = {}  # (stem, dim) -> {seed: value}
for f in sorted(glob.glob(os.path.join(vb, "*.log"))):
    stem_seed = os.path.basename(f).rsplit(".", 2)[0]
    stem, seed = stem_seed.rsplit("-s", 1)
    row = None
    for line in open(f, errors="replace"):
        i = line.find("VB {")
        if i >= 0:
            try:
                row = json.loads(line[i + 3:])
            except ValueError:
                pass
    if row:
        for d in DIMS:
            if isinstance(row.get(d), (int, float)):
                vals.setdefault((stem, d), {})[seed] = float(row[d])

def mean(stem, d):
    v = vals.get((stem, d), {})
    return (sum(v.values()) / len(v), len(v)) if v else (None, 0)

lines, missing = [], []
print("arm                  " + "  ".join(f"{d[:22]:>22}" for d in DIMS))
for name, stem in ARMS:
    cells = []
    for d in DIMS:
        v = vals.get((stem, d), {})
        m, n = mean(stem, d)
        cells.append("-" if m is None else f"{m:.3f} ({' '.join(f'{v[s]:.3f}' for s in sorted(v))})")
        if d != "motion_smoothness" or stem.endswith(("2p", "2m")):
            if n < 3:
                missing.append(f"{name} {NAMES[d]} {n} of 3 seeds")
    print(f"{name:20s} " + "  ".join(f"{c:>22}" for c in cells))

def trio(stem):
    return " / ".join("-" if mean(stem, d)[0] is None else f"{mean(stem, d)[0]:.3f}" for d in DIMS[:3])

def worse(stem, base):
    w, both = [], 0
    for d in DIMS:
        a, b = mean(stem, d)[0], mean(base, d)[0]
        if a is not None and b is not None:
            both += 1
            if a < b - 0.01:
                w.append(f"{NAMES[d]} ({a - b:+.3f})")
    return w if both else None

def verdict(n, st, base):
    w = worse(st, base)
    if w is None:
        return f"{n} not scored"
    return f"{n} " + ("worse on " + ", ".join(w) if w else "not worse on any dimension scored")

served, lx1 = ARMS[0][1], ARMS[3][1]
s = "VBench, three-seed means (subject consistency / background consistency / imaging quality, 0 to 1): "
s += "; ".join(f"{n} {trio(st)}" for n, st in ARMS) + ". "
ms = [(n, mean(st, "motion_smoothness")[0]) for n, st in ARMS[:3]]
s += "Motion smoothness: " + ", ".join(f"{n} {'-' if m is None else format(m, '.3f')}" for n, m in ms) + ". "
s += ("Read as fixed before any score existed (worse = more than 0.01 under the row it is set beside). "
      "Beside served: ")
s += "; ".join(verdict(n, st, served) for n, st in ARMS[1:])
s += ". Beside LightX2V one pass (full-resolution steps, same weights): "
s += "; ".join(verdict(n, st, lx1) for n, st in ARMS[1:3]) + ". "
if missing:
    s += "Not scored: " + "; ".join(missing) + ". "
s += "TT Console's clips were not scored here."
open(out, "w").write(s)
print(s)
