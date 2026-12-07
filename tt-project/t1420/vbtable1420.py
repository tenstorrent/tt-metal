#!/usr/bin/env python3
"""vbtable1420.py [VB_DIR]: the VBench rows of task 1420 side by side, the authors' render (ref) against ours as served (hfs),
per seed and as the mean over the seeds that have both. Reads the `VB {json}` line of VB_DIR/<arm>-s<seed>-{fast,ms}.log
(written by fasth3-score). RULE-1420.txt has no VBench line: these are supporting rows, printed with their differences and
no verdict. A row not scored yet prints as 'pending'."""
import json, os, sys
d = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1420/vb"
dims = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness"]
def rows(arm, seed):
    out = {}
    for part in ("fast", "ms"):
        p = os.path.join(d, "%s-s%d-%s.log" % (arm, seed, part))
        if os.path.exists(p):
            for line in open(p, errors="replace"):
                if line.startswith("VB "):
                    out.update({k: v for k, v in json.loads(line[3:]).items() if k in dims})
                    break
    return out
tab = {(a, s): rows(a, s) for a in ("ref", "hfs") for s in (42, 43, 44)}
pending, worst = [], (0.0, "")
print("VBench, authors' render | ours as served (difference ours - authors'), 4 s 1344x768 hedgehog ex4, like-for-like encode")
for k in dims:
    cells, pair = [], []
    for s in (42, 43, 44):
        r, o = tab[("ref", s)].get(k), tab[("hfs", s)].get(k)
        if r is None or o is None:
            pending.append("%s s%d (%s)" % (k, s, " and ".join(n for n, v in (("ref", r), ("hfs", o)) if v is None)))
            cells.append("s%d %s | %s" % (s, "%.4f" % r if r is not None else "pending", "%.4f" % o if o is not None else "pending"))
            continue
        pair.append((r, o))
        if abs(o - r) > abs(worst[0]):
            worst = (o - r, "%s s%d" % (k, s))
        cells.append("s%d %.4f | %.4f (%+.4f)" % (s, r, o, o - r))
    if pair:
        mr, mo = sum(p[0] for p in pair) / len(pair), sum(p[1] for p in pair) / len(pair)
        cells.append("mean of %d: %.4f | %.4f (%+.4f)" % (len(pair), mr, mo, mo - mr))
    print("%-22s %s" % (k, "; ".join(cells)))
print("largest difference on one row: %+.4f (%s)" % worst)
print("pending: %s" % (", ".join(pending) if pending else "none"))
sys.exit(1 if pending else 0)
