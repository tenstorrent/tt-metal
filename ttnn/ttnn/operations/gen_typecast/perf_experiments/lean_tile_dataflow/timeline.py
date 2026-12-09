"""timeline.py <ops csv> <profile_log_device.csv>: per signpost block (case_variant), median over launches 2..N of the
per-RISC KERNEL start / end (cycles from the program's earliest FW start, max over cores) and G6 zones if present."""
import csv, statistics as st, sys
from collections import defaultdict

blk, cur = {}, None
for r in csv.DictReader(open(sys.argv[1])):
    if r.get("OP TYPE") == "signpost":
        cur = r["OP CODE"][1:] if r["OP CODE"].startswith("B") else None
        continue
    if cur and r["GLOBAL CALL COUNT"].strip():
        blk.setdefault(cur, []).append(int(r["GLOBAL CALL COUNT"]))
if not blk:  # no signposts in this CSV: dispatch order = cases x variants x L (argv 3, 4, 5)
    cases, vs = sys.argv[3].split(","), sys.argv[4].split(",")
    L = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    ids = [int(r["GLOBAL CALL COUNT"]) for r in csv.DictReader(open(sys.argv[1])) if r["GLOBAL CALL COUNT"].strip()]
    assert len(ids) == len(cases) * len(vs) * L, len(ids)
    names = [f"{c}_{v}" for c in cases for v in vs]
    blk = {n: ids[i * L : (i + 1) * L] for i, n in enumerate(names)}
want = {rid: k for k, ids in blk.items() for rid in ids[1:]}
ev = defaultdict(list)
with open(sys.argv[2]) as f:
    next(f)
    next(f)
    for r in csv.reader(f):
        rid = int(r[7])
        if rid in want:
            ev[rid].append(r)
res = defaultdict(lambda: defaultdict(list))
for rid, rs in ev.items():
    t0 = min(int(r[5]) for r in rs if r[10].endswith("-FW"))
    open_, z = {}, defaultdict(lambda: [None, None])
    for r in rs:
        key = (r[1], r[2], r[3], r[10])
        t = int(r[5]) - t0
        if r[11] == "ZONE_START":
            open_[key] = t
        elif r[11] == "ZONE_END" and key in open_:
            zk = (r[3], r[10])
            s = open_.pop(key)
            a = z[zk]
            a[0] = s if a[0] is None else max(a[0], s)
            a[1] = t if a[1] is None else max(a[1], t)
    for zk, (s, e) in z.items():
        res[want[rid]][zk].append((s, e))
for k in blk:
    print(f"== {k}")
    for zk in sorted(res[k], key=lambda q: st.median(s for s, _ in res[k][q])):
        if zk[1].endswith("-FW"):
            continue
        l = res[k][zk]
        print(f"   {zk[0]:8s} {zk[1]:18s} start {st.median(s for s,_ in l):6.0f}  end {st.median(e for _,e in l):6.0f}")
