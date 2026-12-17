#!/usr/bin/env python3
"""scale2005.py <prof.json> <ops.csv>: per timed decode and per op class (small groups and decoder ops), how many of its
op ids the CSV holds on every device, the mean chip time of those ids, and the class total at full count (mean x calls).
A bound for a partial capture: it assumes the lost frames are not biased towards one class (checked by the coverage column)."""
import collections
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from split2005 import SMALL, load  # noqa: E402

J = json.load(open(sys.argv[1]))
df = load(sys.argv[2])
ndev = df.dev.nunique()
per = df.groupby("g").agg(n=("dev", "nunique"), ns=("ns", "sum"))
per["ns"] = per.ns / ndev
ops = [r for r in J["recs"] if r[0] == "o"]
sdpa = [r[3] for r in ops if r[1].endswith("scaled_dot_product_attention")]
shift = max((df[df.g.isin([g + s for g in sdpa])].ns.sum(), s) for s in (0, 1))[1]
for d in J["decs"]:
    if not d["timed"] and "--all" not in sys.argv:
        continue
    lo, hi = d["op0"], d["op1"]
    small = {g: nm for nm, i0, i1 in J["ranges"] if i0 >= lo and i1 <= hi for g in range(i0, i1)}
    calls = collections.Counter()
    got = collections.Counter()
    ns = collections.Counter()
    for _k, name, _o, i0, i1, _dep, _s in ops:
        op = name.split(".")[-1]
        for g in range(max(i0, lo), min(i1, hi)):
            key = (
                f"small: {small[g]} | {op}"
                if g in small
                else f"outside: {op}"
                if op in ("typecast", "all_gather", "mesh_partition", "clamp", "clip", "to_layout")
                else f"decoder: {op}"
            )
            calls[key] += 1
            r = per.n.get(g + shift)
            if r == ndev:
                got[key] += 1
                ns[key] += per.ns[g + shift]
    print(f"\n== {d['cell']} {'timed' if d['timed'] else 'warm'} decode, {hi - lo} ids, wall {d['wall_s']:.3f}")
    tot_s = tot_f = 0.0
    for k in sorted(calls, key=lambda k: -(ns[k] / max(got[k], 1) * calls[k])):
        m = ns[k] / got[k] if got[k] else 0.0
        full = m * calls[k] / 1e9
        tot_f += full
        tot_s += ns[k] / 1e9
        if k.startswith(("small", "outside")) or full > 0.01:
            print(
                f"  {full:8.4f} s full  {ns[k] / 1e9:8.4f} s seen  calls {calls[k]:5d} seen {got[k]:5d} ({100 * got[k] / calls[k]:3.0f}%)  {k}"
            )
    sm = sum(ns[k] / max(got[k], 1) * calls[k] for k in calls if k.startswith("small")) / 1e9
    print(f"  small ops at full count: {sm:.4f} s; all classes at full count {tot_f:.4f} s (seen {tot_s:.4f} s)")
