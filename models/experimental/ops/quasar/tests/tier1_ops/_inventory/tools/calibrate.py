# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Compare static extraction (extract/<cluster>.json) with a graph-captured suite's CASES."""
import ast, glob, json, sys, collections

cap_dir, extract = sys.argv[1], sys.argv[2]


def load_cases(path):
    t = ast.parse(open(path).read())
    for n in t.body:
        if isinstance(n, ast.Assign) and any(getattr(x, "id", None) == "CASES" for x in n.targets):
            try:
                return ast.literal_eval(n.value)
            except Exception:
                return []
    return []


def sig(op, args, kwargs):
    mems, cfgs = set(), set()

    def walk(v):
        if isinstance(v, dict):
            if v.get("k") == "cfg":
                cfgs.add(v.get("kind"))
            if v.get("k") == "t" and isinstance(v.get("mem"), dict):
                mems.add(v["mem"].get("layout"))
            if v.get("k") == "mem":
                mems.add(v.get("layout"))
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(args)
    walk(kwargs)
    cfgs.discard("WormholeComputeKernelConfig")
    cfgs.discard("BlackholeComputeKernelConfig")
    return op, tuple(sorted(c for c in cfgs if c)), tuple(sorted(m for m in mems if m))


cap = collections.Counter()
for f in glob.glob(cap_dir + "/test_*.py"):
    if "small_grid" in f:
        continue
    for c in load_cases(f):
        cap[sig(c["op"], c["args"], c["kwargs"])] += c.get("count", 1)
ext = collections.Counter()
for r in json.load(open(extract))["records"]:
    ext[sig(r["op"], r.get("args", []), r.get("kwargs", {}))] += 1
capops, extops = {s[0] for s in cap}, {s[0] for s in ext}
print(f"captured ops {len(capops)}  extracted ops {len(extops)}  op recall {len(capops & extops)}/{len(capops)}")
print("captured-only ops:", sorted(capops - extops))
print("extracted-only ops:", sorted(extops - capops))
both = capops & extops
cs = {s for s in cap if s[0] in both}
es = {s for s in ext if s[0] in both}
print(f"(op,cfg,memlayout) recall on shared ops: {len(cs & es)}/{len(cs)}")
for s in sorted(cs - es):
    print("  MISSED", s, "count", cap[s])
