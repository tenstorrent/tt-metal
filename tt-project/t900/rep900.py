# rep900.py <rep folder> [--gate] [--json FILE]: the replay table of rep900.sh's blocks (b<i>_<arm>/results.jsonl).
# Per kernel arm and mask: every traced replay of both blocks (ms a call, unprofiled), the output md5s.
#   #904: base against c1 (saving a call, a sparse step = 50 calls, a 10 s clip at 8 and 4 forwards), md5 equal
#   #905: ltx against #874's model (fitted on profiled ltx-rt calls; x 0.978 for the call without the profiler,
#         t874/MESSAGE.md: 12.05 ms profiled against 11.78 without)
# --gate: exit 0 only when the output is identical on every mask and the cut saves 0.1 ms a call or more (mean of
# s5l24 and s1l48, the two masks #904 names); the last line says why.
import glob
import json
import os
import statistics
import sys

root = sys.argv[1]
MODEL = {"s1l0": 16.8, "s1l48": 12.8, "s5l24": 11.76}  # #874's predicted profiled ms a call on ltx-rt kernels
UNPROF = 0.978  # t874/MESSAGE.md: 12.05 ms a call profiled against 11.78 without the profiler
rows = {}
for f in sorted(glob.glob(os.path.join(root, "b*_*", "results.jsonl"))):
    block = os.path.basename(os.path.dirname(f))
    arm = block.split("_", 1)[1]
    for line in open(f):
        r = json.loads(line)
        if "op_ms" not in r:
            continue
        mask = r["case"].rsplit(":", 1)[-1]
        d = rows.setdefault((arm, mask), {"ms": [], "md5": set(), "blocks": [], "block_ms": [], "eager": [], "load": []})
        d["ms"] += r["all_ms"]
        d["block_ms"].append(round(r["op_ms"], 4))
        d["blocks"].append(block)
        d["md5"].add(r.get("out_md5"))
        d["eager"].append(r.get("eager_op_ms"))
        d["load"].append(r.get("load1", r.get("load")))
out = {"cells": {}, "c1": {}, "model": {}}
print(f"{'arm':5} {'mask':6} {'n':>3} {'median':>8} {'min':>8} {'max':>8}  blocks (median each)  md5")
for (arm, mask), d in sorted(rows.items()):
    med = statistics.median(d["ms"])
    out["cells"][f"{arm}:{mask}"] = dict(
        n=len(d["ms"]), median=round(med, 4), min=round(min(d["ms"]), 4), max=round(max(d["ms"]), 4),
        blocks=d["blocks"], block_ms=d["block_ms"], md5=sorted(str(m) for m in d["md5"]), eager_ms=d["eager"],
    )
    print(f"{arm:5} {mask:6} {len(d['ms']):3d} {med:8.3f} {min(d['ms']):8.3f} {max(d['ms']):8.3f}  "
          f"{d['block_ms']}  {','.join(str(m)[:8] for m in d['md5'])}")
med = lambda a, m: statistics.median(rows[(a, m)]["ms"]) if (a, m) in rows else None
same, saves = True, {}
for mask in MODEL:
    b, c = med("base", mask), med("c1", mask)
    if b is None or c is None:
        same = False
        continue
    ident = rows[("base", mask)]["md5"] == rows[("c1", mask)]["md5"] and len(rows[("base", mask)]["md5"]) == 1 and None not in rows[("base", mask)]["md5"]
    same &= ident
    saves[mask] = b - c
    out["c1"][mask] = dict(base=round(b, 4), c1=round(c, 4), saving=round(b - c, 4), identical=ident)
    print(f"#904 {mask}: base {b:.3f} c1 {c:.3f} saving {b - c:+.3f} ms a call = {50 * (b - c):+.1f} ms a sparse step, "
          f"{0.4 * (b - c):+.3f} s a 10 s clip at 8 forwards, {0.2 * (b - c):+.3f} s at 4; output {'identical' if ident else 'DIFFERS'}")
# Task 874's model was fitted on task 873's profile of its `cut` pack: main's kernels with the row-max cut (11.61 ms on
# s5l24, blx04 job 897). That is the `base` arm here (ltx-rt with #871's two commits), not ltx-rt as landed (`ltx`).
for mask, pred in MODEL.items():
    m, l = med("base", mask), med("ltx", mask)
    if m is None:
        continue
    out["model"][mask] = dict(measured=round(m, 4), model_profiled=pred, model_unprofiled=round(pred * UNPROF, 3),
                              gap_pct=round(100 * (m / (pred * UNPROF) - 1), 2), ltx=round(l, 4) if l else None)
    print(f"#905 {mask}: base kernels (the model's) measured {m:.3f} ms, model {pred} profiled = {pred * UNPROF:.2f} unprofiled, "
          f"measured is {100 * (m / (pred * UNPROF) - 1):+.1f}% off the model" + (f"; ltx-rt as landed {l:.3f} ms ({l - m:+.3f} without #871's commits)" if l else ""))
if "--json" in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
if "--gate" in sys.argv:
    need = [saves.get("s5l24"), saves.get("s1l48")]
    if None in need:
        print("gate: no, a mask is missing")
        sys.exit(1)
    mean = sum(need) / 2
    ok = same and mean >= 0.1
    print(f"gate: {'yes' if ok else 'no'}, mean saving on s5l24 and s1l48 {mean:+.3f} ms a call, output {'identical' if same else 'not identical on every mask'}")
    sys.exit(0 if ok else 1)
