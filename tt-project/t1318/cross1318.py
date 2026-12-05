#!/usr/bin/env python3
"""Task 1318: set the chat's perframe.py read (perframe.txt, all 72 exports in one run) beside the rows of TABLE-3SEEDS.txt.
No verdict uses this file. Detail: perframe.py's two-pass over one-pass ratio against the rows' hair-scale ratio.
Luma: perframe.py takes still pixels only (|frame 24 - frame 8| < 3 in a 5x5 mean, a different set in each clip); the rows'
tool (t1253/measure1253.py, the tool of the one-seed table) takes the whole frame. Writes CROSS-CHECK-PERFRAME.txt."""
import json, os, re

X = "/home/smarton/fasth3/private/two-pass-shapes/three-seeds/"
pf, cur = {}, None
for l in open(X + "perframe.txt"):
    m = re.match(r"(\S+\.mp4) frames (\d+) still ([0-9.]+)% flicker ([0-9.]+)", l)
    if m:
        cur = m.group(1)
        pf[cur] = {"still": float(m.group(3)), "flicker": float(m.group(4))}
        continue
    m = re.match(r"\s*(frame|detail|luma)\s*:(.*)", l)
    if m and cur:
        pf[cur][m.group(1)] = [float(x) for x in m.group(2).split()]
d = json.load(open(X + "rows-3seeds.json"))
at = lambda c, k, f: c[k][c["frame"].index(f)]
n = 0
worst = 0.0
side = {"one pass": [], "one pass sharpened as served": []}
rows, still = [], []
for c in d["cells"]:
    for s, r in c["seeds"].items():
        one, two, sharp = pf[r["clips"][0]], pf[r["clips"][1]], pf[r["clips"][3]]
        still += [one["still"], two["still"]]
        for arm, o, row in (("one pass", one, r["one"]), ("one pass sharpened as served", sharp, r["one_sharp"])):
            for i, f in enumerate(row["at"]):
                if f == 0 or f not in o["frame"] or f not in two["frame"]:
                    continue
                a = at(two, "detail", f) / at(o, "detail", f)
                b = r["two"]["hair"][r["two"]["at"].index(f)] / row["hair"][i]
                n += 1
                worst = max(worst, abs(a - b))
                if (a < 0.9) != (b < 0.9):
                    side[arm].append(f"{c['cell']} s{s} frame {f}: perframe x{a:.3f}, row x{b:.3f}")
        fr = [f for f in (8, 24, 120) if f in one["frame"] and f in two["frame"]]
        p = [abs(at(two, "luma", f)) - abs(at(one, "luma", f)) for f in fr]
        q = [abs(r["two"]["luma"][i]) - abs(r["one"]["luma"][i]) for i in (1, 2, 3)]
        rows.append((c["cell"], s, q, r["one"]["at"][1:], p, fr, r["pass"], one["still"], two["still"]))
f1 = lambda v: " ".join("%+.1f" % x for x in v)
o = ["Task 1318, cross-check of TABLE-3SEEDS.txt with the chat's perframe.py as fixed (perframe.txt, all 72 exports in one run).",
     "No verdict uses this file: the shapes rule is judged with the tool of the one-seed table (t1253/measure1253.py).", "",
     f"Detail: two passes over one pass, perframe.py against the rows' hair scale, {n} shared points (frames 8, 24, 120; one pass",
     f"  unsharpened and sharpened as served): largest difference of the two ratios {worst:.3f}."]
for arm, v in side.items():
    o.append(f"  points on different sides of the x0.90 bound, against {arm}: {len(v)}" + ("" if not v else " (" + "; ".join(v) + ")"))
o += ["", "Luma: grey levels two passes are further from the start picture than one pass (+) or closer (-); bound +2.",
      "  rows' tool: whole frame. perframe.py: still pixels only, a different set in each clip (still share of the frame "
      f"{min(still):.0f}% to {max(still):.0f}%).", ""]
both = 0
for cell, s, q, qa, p, fr, ok, s1, s2 in rows:
    qm, pm = any(x > 2 for x in q), any(x > 2 for x in p)
    both += qm and pm
    o.append(f"  {cell:14s} s{s} | whole frame {f1(q):18s} at {' '.join(map(str, qa)):9s} {'OVER' if qm else 'ok  '} | still pixels "
             f"{f1(p):16s} at {' '.join(map(str, fr)):8s} {'OVER' if pm else 'ok  '} | still {s1:.0f}% / {s2:.0f}% | row {'PASS' if ok else 'MISS'}"
             + ("   <-- the two tools differ" if qm != pm else ""))
o += ["", f"  rows over the bound: whole frame {sum(any(x > 2 for x in r[2]) for r in rows)}, still pixels "
      f"{sum(any(x > 2 for x in r[4]) for r in rows)}, both {both}, of {len(rows)}.",
      "  A 4 s clip has no frame past 48 in perframe.py, so its last-frame luma is not cross-checked."]
open(X + "CROSS-CHECK-PERFRAME.txt.tmp", "w").write("\n".join(o) + "\n")
os.replace(X + "CROSS-CHECK-PERFRAME.txt.tmp", X + "CROSS-CHECK-PERFRAME.txt")
print(f"cross1318: wrote CROSS-CHECK-PERFRAME.txt ({len(o)} lines); detail points {n}, largest ratio difference {worst:.3f}")
