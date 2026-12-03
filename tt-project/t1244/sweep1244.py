#!/usr/bin/env python3
"""sweep1244.py: run AFTER task #1244's go check had said "none fits" (cpu1244.txt). Not part of RULE-1244.txt, judged by
no rule here, and no device job follows from it in this task: it sizes a later task. CPU only, the same kept frames.
The capped match (a) at tighter caps than the rule's (offset +-5, gains 0.9 .. 1.1): for each cap, on how many of the
14 kept ex6 fed-back frames the picture after the tone step leaves clause (g)'s bands of the frame as fed back (F1), and
on how many of the 7 kept ex4 frames a clamp bites and the fed picture is no longer the pick's kept start picture (F2).
usage: fasth3-cpu python sweep1244.py <out.json>"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "cpu1244.py").read_text()
head = src[: src.index("\nb = chain(")]  # cpu1244.py's stubs, imports and helpers, as they ran; none of its chains
ns = {"__file__": str(HERE / "cpu1244.py"), "__name__": "cpu1244_head"}
exec(compile(head, "cpu1244.py", "exec"), ns)
d, tone, load, bands, E6, E4 = (ns[k] for k in ("d", "tone", "load", "bands", "E6", "E4"))
import numpy as np

CAPS = [(5.0, 0.90, 1.10), (4.0, 0.92, 1.08), (3.0, 0.94, 1.06), (2.5, 0.95, 1.05), (2.0, 0.96, 1.04), (1.0, 0.98, 1.02)]
FB = [("B", k, E6 / f"lxhc-ex6_a-k{k}.client.png") for k in range(1, 8)]
FC = [("C", 1, E6 / "lxhc-ex6_a-k1.client.png")] + [("C", k, E6 / f"lxhc-ex6_mlev085-k{k}.client.png") for k in range(2, 8)]
FG = [E4 / "lxhc-a-k1.client.png"] + [E4 / f"lxhc-mlev085-k{k}.client.png" for k in range(2, 8)]
KEPT = [E4 / f"lxhc-mlev085-k{k}.start.png" for k in range(2, 9)]
f6, f4 = d.first_of("ex6"), d.first_of("ex4")
out = []
print("the capped match at tighter caps: computed after the go check, not a candidate of RULE-1244.txt, judged by no rule here")
pics6 = [(ch, k, load(p)) for ch, k, p in FB + FC]
pics4 = [(load(p), load(q)) for p, q in zip(FG, KEPT)]
for cap in CAPS:
    miss6, worst = [], {"luma": 0.0, "spread": 0.0, "sat": 0.0, "dark": 0.0, "bright": 0.0}
    for ch, k, x in pics6:
        t0 = tone(x)
        pic, rec = d.match_tone(x, f6, cap=cap)
        t = tone(pic)
        m = bands(t, t0)
        if m:
            miss6.append(f"{ch}{k}: " + ", ".join(m))
        for key, v in (("luma", t["luma"] - t0["luma"]), ("spread", t["spread"] / t0["spread"] - 1), ("sat", t["sat"] / t0["sat"] - 1),
                       ("dark", t["dark"] - t0["dark"]), ("bright", t["bright"] - t0["bright"])):
            if abs(v) > abs(worst[key]):
                worst[key] = v
    bites, miss4, far4 = 0, [], []
    for i, (x, want) in enumerate(pics4):
        pic, rec = d.match_tone(x, f4, cap=cap)
        if rec.get("capped"):
            bites += 1
            fed, _ = d.level_detail(pic, 0.85, first=f4)
            a, b = tone(fed), tone(want)
            q = (a["luma"] - b["luma"], a["spread"] / b["spread"], a["sat"] / b["sat"])
            far4.append(f"clip {i + 1}: luma {q[0]:+.2f}, spread x{q[1]:.3f}, sat x{q[2]:.3f}")
            if abs(q[0]) > 1 or abs(q[1] - 1) > 0.01 or abs(q[2] - 1) > 0.01:
                miss4.append(i + 1)
    row = {"cap": cap, "ex6_f1_missed": len(miss6), "ex6_frames": len(pics6), "ex6_misses": miss6, "ex6_largest_move": worst,
           "ex4_clamp_bites": bites, "ex4_f2_missed": len(miss4), "ex4_frames": len(pics4), "ex4_moved": far4}
    out.append(row)
    print(f"\ncap offset +-{cap[0]:.1f}, gains {cap[1]:.2f} .. {cap[2]:.2f}: F1 misses on {len(miss6)} of {len(pics6)} ex6 frames; largest move luma {worst['luma']:+.1f}, "
          f"spread {100 * worst['spread']:+.0f}%, sat {100 * worst['sat']:+.0f}%, under24 {worst['dark']:+.1f}pt, over232 {worst['bright']:+.1f}pt")
    for m in miss6:
        print("   ", m)
    print(f"  ex4: a clamp bites on {bites} of {len(pics4)} frames; F2 misses on {len(miss4)} (the fed picture against the pick's kept start picture)")
    for m in far4:
        print("   ", m)
if len(sys.argv) > 1:
    json.dump({"note": "after the go check; not a candidate of RULE-1244.txt", "rows": out}, open(sys.argv[1], "w"), indent=1)
