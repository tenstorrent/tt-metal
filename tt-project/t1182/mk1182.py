#!/usr/bin/env python
"""mk1182.py <t1182 folder> <t1176 folder>: the short tables of task #1182 for DIFF.txt and TABLE.txt, from the two
table .json files, with task #1176's numbers (each side on its own text rows) beside them. Reads only, prints."""
import json
import sys
from pathlib import Path

D, K = Path(sys.argv[1]), Path(sys.argv[2])
BLOCKS = [0, 1, 2, 3, 4, 10, 18, 19, 25, 26, 28, 30, 31, 32, 33, 34, 36, 38, 40, 41, 43, 44, 46, 48, 49, 50]
a = {r["block"]: r for r in json.loads((D / "blocks-devtext.txt.json").read_text())["rows"]}
b = {r["block"]: r for r in json.loads((D / "blocks-devtext-features.txt.json").read_text())["rows"]}
a0 = {r["block"]: r for r in json.loads((K / "blocks-a.txt.json").read_text())["rows"]}
b0 = {r["block"]: r for r in json.loads((K / "blocks-a-features.txt.json").read_text())["rows"]}

print("DIFF")
print("  after  | audio rows                      | video rows                      | text rows")
print("  block  | PCC       rel err  per feature  | PCC       rel err  per feature  | PCC       rel err  per feature")
for n in BLOCKS:
    cells = [f"{a[n][s + '_r1_pcc']:.6f}  {a[n][s + '_r1_rel']:.4f}   {b[n][s]['std_pcc']:.6f}   " for s in ("audio", "video", "text")]
    print(f"  {'entry' if n == 0 else n:>5}  | " + " | ".join(cells).rstrip())
print("TABLE")
print("  after block | audio PCC  audio feat | video PCC  video feat | text PCC   text feat")
for n in BLOCKS:
    cells = [f"{a[n][s + '_r1_pcc']:.6f}   {b[n][s]['std_pcc']:.6f}  " for s in ("audio", "video", "text")]
    print(f"  {'entry' if n == 0 else n:>11} | " + " | ".join(cells).rstrip())
print("CHANGE against task #1176 (equal text rows minus own text rows), rel err plain and per feature")
for n in BLOCKS:
    out = []
    for s in ("audio", "video", "text"):
        out.append(f"{s} rel {a0[n][s + '_r1_rel']:.4f}->{a[n][s + '_r1_rel']:.4f} feat {b0[n][s]['std_pcc']:.6f}->{b[n][s]['std_pcc']:.6f} featrel {b0[n][s]['std_rel']:.4f}->{b[n][s]['std_rel']:.4f}")
    print(f"  {n:>2} " + " | ".join(out))
for s in ("audio", "video"):
    worse = [n for n in range(1, 51) if a[n][s + "_r1_rel"] > a0[n][s + "_r1_rel"]]
    fworse = [n for n in range(1, 51) if b[n][s]["std_pcc"] < b0[n][s]["std_pcc"]]
    lo = min(range(51), key=lambda n: a[n][s + "_r1_pcc"])
    flo = min(range(51), key=lambda n: b[n][s]["std_pcc"])
    print(s, "blocks where equal text reads a larger plain rel err:", len(worse), "of 50; a lower per-feature PCC:", len(fworse), "of 50;",
          "lowest plain", lo, f"{a[lo][s + '_r1_pcc']:.6f}", "lowest per feature", flo, f"{b[flo][s]['std_pcc']:.6f}")
    for lvl in (0.9999, 0.999, 0.99, 0.95):
        first = next((n for n in range(51) if b[n][s]["std_pcc"] < lvl), None)
        first0 = next((n for n in range(51) if b0[n][s]["std_pcc"] < lvl), None)
        p = next((n for n in range(51) if a[n][s + "_r1_pcc"] < lvl), None)
        p0 = next((n for n in range(51) if a0[n][s + "_r1_pcc"] < lvl), None)
        print(f"   {s} first under {lvl}: plain {p} (task #1176: {p0}); per feature {first} (task #1176: {first0})")
    print(f"   {s} norms after block 50: device {a[50][s + '_r1_norm']:.4g} ComfyUI {a[50][s + '_c_norm']:.4g}; top8 share {b[50][s]['top8']:.3f}; per-feature rel err after 50: {b[50][s]['std_rel']:.4f}")
