"""Task 1307: read the host decoder arms of dec1307.py by RULE-DECODER.txt, written to <out folder>/post.json.

Sides: FP32 (the authors' fp32 run, cpu-prompt.npy), DEV (the device's rows, st-prompt, first 2288). Arms: <out>/<arm>/L<nn>.npy.
Measures are task 1305's (post1305.py): rel L2 = ||x - base|| / ||base||, PCC over all values of the group, a very large
row = norm over 5 x the median row norm of its own side (median over the 2288 rows). An arm with no layer 50 is named as
not run; the layer read uses the layers that exist. No time figure is read or written.
Usage: post1307.py <out folder>
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
T5 = Path("/home/smarton/fasth3/data/t1305")
ARMS = ["C0", "HB", "HBs", "M1", "M2", "HB2"]
FP32_BIG = [0, 31, 58, 62, 82]
DEV_MOVES = {"gone": [62, 82], "new": [60, 135, 444, 1118]}


def norms(x):
    return np.linalg.norm(x.astype(np.float64), axis=1)


def rel(c, d):
    c, d = c.astype(np.float64), d.astype(np.float64)
    return float(np.linalg.norm(d - c) / np.linalg.norm(c))


def pcc(c, d):
    a, b = c.astype(np.float64).ravel(), d.astype(np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def big(x):
    nr = norms(x)
    idx = np.flatnonzero(nr > 5 * np.median(nr))
    return [int(i) for i in idx], {int(i): round(float(nr[i] / np.median(nr)), 1) for i in idx}, float(np.median(nr))


def group(cc, dd, idx):  # base cc
    cc, dd = cc[idx], dd[idx]
    pr = norms(cc - dd) / np.maximum(norms(cc), 1e-12)
    return {"rows": int(len(idx)), "rel_l2": rel(cc, dd), "pcc": pcc(cc, dd), "rows_over_10pct": int((pr > 0.1).sum()),
            "rows_over_30pct": int((pr > 0.3).sum()), "median_row_rel": float(np.median(pr))}


def sides(base, x, bb, bx):  # x against base on every group of rows the rule names
    calm = np.asarray([i for i in pic if i not in set(bb) | set(bx)])
    return {"picture": group(base, x, pic), "text": group(base, x, txt), "picture_without_very_large": group(base, x, calm),
            "picture_1": group(base, x, pic1), "picture_2": group(base, x, pic2), "same_very_large_rows": bb == bx}


def load(arm, layer):
    p = OUT / arm / f"L{layer:02d}.npy"
    return np.load(p, allow_pickle=False) if p.exists() else None


fp32 = np.load(T5 / "cpu/cpu-prompt.npy", allow_pickle=False)
tags = np.load(T5 / "cpu/cpu-tags.npy", allow_pickle=False)
dev = np.load(T5 / "out/pin/pin-twin-s44.st-prompt.npy", allow_pickle=False).reshape(-1, 5120)[:2288]
assert fp32.shape == dev.shape == (2288, 5120)
pic, txt = np.flatnonzero(tags == 0), np.flatnonzero(tags == 1)
cut = np.flatnonzero(np.diff(pic) > 1)
assert len(cut) == 1, "two runs of picture rows expected"
pic1, pic2 = pic[: cut[0] + 1], pic[cut[0] + 1:]
bf, bfn, mf = big(fp32)
bd, bdn, md = big(dev)
res = {"rows": {"picture": int(len(pic)), "text": int(len(txt)), "picture_1": [int(pic1[0]), int(pic1[-1])], "picture_2": [int(pic2[0]), int(pic2[-1])]},
       "FP32": {"very_large_rows": bfn, "median_row_norm": mf}, "DEV": {"very_large_rows": bdn, "median_row_norm": md, "vs_FP32": sides(fp32, dev, bf, bd)}}
assert bf == FP32_BIG, bf

final = {}
for a in ARMS:
    x = load(a, 50)
    if x is None:
        res[a] = {"run": False, "last_layer_kept": max([int(p.name[1:3]) for p in (OUT / a).glob("L[0-9][0-9].npy")], default=0)}
        continue
    final[a] = x
    bx, bxn, mx = big(x)
    res[a] = {"run": True, "finite": bool(np.isfinite(x).all()), "very_large_rows": bxn, "median_row_norm": mx, "vs_FP32": sides(fp32, x, bf, bx),
              "DEV_vs_arm": sides(x, dev, bx, bd),
              "device_moves_shared": {"gone": [r for r in DEV_MOVES["gone"] if r not in bx], "new": [r for r in DEV_MOVES["new"] if r in bx],
                                      "other_gone": [r for r in bf if r not in bx and r not in DEV_MOVES["gone"]],
                                      "other_new": [r for r in bx if r not in bf and r not in DEV_MOVES["new"]]}}
for a, b in (("HB", "HBs"), ("HB", "HB2"), ("C0", "M1"), ("HB", "M1")):
    if a in final and b in final:
        res[f"{b}_vs_{a}"] = sides(final[a], final[b], big(final[a])[0], big(final[b])[0])

# the rule, read mechanically (the figures stand beside each line in TABLE-DECODER.txt)
rule = {}
if "C0" in final:
    c = res["C0"]["vs_FP32"]
    rule["control"] = {"picture_rel_l2": c["picture"]["rel_l2"], "text_rel_l2": c["text"]["rel_l2"], "very_large_rows": big(final["C0"])[0],
                       "holds": bool(c["picture"]["rel_l2"] <= 0.005 and c["text"]["rel_l2"] <= 0.005 and big(final["C0"])[0] == FP32_BIG)}
for a in ("HB", "HBs"):  # HB is the verdict arm; HBs is read by the same lines beside it
    if a not in final:
        continue
    h, bx = res[a]["vs_FP32"]["picture"], big(final[a])[0]
    ctl = rule.get("control", {}).get("holds")
    if not ctl:
        v = "not placed: a miss (the control does not hold or was not run)"
    elif h["rel_l2"] >= 0.39 and bx != FP32_BIG:
        v = "precision alone"
        if "HB2" in final and res["HB2"]["vs_FP32"]["picture"]["rel_l2"] <= 0.15 and big(final["HB2"])[0] == FP32_BIG:
            v = "not placed: a miss (HB2 stays close: the device's tower output is what the decoder carries on)"
        elif "HB2" not in final:
            v += " (HB2 not run yet: its line can still move this to a miss)"
    elif h["rel_l2"] <= 0.15 and h["pcc"] >= 0.99 and bx == FP32_BIG:
        v = "device fault"
    else:
        v = "not placed: a miss"
    rule[f"verdict_{a}"] = {"picture_rel_l2": h["rel_l2"], "picture_pcc": h["pcc"], "very_large_rows": bx, "reads": v}
    g = res[a]["DEV_vs_arm"]
    if g["picture"]["rel_l2"] <= 0.06 and g["picture"]["pcc"] >= 0.998 and g["text"]["rel_l2"] <= 0.06 and g["text"]["pcc"] >= 0.998 and g["same_very_large_rows"]:
        r = "the device's decoder agrees with the host's bf16 decoder on the same inputs"
    elif g["picture"]["rel_l2"] > 0.15:
        r = "above 0.15: two bf16 decoders part from each other (not a fault by itself under 'precision alone')"
    else:
        r = "between the lines: no reading"
    rule[f"DEV_vs_{a}"] = {"picture_rel_l2": g["picture"]["rel_l2"], "picture_pcc": g["picture"]["pcc"], "text_rel_l2": g["text"]["rel_l2"], "reads": r}
for a, what in (("M1", "the difference at the decoder's input"), ("M2", "bf16 inside the decoder, with fp32 inputs")):
    if a in final:
        v = res[a]["vs_FP32"]["picture"]["rel_l2"]
        rule[a] = {"picture_rel_l2": v, "reads": f"{what} is enough by itself" if v >= 0.39 else f"{what} is not enough by itself" if v <= 0.15 else "no split reading"}
res["rule"] = rule

# layer read: each host arm against C0 after each layer, picture rows
layers = {}
c0big = {}
for a in ARMS[1:]:
    rows, first = [], {"over_0.15": None, "over_0.39": None, "very_large_not_C0": None}
    for i in range(1, 51):
        c, x = load("C0", i), load(a, i)
        if c is None or x is None:
            break
        if i not in c0big:
            c0big[i] = big(c)[0]
        bx = big(x)[0]
        r = {"layer": i, "picture_rel_l2": rel(c[pic], x[pic]), "picture_pcc": pcc(c[pic], x[pic]), "text_rel_l2": rel(c[txt], x[txt]),
             "picture_1_rel_l2": rel(c[pic1], x[pic1]), "picture_2_rel_l2": rel(c[pic2], x[pic2]), "very_large_rows": bx, "C0_very_large_rows": c0big[i]}
        calm = np.asarray([j for j in pic if j not in set(bx) | set(c0big[i])])
        r["picture_without_very_large_rel_l2"] = rel(c[calm], x[calm])
        rows.append(r)
        for k, hit in (("over_0.15", r["picture_rel_l2"] > 0.15), ("over_0.39", r["picture_rel_l2"] > 0.39), ("very_large_not_C0", bx != c0big[i])):
            if hit and first[k] is None:
                first[k] = i
    if rows:
        layers[a] = {"layers_read": len(rows), "first": first, "rows": rows}
res["layer_read_vs_C0"] = layers
if "HB" in final or load("HB", 1) is not None:  # two host bf16 attention paths against each other, layer by layer
    rows = []
    for i in range(1, 51):
        c, x = load("HB", i), load("HBs", i)
        if c is None or x is None:
            break
        rows.append({"layer": i, "picture_rel_l2": rel(c[pic], x[pic]), "text_rel_l2": rel(c[txt], x[txt])})
    if rows:
        res["layer_read_HBs_vs_HB"] = rows

tmp = OUT / "post.json.tmp"
tmp.write_text(json.dumps(res, indent=1))
tmp.replace(OUT / "post.json")
print(json.dumps({"arms_run": sorted(final), "rule": rule, "layer_first": {a: v["first"] | {"layers_read": v["layers_read"]} for a, v in layers.items()}}))
