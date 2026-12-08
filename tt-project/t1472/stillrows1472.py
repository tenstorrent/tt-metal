#!/usr/bin/env python3
"""t1472: rows of the still-camera read from records (rule block "STILL-CAMERA READ FROM RECORDS AND THE ONE PROPOSED
JOB" of RULE-headturn.txt, written first). Reads RDIR/bgstab-hedgehog.jsonl and RDIR/bgstab-face.jsonl (labels
<scene>:<arm>/<dense>-s<seed>); writes RDIR/ROWS-still.txt and rows-still.json.

stillrows1472.py RDIR
"""
import json
import os
import sys

R = sys.argv[1]
STILL, CAM_OVER, LINE, NARROW = 0.30, 0.10, 1.10, 1.20
rows = {}
for part in ("hedgehog", "face"):
    p = f"{R}/bgstab-{part}.jsonl"
    if os.path.exists(p):
        for ln in open(p):
            if ln.strip():
                r = json.loads(ln)
                rows[r["label"]] = r


def f(v, w=5):
    return f"{v:{w}.3f}" if isinstance(v, (int, float)) else " " * (w - 2) + "--"


def grade(v, line, narrow):
    if v is None:
        return "?"
    return "hold" if v <= line else ("narrow" if v <= narrow else "MISS")


txt = ["STILL-CAMERA READ FROM RECORDS (task 1472; t990 bgstab.py on raw exports already on disk; no render)",
       "Lines (written first): a still-camera seed = the dense clip's cam_px under 0.30; SC-cam = the arm's cam_px under 0.30 and no",
       "more than the dense clip's + 0.10 (narrow to + 0.20); SC-bg = ratio_mean (BG-S) and ratio_own (BG-own) no more than 1.10",
       "(narrow to 1.20). An arm swims when a line misses at 2 of 3 seeds or at one seed beyond the narrow margin.", ""]
res = {"pairs": {}, "arms": {}}
for scene, dense, arms in (("ex4fl", "S", "R F X Y A B L"), ("ex4fl", "F", "R"), ("fafl", "S", "R F X A B")):
    name = {"ex4fl": "hedgehog ex4 first+last", "fafl": "face first+last"}[scene]
    txt += [f"=== {name}; dense side {dense}",
            "pair      seed  cam px dense/arm   BG-S   BG-own   static dense/arm   swim mean dense/arm/own   swim p95 dense/arm   mask iou   SC-cam  SC-bg"]
    for arm in arms.split():
        marks = []
        for s in (44, 42, 43):
            r = rows.get(f"{scene}:{arm}/{dense}-s{s}")
            if not r:
                continue
            d, a = r["dense"], r["arm"]
            own = a.get("own") or {}
            cd, ca = d.get("cam_px"), a.get("cam_px")
            vm, vo = r.get("ratio_mean"), r.get("ratio_own")
            still = cd is not None and cd < STILL
            if still and ca is not None:
                cam = "hold" if (ca < STILL and ca <= cd + CAM_OVER) else ("narrow" if (ca < STILL and ca <= cd + 2 * CAM_OVER) else "MISS")
            else:
                cam = "n/a"
            gm, go = grade(vm, LINE, NARROW), grade(vo, LINE, NARROW)
            bg = "MISS" if "MISS" in (gm, go) else ("narrow" if "narrow" in (gm, go) else ("hold" if gm == go == "hold" else "?"))
            if not still:
                bg += " (listed)"
            marks.append((s, still, cam, bg))
            txt.append(f"{arm + '/' + dense:<9} {s:>4}   {f(cd)}/{f(ca)}      {f(vm)}  {f(vo)}    {f(d.get('static_frac'))}/{f(a.get('static_frac'))}"
                       f"       {f(d.get('swim_mean'))}/{f(a.get('swim_mean'))}/{f(own.get('swim_mean'))}       {f(d.get('swim_p95'))}/{f(a.get('swim_p95'))}"
                       f"     {f(a.get('mask_iou'))}    {cam:<7} {bg}")  # fmt: skip
            res["pairs"][f"{scene}:{arm}/{dense}-s{s}"] = {"cam_px": [cd, ca], "ratio_mean": vm, "ratio_own": vo, "still_seed": still,
                                                         "SC-cam": cam, "SC-bg": bg, "static_frac": [d.get("static_frac"), a.get("static_frac")],
                                                         "swim_mean": [d.get("swim_mean"), a.get("swim_mean"), own.get("swim_mean")],
                                                         "swim_p95": [d.get("swim_p95"), a.get("swim_p95")], "mask_iou": a.get("mask_iou")}  # fmt: skip
        judged = [m for m in marks if m[1]]
        if not marks:
            continue
        if not judged:
            verdict = "no still-camera seed: listed only"
        else:
            miss = sum(1 for m in judged if "MISS" in (m[2], m[3].split()[0]))
            narrow = sum(1 for m in judged if "narrow" in (m[2], m[3].split()[0]) and "MISS" not in (m[2], m[3].split()[0]))
            if miss:
                verdict = f"SWIMS ({miss} of {len(judged)} still seeds miss beyond the narrow margin)"
            elif narrow >= 2:
                verdict = f"SWIMS ({narrow} of {len(judged)} still seeds miss narrowly)"
            elif narrow == 1:
                verdict = f"one narrow miss of {len(judged)} still seeds: the difference video decides"
            else:
                verdict = f"holds at {len(judged)} of {len(judged)} still seeds"
        txt.append(f"  -> {arm} against {dense} on the {name}: {verdict}")
        res["arms"][f"{scene}:{arm}/{dense}"] = verdict
    txt.append("")
open(f"{R}/ROWS-still.txt.tmp", "w").write("\n".join(txt) + "\n")
os.replace(f"{R}/ROWS-still.txt.tmp", f"{R}/ROWS-still.txt")
json.dump(res, open(f"{R}/rows-still.json.tmp", "w"), indent=1)
os.replace(f"{R}/rows-still.json.tmp", f"{R}/rows-still.json")
print("\n".join(txt))
