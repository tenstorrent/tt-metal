#!/usr/bin/env python3
"""Task 1460: the rule's MOVING-CAMERA BACKGROUND rows (lines BG-S and BG-own, 1.10; a narrow miss to 1.20) from
bgstab.py's rows on the pan scene ex2, S's clip of the same seed as the dense side, and the seconds per clip from the
clips' records (a clip that compiled kernels, the first of its process, is left out of the seconds).

panrows1460.py RDIR    reads RDIR/bgstab-pan.jsonl (labels R-s<seed>, L3-s<seed>); writes RDIR/ROWS-pan.txt, rows-pan.json
"""
import json
import os
import sys

R = sys.argv[1]
OUT = "/home/smarton/fasth3/data/t1460/out"
ARM = {"S": ("srv", "f4-eu"), "R": ("srv", "f3-eu"), "L3": ("L", "f3-eu")}
SEEDS = (44, 42, 43)
LINE, NARROW = 1.10, 1.20


def verdict(v):
    return "no value" if v is None else "ok" if v <= LINE else "narrow miss" if v <= NARROW else "MISS"


rows = {}
for ln in open(f"{R}/bgstab-pan.jsonl"):
    if ln.strip():
        r = json.loads(ln)
        rows[r["label"]] = r
res = {"pairs": {}, "arms": {}, "seconds": {}}
txt = ["MOVING-CAMERA BACKGROUND: pan scene ex2, first+last, 10 s 1344x768, raw exports; S (one pass of 4) of the same seed as the dense side",
       f"lines BG-S (the arm in S's mask over S) and BG-own (the arm in its own mask over S): no more than {LINE:.2f}; narrow miss to {NARROW:.2f}",
       " arm seed  BG-S            BG-own          counts  cam px S/arm   static S/arm   swim mean S/arm/own   swim p95 S/arm   mask iou"]  # fmt: skip
for arm in ("R", "L3"):
    missed, read, said = [], 0, []
    for s in SEEDS:
        r = rows.get(f"{arm}-s{s}")
        if r is None:
            txt.append(f" {arm:<3} {s}    no pair (clip not rendered)")
            continue
        d, a = r["dense"], r["arm"]
        own = a.get("own") or {}
        cd, ca = d.get("cam_px") or 0.0, a.get("cam_px") or 0.0
        counts = bool(r.get("valid")) and min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * min(cd, ca)
        sd, sa = d.get("static_frac") or 0.0, a.get("static_frac") or 0.0
        outside = sd >= 0.15 and sa < 0.7 * sd
        vm, vo = r.get("ratio_mean"), r.get("ratio_own")
        f = lambda v: "  -  " if v is None else f"{v:5.3f}"
        txt.append(f" {arm:<3} {s}    {f(vm)} {verdict(vm):<11} {f(vo)} {verdict(vo):<11} {'yes' if counts else 'NO ':<3}{' static-out' if outside else '':<4}"
                   f"  {cd:5.2f}/{ca:5.2f}    {sd:5.3f}/{sa:5.3f}    {f(d.get('swim_mean'))}/{f(a.get('swim_mean'))}/{f(own.get('swim_mean'))}"
                   f"     {f(d.get('swim_p95'))}/{f(a.get('swim_p95'))}    {f(a.get("mask_iou"))}")  # fmt: skip
        res["pairs"][f"{arm}-s{s}"] = {"ratio_mean": vm, "ratio_own": vo, "BG-S": verdict(vm), "BG-own": verdict(vo), "counts": counts,
                                       "static_outside": outside, "cam_px": [cd, ca], "static_frac": [sd, sa], "mask_iou": a.get("mask_iou"),
                                       "swim_mean": [d.get("swim_mean"), a.get("swim_mean"), own.get("swim_mean")],
                                       "swim_p95": [d.get("swim_p95"), a.get("swim_p95")]}  # fmt: skip
        read += 1
        if not counts or outside:
            said.append(f"s{s} does not count ({'camera' if not counts else 'static share'}): the look beside S decides it")
        for tag, v in (("BG-S", vm), ("BG-own", vo)):
            if verdict(v) != "ok":
                missed.append((s, tag, v, verdict(v)))
    if not read:
        head = "no pair read"
    elif not missed:
        head = f"holds both lines at each of the {read} seed(s) read"
    elif len(missed) == 1 and missed[0][3] == "narrow miss":
        head = f"one narrow miss ({missed[0][1]} at seed {missed[0][0]}: {missed[0][2]:.3f}) over {read} seed(s) read"
    else:
        head = f"does NOT hold over {read} seed(s) read: " + ", ".join(f"{t} s{s} {'-' if v is None else format(v, '.3f')} {w}" for s, t, v, w in missed)
    txt.append(f" {arm}: {head}" + ("; " + "; ".join(said) if said else ""))
    res["arms"][arm] = {"verdict": head, "missed": missed, "read": read, "said": said}
txt.append("seconds per clip on blx04 (render_s; a clip that compiled kernels left out), mean per step, stages and residue of the warm clips:")
for arm, (p, tok) in ARM.items():
    warm, cold, parts = [], [], []
    for s in SEEDS:
        fn = f"{OUT}/{p}/{p}-ex2fl-10-{tok}-s{s}.json"
        if not os.path.exists(fn):
            continue
        c = json.load(open(fn))
        if sum((c.get("program_cache_misses") or {}).values()):
            cold.append((s, c["render_s"]))
            continue
        warm.append((s, c["render_s"]))
        st, sec = c.get("step_s") or [], c.get("sections_s") or {}
        parts.append((sum(st), sum(v for k, v in sec.items() if k != "denoising"), c["render_s"] - sum(sec.values()), (c.get("host") or {}).get("load1", 0.0), len(st)))
    if warm:
        n = len(warm)
        m = lambda i: sum(x[i] for x in parts) / n
        mean = sum(v for _, v in warm) / n
        txt.append(f" {arm:<3} {mean:5.2f} s  ({', '.join(f's{s} {v:.2f}' for s, v in warm)})  steps {m(0) / parts[0][4]:.3f} x {parts[0][4]} = {m(0):.2f}"
                   f" + stages {m(1):.2f} + residue {m(2):.2f} (denoise set-up in the residue);"
                   f" against 8.0 s: {mean - 8.0:+.2f}; host load {m(3):.0f}" + (f"; cold left out: {', '.join(f's{s} {v:.1f}' for s, v in cold)}" if cold else ""))  # fmt: skip
        res["seconds"][arm] = {"warm": warm, "cold": cold, "mean": round(mean, 3), "steps_s": round(m(0), 3), "stages_s": round(m(1), 3), "load1": round(m(3), 1)}
    else:
        txt.append(f" {arm:<3} no warm clip" + (f"; cold: {', '.join(f's{s} {v:.1f}' for s, v in cold)}" if cold else ""))
        res["seconds"][arm] = {"warm": [], "cold": cold}
json.dump(res, open(f"{R}/rows-pan.json", "w"), indent=1)
open(f"{R}/ROWS-pan.txt", "w").write("\n".join(txt) + "\n")
print("\n".join(txt))
