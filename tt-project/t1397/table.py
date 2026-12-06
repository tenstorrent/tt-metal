#!/usr/bin/env python3
"""table.py (task 1397): the table and the count of RULE-ENCODE.txt from grid.jsonl (grid.py's lines). Read only.
usage: table.py GRID.jsonl [SUFFIX of ours at TT Console's settings: .ttc (default, the 244-frame encodes made first)
or .ttc-p243 (the 243-frame pass-through encodes)]"""
import json
import sys

import numpy as np

G = {}
for line in open(sys.argv[1]):
    if line.startswith("GRID "):
        d = json.loads(line[5:])
        G[d["label"]] = d
STILL, STD, MARGIN = 0.25, 20.0, 1.25
SUF = sys.argv[2] if len(sys.argv) > 2 else ".ttc"
grid = [k for k in next(iter(G.values()))["win"] if k.startswith("g")]


def w(label, k):
    return G[label]["win"][k]


def auto(a, b):
    """grid windows still (median <= 0.25) and textured (std of frame 24 >= 20) on both clips"""
    return [k for k in grid if 0 < w(a, k)["med"] <= STILL and 0 < w(b, k)["med"] <= STILL
            and w(a, k)["std24"] >= STD and w(b, k)["std24"] >= STD]


def fig(label, k, q=None):
    """(join ratio, chunk-start ratio, median, chunk step in grey levels, plain frames in grey levels)"""
    if k != "auto":
        e = w(label, k)
        return e["join"], e["step"], e["med"], e["step_gl"], e["plain_gl"]
    return tuple(float(np.median([w(label, g)[f] for g in q])) for f in ("join", "step", "med", "step_gl", "plain_gl"))


def f2(v):
    return f"{v[0]:.2f} / {v[1]:.2f}"


print("== every clip: join ratio / chunk-start ratio (median frame change in grey levels) per window")
for label, d in G.items():
    print(f"CLIP {label:18s} n={d['n']} off={d['off']} | " + " | ".join(
        f"{k} {f2(fig(label, k))} (med {w(label, k)['med']:.3f}, step {w(label, k)['step_gl']:.3f} gl)" for k in ("sign", "leaves", "whole")))

print(f"\n== rule cells: ours at TT Console's settings ({SUF}) against TT Console (as it is; second generation)")
verd = {}
for model in ("hf", "lx"):
    for comp, suf in (("as-is", ""), ("gen2", ".gen2")):
        any_ours = False
        for k in ("sign", "leaves", "auto"):
            over = cnt = 0
            for s in (42, 43, 44):
                o, o17, t = f"{model}-s{s}{SUF}", f"{model}-s{s}", f"ttc-s{s}{suf}"
                q = auto(o, t) if k == "auto" else None
                if k == "auto":
                    counts = len(q) >= 3
                    why = f"{len(q)} grid windows"
                else:
                    counts = w(o, k)["med"] <= STILL and w(t, k)["med"] <= STILL
                    why = f"med ours {w(o, k)['med']:.3f} ttc {w(t, k)['med']:.3f}"
                if k == "auto" and not q:
                    print(f"CELL {model} s{s} {k:6s} vs ttc {comp:5s} | not counted ({why})")
                    continue
                fo, ft, f17 = fig(o, k, q), fig(t, k, q), fig(o17, k, q)
                isover = fo[0] > MARGIN * ft[0] or fo[1] > MARGIN * ft[1]
                if counts:
                    cnt += 1
                    over += isover
                print(f"CELL {model} s{s} {k:6s} vs ttc {comp:5s} | {'counts' if counts else 'NOT counted'} ({why}) | ttc {f2(ft)} | "
                      f"ours@ttc {f2(fo)} | ours crf17 {f2(f17)} | join {100 * (fo[0] / ft[0] - 1):+.0f}% step {100 * (fo[1] / ft[1] - 1):+.0f}% | "
                      f"{'OVER' if isover else 'within'} | step gl ttc {ft[3]:.3f} ours@ttc {fo[3]:.3f} crf17 {f17[3]:.3f} | "
                      f"plain gl ttc {ft[4]:.3f} ours@ttc {fo[4]:.3f} | med gl ttc {ft[2]:.3f} ours@ttc {fo[2]:.3f}")
            res = "ours" if (cnt >= 2 and over >= 2) else ("cannot say" if cnt < 2 else "within")
            any_ours |= res == "ours"
            print(f"WINDOW {model} {k:6s} vs ttc {comp:5s} | seeds counted {cnt} | over 25% on {over} | {res}")
            verd[(model, comp, k)] = (cnt, over, res)
        print(f"MODEL {model} vs ttc {comp}: {'OURS' if any_ours else 'not ours'}\n")

print("== encoder-only control (lossless clip through the encoders): join / chunk-start ratio")
for base in ("em-s42", "em-s43", "em-s44", "hfs448"):
    for arm in (".L", ".L-ttc", ".L-c17", ".L-c17-ttc"):
        lb = base + arm
        if lb in G:
            print(f"CTRL {lb:18s} | " + " | ".join(f"{k} {f2(fig(lb, k))} (med {w(lb, k)['med']:.3f}, step {w(lb, k)['step_gl']:.3f} gl, plain {w(lb, k)['plain_gl']:.3f} gl)"
                                                   for k in ("sign", "leaves", "whole")))
print("\n== second views")
for lb in ("hf-s44.ttc", "hf-s44.ttc-th1", "hf-s44.ttc-p243", "hf-s44.ttc-drop1.m1", "hf-s44.ttc-drop1", "lx-s44.ttc", "lx-s44.ttc-p243",
           "lx-s44.ttc-drop1.m1", "lx-s44.ttc-drop1", "hf-s42.ttc", "hf-s42.ttc-p243", "hf-s43.ttc", "hf-s43.ttc-p243", "lx-s42.ttc",
           "lx-s42.ttc-p243", "lx-s43.ttc", "lx-s43.ttc-p243"):
    if lb in G:
        print(f"VIEW {lb:18s} | " + " | ".join(f"{k} {f2(fig(lb, k))} (med {w(lb, k)['med']:.3f})" for k in ("sign", "leaves", "whole")))
print("\n== 17-phase profile, sign window (phase 16 = chunk step, 0..4 = fade)")
for lb in ("ttc-s44", "ttc-s44.gen2", "hf-s44", "hf-s44.ttc", "hf-s44.ttc-p243", "lx-s44", "lx-s44.ttc", "lx-s44.ttc-p243", "em-s44.L", "em-s44.L-ttc", "em-s44.L-c17", "em-s44.L-c17-ttc"):
    if lb in G:
        print(f"PROF {lb:18s} " + " ".join(f"{x:4.2f}" for x in w(lb, "sign")["prof"]))
