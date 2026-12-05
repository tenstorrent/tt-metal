"""t1357: how much each old Eros clip moves, served grid (sv) against the new grid (g31), seeds 42..51, raw exports.

A second view beside VBench's dynamic_degree (rule line (g)), which is one yes/no flag a clip. It decides nothing.
VBench takes every 3rd frame (8 a second), measures the flow between neighbours with RAFT, takes the mean of the
largest 5% of the flow lengths of a pair and calls a clip dynamic when 20 of its 80 pairs are over 18 px (768 px
high). This script does the same count with OpenCV's Farneback flow at half size (lengths scaled back to full size),
so its numbers are a stand-in: they compare the two arms, they are not VBench's own.
Per clip: pairs over 18 px (of 80), the median and mean pair score in px, and the mean absolute luma step between
neighbouring frames over frames 12-242 (whole frame and head window BOX=100,330,320,240).
Usage (CPU only): harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1357/motion1357.py
"""
import json

import cv2
import numpy as np

G = "/home/smarton/fasth3/private/blur-olderos/grid10"
SEEDS = range(42, 52)
BOX = (100, 330, 320, 240)
OUT, ROWS = G + "/MOTION.txt", G + "/rows/motion.jsonl"


def read(path):
    cap, small, luma = cv2.VideoCapture(path), [], []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        assert g.shape == (768, 1344), g.shape
        luma.append(g)
        small.append(cv2.resize(g, (672, 384), interpolation=cv2.INTER_AREA))
    cap.release()
    return small, luma


def clip(path):
    small, luma = read(path)
    n = len(small)
    idx = list(range(0, n, 3))
    score = []
    for a, b in zip(idx[:-1], idx[1:]):
        fl = cv2.calcOpticalFlowFarneback(small[a], small[b], None, 0.5, 4, 21, 3, 7, 1.5, 0)
        mag = np.sqrt((fl**2).sum(axis=2)).ravel() * 2.0
        k = max(1, int(mag.size * 0.05))
        score.append(float(np.sort(mag)[-k:].mean()))
    x, y, w, h = BOX
    step_all, step_head = [], []
    for f in range(12, n):
        d = np.abs(luma[f].astype(np.float32) - luma[f - 1].astype(np.float32))
        step_all.append(float(d.mean()))
        step_head.append(float(d[y : y + h, x : x + w].mean()))
    return {"frames": n, "pairs": len(score), "over18": int(sum(s > 18.0 for s in score)), "median": float(np.median(score)),
            "mean": float(np.mean(score)), "step_all": float(np.mean(step_all)), "step_head": float(np.mean(step_head))}


def main():
    r = {}
    with open(ROWS, "w") as out:
        for a in ("sv", "g31"):
            for s in SEEDS:
                r[(a, s)] = clip(f"{G}/clips/q7a-ex4fl-10-{a}-s{s}-raw.mp4")
                out.write(json.dumps({"arm": a, "seed": s, **r[(a, s)]}) + "\n")
    dd = {}
    for a in ("sv", "g31"):
        for s in SEEDS:
            for line in open(f"{G}/vb/q7a-ex4fl-10-{a}-s{s}-raw.dd.log"):
                if line.startswith("VB "):
                    dd[(a, s)] = json.loads(line[3:])["dynamic_degree"]
    L = ["Motion of the clip, a second view beside VBench's dynamic_degree (rule line (g)); it decides nothing.",
         "  Stand-in for VBench's count: Farneback flow at half size between every 3rd frame, the mean of the largest 5% of",
         "  the flow lengths of a pair (px at full size); VBench (RAFT) calls a clip dynamic at 20 of 80 pairs over 18 px.",
         "  seed | VBench flag sv / g31 | pairs over 18 px (of 80) sv / g31 | median pair score px sv / g31 |"
         " luma step a frame, whole sv / g31 | head window sv / g31"]
    for s in SEEDS:
        v, g = r[("sv", s)], r[("g31", s)]
        L.append(f"  {s}   | {dd[('sv', s)]:.0f} / {dd[('g31', s)]:.0f} | {v['over18']:2d} / {g['over18']:2d} | {v['median']:5.1f} / {g['median']:5.1f} |"
                 f" {v['step_all']:.2f} / {g['step_all']:.2f} | {v['step_head']:.2f} / {g['step_head']:.2f}")
    m = lambda a, k: float(np.mean([r[(a, s)][k] for s in SEEDS]))
    L.append(f"  mean | {np.mean([dd[('sv', s)] for s in SEEDS]):.2f} / {np.mean([dd[('g31', s)] for s in SEEDS]):.2f} |"
             f" {m('sv', 'over18'):.1f} / {m('g31', 'over18'):.1f} | {m('sv', 'median'):.1f} / {m('g31', 'median'):.1f} |"
             f" {m('sv', 'step_all'):.2f} / {m('g31', 'step_all'):.2f} | {m('sv', 'step_head'):.2f} / {m('g31', 'step_head'):.2f}")
    L.append(f"  g31 / served: pairs over 18 px {m('g31', 'over18') / max(m('sv', 'over18'), 1e-9):.2f}, median pair score"
             f" {m('g31', 'median') / m('sv', 'median'):.2f}, luma step whole {m('g31', 'step_all') / m('sv', 'step_all'):.2f},"
             f" head window {m('g31', 'step_head') / m('sv', 'step_head'):.2f}")
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
