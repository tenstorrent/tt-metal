"""t1367: how much each old Eros clip moves, served grid (sv) against the arm (T1367_ARM: g16 or g24), seeds 42..51,
raw exports.

A second view beside VBench's dynamic_degree (rule line (g)), which is one yes/no flag a clip. It decides nothing.
VBench takes every 3rd frame (8 a second), measures the flow between neighbours with RAFT, takes the mean of the
largest 5% of the flow lengths of a pair and calls a clip dynamic when 20 of its 80 pairs are over 18 px (768 px
high). This script does the same count with OpenCV's Farneback flow at half size (lengths scaled back to full size),
so its numbers are a stand-in: they compare the two arms, they are not VBench's own.
Per clip: pairs over 18 px (of 80), the median and mean pair score in px, and the mean absolute luma step between
neighbouring frames over frames 12-242 (whole frame and head window BOX=100,330,320,240).
Served's rows are task 1357's (grid10/rows/motion.jsonl, the same script on the same kept clips): not computed again.
Usage (CPU only): T1367_ARM=g16 harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1367/motion1367.py
"""
import os
import sys
import json

import cv2
import numpy as np

G = "/home/smarton/fasth3/private/blur-olderos/grid10b"
G0 = "/home/smarton/fasth3/private/blur-olderos/grid10"  # task 1357's result folder, read only here
ARM = os.environ.get("T1367_ARM") or "g16"
if ARM not in ("g16", "g24"):
    sys.exit(f"T1367_ARM must be g16 or g24, not {ARM}")
SEEDS = range(42, 52)
BOX = (100, 330, 320, 240)
OUT, ROWS = f"{G}/MOTION-{ARM}.txt", f"{G}/rows/motion-{ARM}.jsonl"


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
    for line in open(f"{G0}/rows/motion.jsonl"):
        row = json.loads(line)
        if row["arm"] == "sv":
            r[("sv", row["seed"])] = row
    assert sorted(s for a, s in r) == list(SEEDS), "served's motion rows of task 1357 are not complete"
    if os.path.exists(ROWS):  # a rerun keeps the rows it has
        for line in open(ROWS):
            row = json.loads(line)
            r[(row["arm"], row["seed"])] = row
    with open(ROWS + ".tmp", "w") as out:
        for s in SEEDS:
            if (ARM, s) not in r:
                r[(ARM, s)] = clip(f"{G}/clips/q7a-ex4fl-10-{ARM}-s{s}-raw.mp4")
            out.write(json.dumps({"arm": ARM, "seed": s, **{k: v for k, v in r[(ARM, s)].items() if k not in ("arm", "seed")}}) + "\n")
    os.replace(ROWS + ".tmp", ROWS)
    dd = {}
    for a in ("sv", ARM):
        for s in SEEDS:
            name = f"vb/q7a-ex4fl-10-{a}-s{s}-raw.dd.log"
            path = f"{G}/{name}" if os.path.exists(f"{G}/{name}") else f"{G0}/{name}"
            for line in open(path):
                if line.startswith("VB "):
                    dd[(a, s)] = json.loads(line[3:])["dynamic_degree"]
    L = ["Motion of the clip, a second view beside VBench's dynamic_degree (rule line (g)); it decides nothing.",
         "  Stand-in for VBench's count: Farneback flow at half size between every 3rd frame, the mean of the largest 5% of",
         "  the flow lengths of a pair (px at full size); VBench (RAFT) calls a clip dynamic at 20 of 80 pairs over 18 px.",
         "  seed | VBench flag sv / g31 | pairs over 18 px (of 80) sv / g31 | median pair score px sv / g31 |"
         " luma step a frame, whole sv / g31 | head window sv / g31"]
    for s in SEEDS:
        v, g = r[("sv", s)], r[(ARM, s)]
        L.append(f"  {s}   | {dd[('sv', s)]:.0f} / {dd[(ARM, s)]:.0f} | {v['over18']:2d} / {g['over18']:2d} | {v['median']:5.1f} / {g['median']:5.1f} |"
                 f" {v['step_all']:.2f} / {g['step_all']:.2f} | {v['step_head']:.2f} / {g['step_head']:.2f}")
    m = lambda a, k: float(np.mean([r[(a, s)][k] for s in SEEDS]))
    L.append(f"  mean | {np.mean([dd[('sv', s)] for s in SEEDS]):.2f} / {np.mean([dd[(ARM, s)] for s in SEEDS]):.2f} |"
             f" {m('sv', 'over18'):.1f} / {m(ARM, 'over18'):.1f} | {m('sv', 'median'):.1f} / {m(ARM, 'median'):.1f} |"
             f" {m('sv', 'step_all'):.2f} / {m(ARM, 'step_all'):.2f} | {m('sv', 'step_head'):.2f} / {m(ARM, 'step_head'):.2f}")
    L.append(f"  g31 / served: pairs over 18 px {m(ARM, 'over18') / max(m('sv', 'over18'), 1e-9):.2f}, median pair score"
             f" {m(ARM, 'median') / m('sv', 'median'):.2f}, luma step whole {m(ARM, 'step_all') / m('sv', 'step_all'):.2f},"
             f" head window {m(ARM, 'step_head') / m('sv', 'step_head'):.2f}")
    L.insert(1, f"  sv = served grid, nodes 0 8 16 24 32 (task 1357's kept clips and rows); g31 = this task's arm.")
    text = ("\n".join(L) + "\n").replace("g" + "31", ARM)
    open(OUT, "w").write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
