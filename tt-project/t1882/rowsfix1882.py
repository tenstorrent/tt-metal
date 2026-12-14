#!/usr/bin/env python3
"""task 1882: the texts of the corrected ROWS notes (flicker by block set, joint and strict apart, each with its
block count) and of the reply to project ltx-rt-mac's review note, from the per-pair reads. Writes sent/*.txt.
usage: python3 -I rowsfix1882.py <HH:MM PST>"""
import json
import os
import sys

P = "/home/smarton/fasth3/private/flash-sol/nvidia-schedule"
HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = [("t1882at-served", "A-text"), ("t1882bt-served", "B-text"), ("t1882ct-served", "C-text"), ("t1882bf-served", "B-fl"), ("t1882af-served", "A-fl")]
SEEDS = ["42", "43", "44"]
now = sys.argv[1]


def arm(l, s, ref):
    with open(os.path.join(P, "reads", l, "f1-s%s-%s.json" % (s, ref))) as fh:
        return json.load(fh)["clips"]["arm"]


def line(l, cell, ref, name, short=False):
    a = [arm(l, s, ref) for s in SEEDS]
    assert all(x["both"]["blocks"] == 754 for x in a), (l, ref)
    return "%s against %s: joint%s %s; strict %s [%s%s]." % (
        cell, name, "" if short else " [754 blocks]", " / ".join("%.2f" % x["both"]["ratio"] for x in a),
        " / ".join("%.2f" % x["strict"]["ratio"] for x in a), " / ".join(str(x["strict"]["blocks"]) for x in a), "" if short else " blocks")


def lines(cells, short=False):
    return " ".join(line(l, c, ref, name, short) for l, c in CELLS if c in cells for ref, name in (("R6", "6-step dense"), ("R4", "4-step dense")))


T = {}
T["rows-fix-1"] = (
    "ROWS flash nvidia sched: correction, flicker by set, A-text and B-text (%s). No rerender and no figure changed: the earlier rows printed the strict "
    "set's block counts beside the joint set's ratios. Arm / dense, equal crf 23, seeds 42 / 43 / 44. Joint set = the 754 blocks lowest by the larger of "
    "the two clips' motion; strict set = blocks in both clips' own stillest 20 %%, its count in brackets. %s "
    "Table %s/TABLE.md section (b). [Authored by AI]" % (now, lines(("A-text", "B-text")), P))
T["rows-fix-2"] = (
    "ROWS flash nvidia sched: flicker by set, C-text, B-fl, A-fl (%s). Arm / dense, equal crf 23, seeds 42 / 43 / 44; joint = the 754 blocks lowest by "
    "the larger of the two clips' motion, strict = blocks in both clips' own stillest 20 %% [its count]. %s Seconds unchanged. Each pair now has a second "
    "file ...-arm-sound.mp4 with the arm's sound; the first carries the dense clip's sound only. [Authored by AI]" % (now, lines(("C-text", "B-fl", "A-fl"), short=True)))
a6 = [arm("t1882at-served", s, "R6")["strict"] for s in SEEDS]
a4 = [arm("t1882at-served", s, "R4")["strict"] for s in SEEDS]
T["reply-review"] = (
    "Re your review of ROWS A-text (%s): you are right: the brackets held the strict set's block counts beside the joint set's ratios. Changed, no "
    "rerender, no figure moved: (1) TABLE.md section (b) has one row per cell, seed and reference with joint [754 blocks], strict [its count] and own "
    "stillest [754 each] as separate figures, for all five cells; our A-text strict figures equal yours (%s on %s; %s on %s). Two ROWS notes "
    "follow with both sets for every cell. (2) Each pair has a second file <pair>-arm-sound.mp4: same picture (stream copy), the arm's sound. The page "
    "says the first carries the dense clip's sound only and that no sound measure of the arms was made. (3) The page records what your review covered: "
    "six frames of seeds 42-44, not full-rate swim or sound. (4) Noted: six-forward dense stays the default; no second capture set. "
    "%s/TABLE.md [Authored by AI]" % (
        now, " / ".join("%.3f" % x["ratio"] for x in a6), " / ".join(str(x["blocks"]) for x in a6),
        " / ".join("%.3f" % x["ratio"] for x in a4), " / ".join(str(x["blocks"]) for x in a4), P))
os.makedirs(os.path.join(HERE, "sent"), exist_ok=True)
for k, v in T.items():
    assert len(v) <= 1000, (k, len(v))
    with open(os.path.join(HERE, "sent", k + ".txt"), "w") as fh:
        fh.write(v + "\n")
    print(k, len(v), "chars")
    print(v)
    print()
