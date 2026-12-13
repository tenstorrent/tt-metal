#!/usr/bin/env python3
"""Write the hand-off of task 1762: result1762.py <run dir> <status>.

message.txt and summary.txt carry the placeholder VBT2 where the VBench row of the candidate (T2: forwards 1, 5, 6
dense, 2-4 sparse) goes; a done hand-off is refused while it is there, a waiting one names the open rows instead."""
import json, os, sys
T = os.path.dirname(os.path.abspath(__file__))
run, status = sys.argv[1], sys.argv[2]
msg = open(f"{T}/message.txt").read().strip()
summary = open(f"{T}/summary.txt").read().strip()
if status == "done" and any(k in msg or k in summary for k in ("VBT2", "VBT3LINE")):
    sys.exit("message.txt or summary.txt still has a VBench placeholder")
P = "/home/smarton/fasth3/private/flash-still"
r = {
 "status": status,
 "summary": summary,
 "message": msg,
 "outcome": "rejected",
 "no_push": "measure and read only: notes, drivers and scripts under tt-project/t1762, rows under /home/smarton/fasth3/private/flash-still",
 "cells": ["record-read", "text-still-s42", "text-still-s43", "fl-s42", "fl-s43", "fl-s44", "stage-split"],
 "artifacts": [f"{P}/TABLE.md", f"{P}/RULE.txt", f"{P}/pairs/", f"{P}/sheets/", f"{P}/rows/text-seconds.txt",
               f"{P}/rows/text-picture.txt", f"{P}/rows/fl-table.txt", f"{P}/rows/dt/rows.txt", f"{P}/rows/df/rows.txt", f"{P}/rows/dg/rows.txt",
               "tt-project/t1762/NOTES.md", "tt-project/t1762/note-df.txt"],
 "metrics": json.load(open(f"{T}/metrics.json")),
 "tried": [
  {"title": "Flash, forward 1 dense, forwards 2-6 sparse, tau 1.25, text with a still camera (6 pairs, padded 73728)",
   "outcome": "rejected",
   "result": "3.76-3.92 s saved (arm 9.99-10.29 s); still-area flicker at crf 23 x5.7 to x22 of stock's on 6 of 6; background stability over 1.10 x stock's on 5 of 6; VBench motion smoothness under stock on 6 of 6"},
  {"title": "the same arm on first+last, seeds 42-44, padded 77824 (clips of task #1736)",
   "outcome": "rejected",
   "result": "3.21-3.54 s saved (arm 11.39-11.75 s); flicker at crf 23 x2.2 to x4.4 of stock's on 3 of 3; VBench motion smoothness under stock on 3 of 3; luma fit and background stability hold"},
  {"title": "T1: sparse on forwards 2-5, last forward dense (cafe seeds 42, 43; first+last seed 42)",
   "outcome": "rejected",
   "result": "text 10.66-10.82 s; still-area flicker x4.4 and x6.3 of stock's, over Console's; first+last 12.48 s, 0.04 | 0.06 against stock 0.05 | 0.04"},
  {"title": "T2: sparse on forwards 2-4, last two forwards dense, full lines (6 text pairs, first+last seeds 42-44)",
   "outcome": "rejected",
   "result": "2.00-2.40 s saved in the job of 10:54 PST (text 11.43-11.78 s, first+last 12.77-12.84 s); flicker under Console's on 9 of 9 (rule block 6 holds) but over 1.10 x stock's on 5 of 6 text clips; VBench on CPU outside stock's seed range on 3 of 8 lines (by 0.0003-0.0016); background over 1.10 x stock's on 3 of 6 text clips; brightness holds"},
  {"title": "T3: sparse on forwards 2-3, forwards 1 and 4-6 dense, full lines (6 text pairs, first+last seeds 42-44; the agent's fallback, message id 5386)",
   "outcome": "rejected",
   "result": "1.08-1.59 s saved (text 12.31-12.57 s, first+last 13.45-13.79 s); flicker under Console's on 9 of 9 but over the stricter line of 1.2 x stock's on 3 of 9 (1.23, 1.23, 1.25 x); background holds 8 of 9; brightness holds; by rule block 6 neither arm goes"},
  {"title": "sparse on forward 2 only (cafe seed 42, first+last seed 42; one seed each)",
   "outcome": "shelved",
   "result": "text 13.06 s (0.84 s saved), flicker x0.98 of stock's; first+last 14.13 s (0.68 s saved), 0.05 | 0.04, stock's level"}],
 "context_gaps": [
  "The tree has a switch for the first n forwards dense (H3_SOL_DENSE_STEPS) and none for the last n; a preset of a dense-tail arm needs one.",
  "The update of 11:06 PST (message id 5392, order o831) is for task 1777 and a new brightness-constant task: nothing was changed for it in task 1762.",
  "Rule block 6 names no margin for a near miss: T3 is 0.0003 over 1.2 x stock on two text clips and T2 is 0.0003-0.0016 under stock's seed range on three VBench lines. The rule was kept as written (neither); whether such misses count is the agent's call.",
  "RULE.txt gives the flicker bar against stock (1.10 x); message id 5339 adds 'or at least under Console's on both job kinds' for choosing the candidate. Which of the two decides a preset is the owner's call: T2 passes the second and misses the first."],
 "followups": json.load(open(f"{T}/followups.json")),
}
if status == "waiting":
    r.update(json.load(open(f"{T}/waiting.json")))
    # a waiting hand-off posts no chat answer (the full one goes with done) and names the open rows
    r.pop("message", None)
    r["summary"] = "Waiting on the CPU VBench rows of arm T3; every other line is read and the verdict (neither) does not depend on them. " + r["summary"].replace(
        "VBT3LINE", "on the device backend (first read, all nine clips) inside on 3 of 8 lines; of the five misses four are within 0.002 of their bar and one is not (text background, doorstep seed 43 at 0.9685 against stock's lowest 0.9847), so the CPU rows of the nine T3 clips decide (job vb1762t3cpu on the scoring host; the wait step final1762.py writes them in and sends the note).")
    r.pop("outcome", None)
    r.pop("followups", None)  # they go with the done hand-off, once
json.dump(r, open(f"{run}/result.json.tmp", "w"), indent=1)
os.replace(f"{run}/result.json.tmp", f"{run}/result.json")
print("result.json", status, len(msg), "chars of message")
