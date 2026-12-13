#!/usr/bin/env python3
"""Write the hand-off of task 1762: result1762.py <run dir> <status>.

message.txt and summary.txt carry the placeholder VBT2 where the VBench row of the candidate (T2: forwards 1, 5, 6
dense, 2-4 sparse) goes; a done hand-off is refused while it is there, a waiting one names the open rows instead."""
import json, os, sys
T = os.path.dirname(os.path.abspath(__file__))
run, status = sys.argv[1], sys.argv[2]
msg = open(f"{T}/message.txt").read().strip()
summary = open(f"{T}/summary.txt").read().strip()
if status == "done" and ("VBT2" in msg or "VBT2" in summary):
    sys.exit("message.txt or summary.txt still has VBT2")
P = "/home/smarton/fasth3/private/flash-still"
r = {
 "status": status,
 "summary": summary,
 "message": msg,
 "outcome": "rejected",
 "no_push": "measure and read only: notes, drivers and scripts under tt-project/t1762, rows under /home/smarton/fasth3/private/flash-still",
 "cells": ["record-read", "text-still-s42", "text-still-s43", "fl-s42", "fl-s43", "fl-s44", "stage-split"],
 "artifacts": [f"{P}/TABLE.md", f"{P}/RULE.txt", f"{P}/pairs/", f"{P}/sheets/", f"{P}/rows/text-seconds.txt",
               f"{P}/rows/text-picture.txt", f"{P}/rows/fl-table.txt", f"{P}/rows/dt/rows.txt", f"{P}/rows/df/rows.txt",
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
   "result": "1.73-2.70 s saved (text 11.42-11.75 s, first+last 12.80-13.10 s); flicker under Console's on 9 of 9 but over 1.10 x stock's on 5 of 6 text clips and 1 of 3 first+last clips; background over 1.10 x stock's on 3 of 6 text clips, holds on first+last; brightness holds"},
  {"title": "sparse on forwards 2-3 only (cafe seed 42, first+last seed 42; one seed each)",
   "outcome": "shelved",
   "result": "text 12.27 s (1.63 s saved), flicker x1.09 of stock's; first+last 13.46 s (1.35 s saved), 0.04 | 0.05 against stock 0.05 | 0.04; full lines not run (follow-up)"},
  {"title": "sparse on forward 2 only (cafe seed 42, first+last seed 42; one seed each)",
   "outcome": "shelved",
   "result": "text 13.06 s (0.84 s saved), flicker x0.98 of stock's; first+last 14.13 s (0.68 s saved), 0.05 | 0.04, stock's level"}],
 "context_gaps": [
  "The tree has a switch for the first n forwards dense (H3_SOL_DENSE_STEPS) and none for the last n; a preset of a dense-tail arm needs one.",
  "The update of 10:38 PST (order o818, message id 5376, audio decode traces) reached this run cut at 500 characters; `ttp obligation show o818` gave one line. It reads as another task's work, so nothing was changed for it here.",
  "RULE.txt gives the flicker bar against stock (1.10 x); message id 5339 adds 'or at least under Console's on both job kinds' for choosing the candidate. Which of the two decides a preset is the owner's call: T2 passes the second and misses the first."],
 "followups": json.load(open(f"{T}/followups.json")),
}
if status == "waiting":
    r.update(json.load(open(f"{T}/waiting.json")))
    # a waiting hand-off posts no chat answer (the full one goes with done) and names the open rows
    r.pop("message", None)
    r["summary"] = "Waiting on the VBench rows of the candidate; every other line is read. " + r["summary"].replace(
        "VBT2", "T2's VBench rows are not scored yet (job vb1762t2 on the scoring host).")
    r.pop("outcome", None)
    r.pop("followups", None)  # they go with the done hand-off, once
json.dump(r, open(f"{run}/result.json.tmp", "w"), indent=1)
os.replace(f"{run}/result.json.tmp", f"{run}/result.json")
print("result.json", status, len(msg), "chars of message")
