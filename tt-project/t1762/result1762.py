#!/usr/bin/env python3
"""Write the hand-off of task 1762: result1762.py <run dir> <status> [vbtext line file]."""
import json, os, sys
T = os.path.dirname(os.path.abspath(__file__))
run, status = sys.argv[1], sys.argv[2]
msg = open(f"{T}/message.txt").read().strip()
if "VBTEXT" in msg and status == "done":
    sys.exit("message.txt still has VBTEXT")
P = "/home/smarton/fasth3/private/flash-still"
r = {
 "status": status,
 "summary": open(f"{T}/summary.txt").read().strip(),
 "message": msg,
 "outcome": "rejected",
 "no_push": "measure and read only: notes, drivers and scripts under tt-project/t1762, rows under /home/smarton/fasth3/private/flash-still",
 "cells": ["record-read", "text-still-s42", "text-still-s43", "fl-s42", "fl-s43", "fl-s44", "stage-split"],
 "artifacts": [f"{P}/TABLE.md", f"{P}/RULE.txt", f"{P}/pairs/", f"{P}/sheets/", f"{P}/rows/text-seconds.txt",
               f"{P}/rows/text-picture.txt", f"{P}/rows/fl-table.txt", "tt-project/t1762/NOTES.md"],
 "metrics": json.load(open(f"{T}/metrics.json")),
 "tried": [
  {"title": "Flash, forward 1 dense, forwards 2-6 sparse, tau 1.25, text with a still camera (6 pairs, padded 73728)",
   "outcome": "rejected",
   "result": "3.76-3.92 s saved (arm 9.99-10.29 s); still-area flicker at crf 23 x5.7 to x22 of stock's on 6 of 6; background stability over 1.10 x stock's on 5 of 6"},
  {"title": "the same arm on first+last, seeds 42-44, padded 77824 (clips of task #1736)",
   "outcome": "rejected",
   "result": "3.21-3.54 s saved (arm 11.39-11.75 s); flicker at crf 23 x2.2 to x4.4 of stock's on 3 of 3; VBench motion smoothness under stock on 3 of 3; luma fit and background stability hold"}],
 "context_gaps": ["The tree has a switch for the first n forwards dense (H3_SOL_DENSE_STEPS) and none for the last n; the proposal needs one."],
 "followups": json.load(open(f"{T}/followups.json")),
}
if status == "waiting":
    r.update(json.load(open(f"{T}/waiting.json")))
    # a waiting hand-off posts no chat answer (the full one goes with done) and names the open rows
    r.pop("message", None)
    r["summary"] = r["summary"].replace("VBTEXT", "text VBench is not scored yet (the scoring moved from yyz2-c31u02 to yyz2-c21u08 at 09:01 PST and started again), its rows cannot turn the verdict.")
    r.pop("outcome", None)
    r.pop("followups", None)  # they go with the done hand-off, once
json.dump(r, open(f"{run}/result.json.tmp", "w"), indent=1)
os.replace(f"{run}/result.json.tmp", f"{run}/result.json")
print("result.json", status, len(msg), "chars of message")
