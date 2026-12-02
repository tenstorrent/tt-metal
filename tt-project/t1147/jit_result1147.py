#!/usr/bin/env python3
# t1147: the final hand-off jit1147.sh writes to $TTP_RESULT after the JIT row (model-free).
# usage: jit_result1147.py <result.json>, with FREED_G, LEFT, HOME_FREE, COMMIT, OUT, OKS, GONE in the environment.
import json, os, sys

e = os.environ
freed = float(e["FREED_G"])
left = e.get("LEFT", "").split()
oks = e.get("OKS", "").split()
gone = e.get("GONE", "").split()
T = "tt-project/t1147"
out = os.path.relpath(e["OUT"], "/home/smarton/fasth3/tt-metal")
why = {"t875/jit": "task #925's prep script copies from it: it stays until task #925 closes",
       "t1115/jit": "task #1165's prep script copies from it: it stays until task #1165 closes"}
# the model run of 13:45-14:10 PST 12-02 (woken for the urgent disk pass that then moved to task #1172)
early = ("At 13:58-14:01 PST a model run of this task, woken for the urgent disk pass that then moved to task "
         "#1172, deleted the t789 JIT group early (12 folders, 7.0 G; only this task's own age margin held "
         "them) and t1048/dit_cache (5.1 G, a finished task's device weight cache): /home went from 396 to "
         "400 G free. ")
left_txt = "; ".join(f"{d} ({why.get(d, 'see ' + out + '/plan-jit.out and deleted.log')})" for d in left) or "none"
if left:
    left_txt += f" (the check that left each: {out}/plan-jit.out)"
jit = (f"{freed:.1f} G freed after the list's times ({len(oks)} folders checked and deleted"
       + (f", {len(gone)} gone before the run" if gone else "") + f"); left: {left_txt}; t925's copy untouched")
res = {
    "status": "done",
    "summary": (
        "blx04 data folder by the disk check's measure: 1122 G at 05:22 PST, 1003 G at 05:43 PST 12-02 (the one "
        "count at each end the spec allows; none after the JIT row). This task deleted 85.5 G in 592 items in the "
        "morning: lossless frame dumps of t1048, t1065, t1059 and t1062 (35.4 G), t914/out npy, t767 csv and t871 pt "
        "(20.1 G), 111 build trees of 56 finished tasks (24.7 G), t913 and t792 wpc npy (2.3 G) and 280 exported "
        "clips of t1048, t1066 and t1072 that have a same-name, same-size copy under private/ (3.0 G). "
        + early +
        f"The JIT row ran by itself in the evening: {jit}. /home had {e['HOME_FREE']} G free after it. "
        "Room for task #1123's rows at 05:43 PST: about 147 G under the 1150 G line, so its 140 G row fit alone "
        "and its 77 G row fit alone, not both at once. What else could go and what each item needs: "
        f"{T}/NOTES.md."),
    "outcome": "kept",
    "no_push": "disk cleanup and notes only",
    "artifacts": [f"{T}/NOTES.md", f"{T}/deleted.log", f"{out}/deleted.log", f"{out}/plan-jit.out",
                  f"{T}/du-before.txt", f"{T}/du-after.txt"],
    "metrics": {"data_G_before_0522PST": 1122, "data_G_after_0543PST": 1003, "deleted_G_morning": 85.5,
                "deleted_items_morning": 592, "deleted_G_1358PST": 12.1, "jit_row_freed_G": freed, "jit_left": left,
                "home_free_G_after_jit": int(e["HOME_FREE"]), "jit_files_committed": e.get("COMMIT", "no")},
    "cells": {
        "scan": "one find pass at 05:22 PST: 7969 large or dump files (922 G), 11393 symlinks, 126 build trees",
        "dumps": "35.4 G of yuv dumps and t1065/lossless; 22.4 G of npy, csv and pt dumps",
        "trees": "111 build trees of 56 finished tasks, 24.7 G",
        "jit": jit,
        "clips": "280 mp4 of t1048, t1066 and t1072 with a same-name, same-size copy under private/, 3.0 G",
        "list": f"{T}/NOTES.md: what else could go and what each item needs",
    },
    "tried": [
        {"title": "rows 1-3 of the approved list and same-kind extras", "outcome": "kept", "result": "82.5 G"},
        {"title": "clips row, only files with a private copy", "outcome": "kept", "result": "3.0 G"},
        {"title": "t789 JIT group and t1048/dit_cache at 13:58 PST", "outcome": "kept", "result": "12.1 G"},
        {"title": "JIT rows after their times", "outcome": "kept", "result": f"{freed:.1f} G"},
    ],
}
tmp = sys.argv[1] + ".tmp"
with open(tmp, "w") as f:
    json.dump(res, f, indent=1)
os.rename(tmp, sys.argv[1])
