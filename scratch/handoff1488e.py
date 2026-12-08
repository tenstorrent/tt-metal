#!/usr/bin/env python3
# Task 1488, run 5591: writes the hand-off after the read of the 15 s spread arm (blx04 job 085).
import json
import os

run = os.environ["TTP_RUN_DIR"]
msg = (
    "Flash floor, 15 s first + last (task #1488, 04:57 PST 12-08): not taken yet. With the floor the 15 s clip is "
    "29.18 s against 29.79 s as served (0.61 s faster); the author's table says 27.77 s, so 1.41 s is left. The check "
    "arm that measures the spread between two runs without the floor (blx04 job 085, the floor's bucket 113664, no "
    "floor) took 30.57 s.\n"
    "Picture: two of the three lines that missed are inside that spread (held frames 3.33 against 1.67 %, spread 1.67; "
    "fur detail at frame 120 2.19 against 2.36, spread 0.45). One is not: brightness at frame 120 is 1.80 grey levels "
    "apart (111.47 against 109.67), the spread is 0.63. It comes from seed 44 alone, where every arm darkens from "
    "124.5 at frame 0 to 86-91 at frame 120; the floor's clip is the brighter one. By eye the clips are clean, no new "
    "artifact.\n"
    "By the rule as written the cell does not pass, so its commit 59c3debd2a7d stays out. My recommendation is to take "
    "it with the miss told (its own small commit, off key MINIMAX_H3_AGMM_TABLE_FLOOR=0); the coordinator decides.\n"
    "Unchanged: the 10 s first + last cell (15.20 against 16.53 s, the author's 15.22 s) is ready and lands once the "
    "Flash port is on ltx-rt and GitHub answers from blx04. VBench rows are still owed: no scoring host answers. Not "
    "known: why seed 44 darkens at 15 s in every arm, and why the gain is 0.61 s and not the 1.6 s estimated."
)
res = {
    "status": "waiting",
    "summary": " ".join(
        [
            "Read the 15 s spread arm (blx04 job 085, dense, no floor, rung 113664; rc 0, 1 warm + 3 timed clips in one 600 s job).",
            "15 s first + last Flash: floor on 29.18 s, off 29.79 s, spread arm 30.57 s; the author's table 27.77 s (1.41 / 2.02 / 2.80 s over).",
            "By rule addendum 2 as written the cell does not pass: held frames and fur detail at frame 120 are tolerated misses (inside the spread), luma at frame 120 is +1.80 against a spread of 0.63 (seed 44 alone).",
            "Note 'ROWS flash floor 15 s spread' posted with every number and my recommendation to take the cell with the miss told; the coordinator decides, 59c3debd2a7d stays off the land branch until then.",
            "Slip: I printed the number table before opening the crops; the crops were read before the verdict.",
            "The 10 s first + last stack (five commits, 15.20 against 16.53 s, about 7.2 s over the 8.0 s target; open cuts are task #1491's list) still waits for the Flash pipeline file on origin/ltx-rt and for GitHub from blx04; VBench rows are owed (no scoring host answers).",
        ]
    ),
    "message": msg,
    "waiting_for": "the Flash port on origin/ltx-rt (task #1457's push; GitHub does not answer from blx04 yet), a VBench scoring route, and the coordinator's word on the 15 s cell",
    "retry_when": "bash tt-project/t1488/wake1488.sh",
    "retry_after_s": 1800,
    "wake_tier": "standard",
    "next_step": "NOTES.md section 'Run 5591': Flash file on origin/ltx-rt: land the five 10 s commits from a land branch (recipe at NOTES.md lines 185-250); VBench list ended: read the logs, post the rows, touch READVB",
    "outcome": "kept",
    "no_push": "notes and drivers only on this branch; the code lands from a land branch off origin/ltx-rt once the Flash port is there",
    "artifacts": [
        "/home/smarton/fasth3/private/flash/timings/QUAL-flashld15-vs-flashoff15-n362.txt",
        "/home/smarton/fasth3/private/flash/timings/QUAL-flashon15-vs-flashoff15-n362.txt",
        "/home/smarton/fasth3/data/t1488/RESULT15S.txt",
        "/home/smarton/fasth3/data/t1488/post-look15s/",
        "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1488/scratch/rows-note-15s-spread.txt",
        "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1488/scratch/spread15.py",
        "/home/smarton/fasth3/private/flash/RULE-port-add2-1488.txt",
    ],
    "metrics": {
        "on15_s": 29.18,
        "off15_s": 29.79,
        "spread_arm15_s": 30.57,
        "author15_s": 27.77,
        "gain15_vs_served_s": 0.61,
        "per_forward_on_off_ld_s": "4.410 / 4.526 / 4.680",
        "held_frames_on_off_ld_pct": "3.33 / 1.67 / 3.33 (spread 1.67: tolerated miss)",
        "fur_f120_on_off_ld": "2.19 / 2.36 / 1.90 (spread 0.45: tolerated miss)",
        "luma_f120_on_off_ld": "111.47 / 109.67 / 110.30 (spread 0.63: miss)",
        "host_load1_at_clips": "on 46/37/31, off 31/31/30, spread arm 35/33/28",
        "on10_s": 15.20,
        "off10_s": 16.53,
        "notes_commit": "573a0642fce9",
    },
    "self_check": {
        "arm_valid": "run log shows bucket 113664 on all 4 clips and extra_rungs 113664; the no-floor switch is the label's setting in tt-project/t1488/run1488.sh, not seen as a log line",
        "rule": "addendum 2 read as written; not rewritten",
        "device_jobs": "none started this run",
        "root_files": "tp-commit --check lists none of task 1488's (only t1496's)",
        "vbench": "not scored: fasth3-score-bean up says no usable host",
    },
    "tried": [
        {
            "title": "matmul block-table floor at rung 113664 (15 s first + last)",
            "outcome": "shelved",
            "result": "29.79 -> 29.18 s; luma at frame 120 misses by more than the measured dense spread (1.80 against 0.63), so by rule addendum 2 the cell does not pass; recommendation to take it is with the coordinator",
        }
    ],
    "context_gaps": [],
    "followups": [
        {
            "title": "Flash 15 s first + last: seed 44 darkens by 34 to 39 grey levels by frame 120 in every dense arm",
            "spec": "Finding of task #1488 (run 5591): HyperFlow Flash (6 forwards) 15 s first + last 1344x768, hedgehog ex4 start picture, seed 44: luma falls from 124.5 at frame 0 to 85.7 (as served, rung 120320), 87.2 (rung 113664, no floor) and 90.9 (floor on) at frame 120, while seeds 42 and 43 stay at 120.7-122.8. Tables: /home/smarton/fasth3/private/flash/timings/QUAL-flashld15-vs-flashoff15-n362.txt and QUAL-flashon15-vs-flashoff15-n362.txt; clips under /home/smarton/fasth3/data/t1488/out/flashoff15, flashon15, flashld15. Read first, from clips and records, whether the 10 s clip of the same seed and the author's own code darken the same way (task #1474's and task #1456's records); only then decide on a device job (blx04 broker, 600 s, preemptable). Not the floor's doing: it is in the arm without it.",
            "kind": "code",
        }
    ],
}
with open(os.path.join(run, "result.json"), "w") as f:
    json.dump(res, f, indent=1)
print("wrote", os.path.join(run, "result.json"), len(msg))
