#!/usr/bin/env python3
"""Hand-off writer of run 5586 (task 1488): the 15 s spread arm is in blx04's line, the read follows on the next wake."""

import json, os

run = os.environ["TTP_RUN_DIR"]
rows15 = (
    "With the floor on the 15 s first + last clip takes 29.18 s against 29.79 s without (0.61 s faster, 4.41 against 4.53 s a forward; "
    "the author's table has 27.77 s, so 1.41 s over his with the floor on, 2.02 s without)."
)
rec = (
    "Time check, 15 s, floor on, 3-clip means: 6 forwards x 4.41 = 26.46 + decode 2.11 + before denoise 0.42 + first-forward set-up 0.08 + "
    "audio 0.07 + after the last forward 0.03 = 29.18 s, nothing left over. Floor off: 6 x 4.53 = 27.16 + 2.03 + 0.42 + 0.09 + 0.07 + 0.02 = 29.79 s."
)
miss = (
    "Three picture lines missed, on / off: held frames 3.3 / 1.7 %, fur detail at frame 120 2.19 / 2.36, brightness at frame 120 111.5 / 109.7. "
    "The rule written first allows such a miss only when two dense runs without the floor differ by as much; job 085 measures that difference."
)
ten = (
    "The 10 s first + last cell is unchanged: ready (15.20 against 16.53 s, 1.33 s faster, the author's 15.22 s) and it lands first, as soon as the "
    "Flash port is on origin/ltx-rt and GitHub answers from blx04. VBench is still owed: no scoring route is up."
)
msg = "\n".join(
    [
        "Flash 15 s first + last, matmul block-table floor: the run that decides this cell is in blx04's line as one job (085: dense, no floor, "
        "padded to 113664, seeds 44, 42, 43, 600 s, preemptable). At 04:29 PST it was next behind a running job; its picture rows are computed on "
        "CPU right after, so the verdict should be in at about 05:00 PST. Nothing else was started.",
        rows15,
        miss,
        rec,
        ten,
    ]
)
res = {
    "status": "waiting",
    "summary": " ".join(
        [
            "The 15 s spread arm of rule addendum 2 is submitted as ordered: one blx04 job (085, label flashld15 on head 59c3debd2a7d, floor off, rung "
            "113664 as a plain rung, 1 warm + seeds 44 / 42 / 43, 600 s, preemptable) through chain1488d; host load at submit 171 / 138 / 92 "
            "(other projects' processes). The detached CPU waiter post1488d computes its picture rows against the floor-off arm with qual1488.sh.",
            rows15,
            miss,
            rec,
            "No verdict yet: the next wake reads the crops and difference sheet, then scratch/spread15.py, judges by the addendum as written and "
            "posts the one ROWS flash floor 15 s spread note.",
            ten,
            "Not landed, nothing pushed. Ledger: blx04 change #8160 (the data folder).",
        ]
    ),
    "message": msg,
    "waiting_for": "blx04 job 085 (the 15 s spread arm) and its CPU picture rows; beside it the Flash port on origin/ltx-rt and a VBench scoring route",
    "retry_when": "bash tt-project/t1488/wake1488.sh",
    "retry_after_s": 1500,
    "wake_tier": "standard",
    "next_step": "NOTES.md section 04:30 PST 12-08: read RESULT15S.txt and the look files, run scratch/spread15.py, judge, post the ROWS note",
    "outcome": "kept",
    "artifacts": [
        "/home/smarton/fasth3/tt-metal/tt-project/t1488/chain1488d.sh",
        "/home/smarton/fasth3/tt-metal/tt-project/t1488/post1488d.sh",
        "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1488/scratch/spread15.py",
        "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1488/NOTES.md",
        "/home/smarton/fasth3/private/flash/timings/QUAL-flashon15-vs-flashoff15-n362.txt",
    ],
    "metrics": {
        "flash_15s_fl_on_mean_s": 29.18,
        "flash_15s_fl_off_mean_s": 29.79,
        "flash_15s_fl_gain_s": 0.61,
        "author_15s_fl_s": 27.77,
        "flash_15s_fl_gap_to_author_on_s": 1.41,
        "flash_15s_fwd_on_s": 4.410,
        "flash_15s_fwd_off_s": 4.526,
        "flash_10s_fl_on_mean_s": 15.20,
        "flash_10s_fl_off_mean_s": 16.53,
        "spread_arm_job": "blx04 085",
    },
    "tried": [
        {
            "title": "15 s spread arm (rung 113664, floor off), one blx04 job",
            "outcome": "kept",
            "result": "submitted 04:23 PST as job 085, queued; rows not in yet",
        }
    ],
    "context_gaps": [],
    "followups": [],
}
json.dump(res, open(os.path.join(run, "result.json"), "w"), indent=1)
print("written", os.path.join(run, "result.json"), len(msg))
