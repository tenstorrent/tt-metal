#!/usr/bin/env python3
"""Hand-off writer of run 5578 (task 1488). Usage: handoff1488c.py "<15 s cell sentence>" "<15 s picture rows or 'not read yet'>"."""

import json, os, sys

cell15, pic15 = sys.argv[1], sys.argv[2]
run = os.environ["TTP_RUN_DIR"]
rows10 = (
    "10 s first + last (1344x768, 6 forwards, blx04, head bd5a77207f8c, 1 warm + 3 timed clips): floor on 15.13 / 15.08 / 15.38 s a call "
    "(mean 15.20, job 038, host load 54.3 at start, 32.8 at end), off key 16.41 / 16.43 / 16.74 (mean 16.53, job 043, load 70.5 -> 32.2): "
    "1.33 s a clip faster, 2.23 against 2.45 s a forward."
)
rows15 = (
    "15 s first + last (head 59c3debd2a7d): on 29.26 / 28.88 / 29.41 (mean 29.18, job 053, load 75.3 -> 35.9), off 29.78 / 29.59 / 30.00 "
    "(mean 29.79, job 066, load 41.9 -> 29.0): 0.61 s a clip faster, 4.41 against 4.53 s a forward (x 6 = 0.72 s)."
)
gap = (
    "gap: the 10 s first + last clip takes 15.13 s (median) against the author's 15.22 s, so the author's time is matched; it is 7.13 s over the "
    "8.0 s target. Open cuts: only what task #1491's measured forward split ranks, and its ranked list is not in yet; low-fidelity attention "
    "matmuls and Sol attention on Flash text requests missed their picture lines and are not taken."
)
rec = (
    "reconcile (10 s, on, seed 42): text 0.02 + picture encode 0.16 + 6 forwards 13.51 (2.32, then 2.23-2.24) + audio 0.06 + decode 1.29 + "
    "rest 0.10 = 15.14 against 15.13 measured (0.01 rounding). 15 s on, seed 42: 0.02 + 0.16 + 26.59 + 0.07 + 2.30 + 0.11 = 29.25 against 29.26."
)
unch = (
    "unchanged-cells: MINIMAX_H3_AGMM_TABLE_FLOOR=0 gives the base clip byte for byte (3 of 3 seeds, frames, audio, latents); served 8-step "
    "HyperFlow (7.54 | 7.55 s) and LightX2V (4.30 | 4.34 s) are byte-identical head against base 297e7379abb5 (2 of 2); the 10 s clips on the "
    "15 s head equal those of the 10 s head (3 of 3)."
)
pic10 = (
    "Picture, 10 s, on / off, 3-seed means: background kept 0.759 / 0.759; sign-text flicker 0.166 / 0.162 (line 0.167, holds); leaves 0.164 / "
    "0.158 (0.001 over the 3 % line, inside the 0.004 spread of two dense runs, tolerated by the rule written first); pulse 0.0356 / 0.0363; "
    "held frames 9.7 / 11.3 %; fur window 1.97 / 2.01, 1.91 / 1.89, 2.44 / 2.41; last frame 34.24 / 34.23 dB; rows from the lossless export. "
    "Crops and the difference video were read before the lines decided: no artifact in on that off lacks."
)
vb = (
    "VBench: not scored. fasth3-score answers route none (both Beanfield scoring hosts do not answer, the exabox connection is down); a "
    "detached waiter starts the 12-clip list when a route is up. Nothing is scored on blx04."
)
msg = "\n".join(
    [
        "Flash, matmul block-table floor: the 10 s first + last cell is measured on its exact head and ready to land; it has not landed, because the "
        "Flash port is not on origin/ltx-rt yet and GitHub refuses from blx04 (known, until about 09:00 PST).",
        rows10,
        pic10,
        unch,
        rows15,
        "15 s picture rows: " + pic15,
        cell15,
        gap,
        rec,
        vb,
        "Not taken: 5 s first keyframe (6.28 -> 6.02 s on task #1474's rows, under tonight's 0.4 s host noise, and it missed the pulse line); 15 s text "
        "and 15 s first keyframe (one rung, 111616; first keyframe missed the flicker line); 5 s text, 5 s first + last, 10 s text, 10 s first "
        "keyframe (no gain).",
    ]
)
res = {
    "status": "waiting",
    "summary": " ".join(
        [
            "Not landed yet: the 10 s first + last cell (commits f0f2d48955fe, c7938e213166, 5bf7020359ab, 98a330c029b2, bd5a77207f8c) is device-proven on "
            "its exact head and waits only on the Flash port reaching origin/ltx-rt and on GitHub.",
            rows10,
            unch,
            rows15,
            cell15,
            "The ROWS flash floor note is posted (with one correction note). " + vb,
            gap,
            rec,
        ]
    )
    + "\nwhy this size: the branch still carries task 1456's unlanded Flash commits under my own; my own change is about 250 added lines for the "
    "10 s cell and one small commit for the 15 s rung; the land branch will hold only my commits.",
    "message": msg,
    "waiting_for": "the Flash port on origin/ltx-rt (and GitHub from blx04); beside it a VBench scoring route",
    "retry_when": "bash tt-project/t1488/wake1488.sh",
    "retry_after_s": 1800,
    "wake_tier": "standard",
    "next_step": "read what the probe names (VBench logs), then land the five 10 s commits per NOTES.md once the Flash file is on origin/ltx-rt",
    "outcome": "kept",
    "artifacts": [
        "/home/smarton/fasth3/data/t1488/RESULT.txt",
        "/home/smarton/fasth3/data/t1488/READ15.txt",
        "/home/smarton/fasth3/private/flash/timings/QUAL-flashon15-vs-flashoff15-n362.txt",
        "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1488/NOTES.md",
        "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1488/scratch/rows-note-0408.txt",
    ],
    "metrics": {
        "flash_10s_fl_on_mean_s": 15.20,
        "flash_10s_fl_off_mean_s": 16.53,
        "flash_10s_fl_gain_s": 1.33,
        "author_10s_fl_s": 15.22,
        "gap_to_8s_target_s": 7.13,
        "flash_15s_fl_on_mean_s": 29.18,
        "flash_15s_fl_off_mean_s": 29.79,
        "flash_15s_fl_gain_s": 0.61,
    },
    "tried": [
        {
            "title": "table floor + rung 77824, Flash 10 s first + last",
            "outcome": "kept",
            "result": "15.20 against 16.53 s a call, bytes and picture rows hold; ready, not landed",
        },
        {
            "title": "table floor + rung 113664, Flash 15 s first + last",
            "outcome": "kept" if "ready" in cell15 else "shelved",
            "result": "29.18 against 29.79 s a call; " + pic15[:160],
        },
        {
            "title": "15 s spread arm (rung 113664, floor off)",
            "outcome": "shelved",
            "result": "not submitted: the 04:06 PST update allows no new device job",
        },
        {
            "title": "VBench on the 10 s and 15 s pairs",
            "outcome": "shelved",
            "result": "no scoring route up; waiter started",
        },
    ],
    "context_gaps": ["the author's 15 s first + last time, to state the 15 s gap against his table"],
    "followups": [
        {
            "title": "Flash 15 s first + last: the spread arm that decides whether the table-floor rung 113664 can be taken",
            "kind": "code",
            "spec": "Task 1488 left the 15 s first + last cell out (commit 59c3debd2a7d on branch ttp/t1488-flash-dense-matmul-block-table-floor-on-, not landed): gain 0.61 s a clip (29.18 against 29.79 s, per forward 4.41 against 4.53 s), but held frames 3.3 / 1.7 %, fur detail at frame 120 2.19 / 2.36 and luma at frame 120 111.5 / 109.7 miss, and rule addendum 2 (/home/smarton/fasth3/private/flash/RULE-port-add2-1488.txt) tolerates a miss only inside the spread of two dense arms at different padded lengths, which was not measured. Run that arm on blx04 through the broker: dense, floor off, bucket 113664, 1 warm + 3 timed clips seeds 44 / 42 / 43, one 600 s preemptable job, never 1200 (recipe: worktree NOTES.md of task 1488, the section on the spread arm). Then tt-project/t1488/qual1488.sh on it against flashoff15 gives the spread per line; if each of the three misses is inside it and the 2x crops show no new artifact, the commit can land alone after the 10 s cell; else it stays out. needs an order: a new device job (the 04:06 PST 12-08 update allowed none).",
        },
        {
            "title": "Flash 15 s first + last darkens on seed 44 with the floor on and off",
            "spec": "Seen in task 1488's 15 s pair, in both arms, so not the table floor: hedgehog ex4 first + last, 362 frames, seed 44, luma 124.5 at frame 0, 99.2 / 101.6 at frame 24, 90.9 / 85.7 at frame 120 (seeds 42 and 43 keep 121-123). Clips: /home/smarton/fasth3/data/t1488/out/flashon15 and flashoff15; rows: /home/smarton/fasth3/private/flash/timings/QUAL-flashon15-vs-flashoff15-n362.txt. Check it against the known dark LightX2V clip past 124 frames (order 3131 c) before any new work: it may be the same cause.",
        },
    ],
}
json.dump(res, open(os.path.join(run, "result.json"), "w"), indent=1)
print("written", os.path.join(run, "result.json"), len(msg))
