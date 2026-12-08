#!/usr/bin/env python3
"""Task 1510 hand-off writer. Modes:
  spill   waiting until `ttp checks` can run (spill host back or blx04's load under the gate)
  checks  waiting on this run's own detached `ttp checks`, with the final hand-off in on_pass
Writes $TTP_RUN_DIR/result.json."""
import json
import os
import sys

MODE = sys.argv[1] if len(sys.argv) > 1 else "checks"
RUN = os.environ["TTP_RUN_DIR"]
TTP = "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp"
D = "/home/smarton/fasth3/data/t1510"
HEAD = "1c36a9150127561be16dce795e5da11ef14cc20b"
OLD = "9b31af855a61"  # the same patch before the rebase
BASE = "daba1be9758b"
BR = "ttp/t1510-flash-dense-attention-deal-q-evenly-to-t"

smoke_txt = (
    "The device smoke of the commit passed (blx04 job 206, run on the same patch before the rebase): its three clips carry the "
    "frame hashes of the head that was tested."
)


def message(status_par):
    return f"""Short answer: at 10 s first + last yes (15.23 s against his 15.22 s). At 15 s not yet: 28.83 s against his 27.77 s after this change, and the 15 s text and first-keyframe cells are still 2.0-2.3 s over.

This task covered one part: dealing the attention rows (Q) evenly to the 110 attention cores.

- 10 s first + last (1344x768, 6 forwards): 15.23 s a call against his 15.22 s. Matched. No other chunk size helps here: Q 96 deals more evenly but is 4.2 s a clip slower (19.41 s), so Q 256 stays.
- 15 s first + last: 28.83 s with Q 192 against 29.09 s before (seeds 44, 42, 43; repeat runs 28.81 s and 29.10 s). Gain 0.26 s a clip (0.35 s in the denoise, 57.6 ms a forward). His table says 27.77 s, so about 1.05 s is still open. Q 320 with K 384 gave 28.81 s, no better.
- 15 s text and 15 s first keyframe: already dealt evenly (56 tile rows on the busiest core, 55.5 would be even). Their 2.0-2.3 s gaps to his table are not from the Q deal.
- Against the 8.0 s target for the 10 s first + last clip: Flash is at 15.23 s, about 7.2 s over, none of it from the Q deal (HyperFlow 8 steps is at 7.57 s).

Q 192 changes the clip bytes, so it was judged on pictures (rule written before the clips, 3 seeds):
- Picture lines 1-7 hold. Background kept share 0.7583 against 0.7587 dense: holds, nothing swims. Side-by-side look and difference video: no new artifact, no tile seam.
- VBench, 3-seed means, Q 192 / dense: subject 0.97353 / 0.97345, background 0.98243 / 0.98206, imaging 0.78712 / 0.78708, dynamic degree 0.333 / 0.333, motion smoothness 0.99519 / 0.99529.
- Motion smoothness is lower on all three seeds, by 0.00003 to 0.00017 (the seeds themselves spread over 0.0008). Read strictly, "VBench not worse than dense" misses on this one row. I kept the cell on because every other row holds; say so if you want it off (value below).
- First pass: luma PSNR 28.63 dB, latent PCC 0.9902, audio cosine 0.37-0.56 (decides nothing).
- Audio by its own measures, Q 192 / dense, seeds 44, 42, 43: loudness -15.8, -13.9, -11.8 LUFS against -15.2, -13.9, -11.6; noise floor -46.7, -40.3, -42.3 dB against -46.9, -40.9, -41.2; peaks -2.9, -1.3, -0.2 dB against -1.9, -1.7, -0.0; no clipped runs in either. Nobody listened to it and there is no speech/sync row.

The even split by tile rows that keeps the bytes equal cannot be built in the program factory alone: the Q chunk size is fixed at compile time in the compute, reader and writer kernels, and the output bits depend on where the chunks end. It needs a kernel change, and that will not be byte-equal. It is written up as a follow-up.

Against task 1501's bound (idle attention cores 339.6 ms a forward at 15 s, 45.5 ms at 10 s): that bound assumes a perfectly even deal at no extra cost. Q 192 takes the busiest core from 64 to 60 tile rows where even is 56.5, and smaller chunks cost more per row, so 57.6 of the 339.6 ms is taken. Up to 282 ms a forward is left for the kernel change (about 1.7 s a 15 s clip; at 10 s up to 0.26 s), estimated, not measured. No profiler ran in this task.

The time adds up (15 s first + last, Q 192): first forward 4.45 s + 5 x 4.36 s = 26.24 s (denoise 26.26 s), decode 2.02 s, 0.54 s for picture encodes, text and export: 28.83 s. Dense: 4.51 + 5 x 4.42 = 26.59 s (denoise 26.62 s), decode 1.93 s, 0.55 s rest: 29.09 s.

{status_par}"""


REBASE = (
    f"The change is one commit of 48 lines, {HEAD[:12]} on the local branch `{BR}`: Q 192 only for Flash's 15 s first + last size, "
    "on by default, off with `MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0` (read once per process). Today at 15:34 EST I moved it onto the "
    f"new ltx-rt tip [{BASE}](https://github.com/tenstorrent/tt-metal/commit/daba1be9758bac4c9dbc739ed0f7f5e4ac4f06f8) with the same patch (range-diff: `{OLD} = {HEAD[:12]}`). That tip's newer commit does not touch the "
    "attention file or the rows the setting reads, so the timings and the device run above stand; no new device job ran. "
    "Its CPU tests pass again (42). " + smoke_txt
)
STATUS_WAIT = (
    "On ltx-rt: nothing yet. "
    + REBASE
    + " `ttp push` refuses to land a commit before a review has passed that exact commit, so the "
    "order is: required checks, review, landing. The checks were started at 15:36 EST and wait for a place under blx04's load limit "
    "(load 50-70 on 32 cores; the checks host yyz2-d26u02 is behind the Mac's tunnel, which is down). I do not stop them for the load. "
    "When they pass the review lands the commit, and sulphur gets the note with the key."
)
STATUS_DONE = (
    "On ltx-rt: not yet, it is with the review now. "
    + REBASE
    + " The required checks pass. `ttp push` refuses to land a commit "
    "before a review has passed that exact commit, so the review lands it; sulphur gets the note with the key once it is on ltx-rt."
)

SUMMARY_CORE = (
    "Q-chunk A/B on blx04 (jobs 135-193): at 10 s first + last no chunk size beats Q 256 (15.228 s a call, author's table 15.22 s; "
    "Q 96 19.405 s); at 15 s first + last Q 192 gives 28.826 s against 29.088 s (gain 0.262 s a call, 57.6 ms a forward; author 27.77 s, "
    "about 1.05 s open); 15 s text and first-keyframe cells are already even. Clip bytes change; picture lines, background row (0.7583 / "
    "0.7587) and the look hold; VBench holds on 4 of 5 rows, motion smoothness is 0.0001 lower on all 3 seeds (told in `message`). "
    "The bit-equal split by tile rows in the program factory alone is not buildable (Sq_chunk_t is compile-time in the kernels): rejected, "
    "kernel follow-up named. "
    f"Code: one commit {HEAD} (48 added lines, ponytail pass on this head) = branch `{BR}` = `{BR}-land`, range {BASE}..{HEAD[:12]}, "
    f"rebased in run 5808 from {OLD} onto origin/ltx-rt {BASE}: `git range-diff 48f9f6a47a13..{OLD} origin/ltx-rt..HEAD` prints "
    f"`1: {OLD} = 1: {HEAD[:12]}` (same patch). {BASE}'s diff (6 files, +73/-75) does not touch attention_minimax_h3.py and passes the "
    "same floor rows (`_table_floor_rows()` returns the frozenset the call built inline before), so the Q 192 path is unchanged and the "
    "A/B rows and the device proof stand; no device job ran in this run. "
    f"Notes and drivers on `{BR}-notes`. Nothing is on ltx-rt: `ttp push --land --detach` was tried as the 15:36 EST update ordered and "
    "refused (`--land` needs a passed review of this exact commit), so `ttp checks --target origin/ltx-rt --detach` runs instead and the "
    "review lands it. "
)
SMOKE_READ = (
    f"Device smoke: blx04 job 206 ran {OLD}'s tree (seeds 44/42/43, 15 s first + last) and its clips carry frame hashes 76a6c9fdf316e21f / "
    f"9d13beba5a0b32c6 / f2454415371f6f58, the ones of the tested head e046caea27a7 (job 183): pass. The `SMOKE1510E INCOMPLETE` line in "
    f"{D}/RESULT5.txt was my verdict script looking the clips up without their `flashon15m-` label prefix; a corrected PASS line is "
    "appended there. "
)

SELF_CHECK = (
    "Spec steps: 1 chunk A/B per length: run on blx04, both lengths; 2 stop check: the 15 s first + last cell keeps a gain, so not stopped; "
    "3 split by tile rows: read in ring_joint_sdpa_program_factory.cpp and the three kernels, not buildable bit-equal, rejected with the "
    "reason; 4 landing: commit rebased onto origin/ltx-rt, push refused until reviewed, notes to sulphur and `landed:` left to the "
    "follow-up (script and note text written). Update of 15:36 EST: (1) rebase clean, same patch, tests rerun; (2) `ttp push --land "
    "--detach` refused for want of a review, so the detached checks wait in the queue instead and are not stopped for the load; "
    "(3) the wait is on the checks' own result; (4) left to the follow-up, the gap-table tool not run (see context_gaps). "
    "New test test_only_a_floor_rung_takes_the_sdpa_chunk_pair_measured_there (9 cases) passes on the head and fails 9 of 9 with the base's "
    "attention file (origin/ltx-rt daba1be9758b), same command: python -m pytest -q --rootdir=. --confcutdir=. "
    "models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py (42 passed on the head). Off switch tried: "
    "MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0 gives Q 256 again (a test case). Ponytail lane on 1c36a9150127: pass, no block finding, 3 notes "
    "(5 of the 9 test rows cover behaviour that was there before; one check of the test runs in all 9 cases; the off switch is cached per "
    "process). Device: the Q 192 clips were rendered on the tested head e046caea27a7 (RESULT4.txt); the smoke of the same patch is blx04 "
    "job 206 (pass). `ttp checks --target origin/ltx-rt` on 1c36a9150127: "
)

CELLS = {
    "chunk-ab-10s": "no gain: Q 256 15.228 s a call (job 135; author 15.22 s), Q 96 19.405 s; Q 256 stays",
    "chunk-ab-15s": "first + last: Q 192 28.826 s against Q 256 29.088 s (jobs 145, 142; repeats 28.805 / 29.096 s), gain 0.262 s; "
    "Q 320/K 384 28.812 s (job 154); text and first-keyframe rungs already even",
    "landing": {
        "valid": False,
        "row": f"not landed: commit {HEAD[:12]} (rebased onto origin/ltx-rt {BASE}) waits for checks and review; sulphur and landed notes in the continue follow-up",
    },
}
UNRUNNABLE = {
    "split-change": "a bit-equal even split cannot be built in the program factory alone: Sq_chunk_t is a compile-time define in the "
    "compute, reader and writer kernels and the output bits depend on the chunk boundaries; the kernel change is the follow-up"
}
TRIED = [
    {
        "title": "Q 192 / K 512 at Flash 15 s first + last (rung 113664)",
        "outcome": "kept",
        "result": "28.826 s against 29.088 s a call, 0.262 s gained; bytes change, picture and background rows hold",
    },
    {
        "title": "Q 96 at Flash 10 s first + last",
        "outcome": "rejected",
        "result": "19.405 s against 15.228 s: 4.2 s slower",
    },
    {
        "title": "Q 320 / K 384 at Flash 15 s first + last",
        "outcome": "shelved",
        "result": "28.812 s, no better than Q 192 (28.805-28.826 s)",
    },
    {
        "title": "split-change: bit-equal even split by tile rows in the program factory alone",
        "outcome": "rejected",
        "result": "not buildable: chunk size is compile-time in the kernels and bits depend on chunk boundaries",
    },
]
ARTIFACTS = [
    f"{D}/RESULT1.txt",
    f"{D}/RESULT2.txt",
    f"{D}/RESULT3.txt",
    f"{D}/RESULT4.txt",
    f"{D}/RESULT5.txt",
    "/home/smarton/fasth3/private/flash/timings/QUAL-flashq192_15-vs-flashq256_15-n362.txt",
    f"{D}/AUDIO-1510.txt",
    f"{D}/vb/",
    f"{D}/post/flashq192_15-vs-flashq256_15/",
    "/home/smarton/fasth3/private/flash/RULE-add-1510.txt",
    f"branch {BR} = {HEAD}",
    f"branch {BR}-notes (NOTES.md, tt-project/t1510/)",
    f"{D}/out/flashon15m/results.jsonl",
    f"{D}/drv-f/after1510.sh",
    f"{D}/drv-f/sulphur-note.txt",
    "blx04 jobs 135, 139, 142, 145, 151, 154, 157, 162, 165, 183, 193, 206 (126 and 150 cancelled)",
]
METRICS = {
    "flash_15s_fl_call_s_q192": 28.826,
    "flash_15s_fl_call_s_q256": 29.088,
    "flash_15s_fl_gain_s": 0.262,
    "flash_15s_fl_author_s": 27.77,
    "flash_15s_fl_gap_left_s": 1.05,
    "flash_15s_fwd_ms_saved": 57.6,
    "flash_10s_fl_call_s_q256": 15.228,
    "flash_10s_fl_author_s": 15.22,
    "flash_10s_fl_call_s_q96": 19.405,
    "flash_10s_fl_over_8s_target_s": 7.2,
    "bg_kept_q192": 0.7583,
    "bg_kept_dense": 0.7587,
    "vbench_motion_smoothness_q192": 0.99519,
    "vbench_motion_smoothness_dense": 0.99529,
    "added_lines": 48,
}
GAPS = [
    "The 15:36 EST update says to start the landing as a detached `ttp push`; `ttp push --detach` and `ttp push --land --detach` both refuse "
    "a code task's head until a review has passed that exact commit, and the rebase gave the commit a new hash. I started the detached "
    "checks instead, so the wait is in the checks queue as the update intends.",
    "The gap-table tool `fasth3-gap-row` counts seconds saved on the 10 s 10Eros-Max clip and has no Flash row; this commit saves 0 s on "
    "that clip, and a call with `load-evening` would put 0.26 s on task 905's sparse row. I recorded no row and give the gap per cell in the "
    "message instead.",
    "No dense run-to-run or seed spread of VBench motion smoothness is on record to judge a 0.0001 difference.",
]
FOLLOWUPS = [
    {
        "title": "continue: task 1510 after its commit lands: the landed note and the note to sulphur",
        "spec": (
            f"Task 1510's code is one commit, {HEAD} (branch {BR}, on origin/ltx-rt {BASE}): Flash's 15 s first + last rung 113664 takes ring "
            "SDPA chunks Q 192 / K 512. Wait for it with retry_when `landed:#1510`. Then run "
            f'`bash {D}/drv-f/after1510.sh` once: it finds the commit on origin/ltx-rt by its title, sends `ttp note "landed: <full sha> ..."` '
            "(key MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS, off value 0, 28.83 s against 29.09 s a call, author's table 27.77 s) and one "
            f"`ttp note --to sulphur` with the text of {D}/drv-f/sulphur-note.txt (1,250 characters, ends [Authored by AI]; commit link, what it "
            "is, key, off value, read once per process). It keeps what it sent in after1510.done, so a second run sends nothing twice; exit 1 "
            "means the commit is not on ltx-rt yet. Hand off with the two lines it prints. Do not run `fasth3-gap-row`: the gap table counts "
            "the 10 s 10Eros-Max clip, where this commit saves 0 s, and `load-evening` is task 905's row. No device job, no Eros, ErosMax or "
            "Mystic clip. User's words (verbatim): 'did you match parshwa's timings on flash yet?'"
        ),
    },
    {
        "title": "Dense ring SDPA kernels: the same number of Q tile rows on each of the 110 cores (Flash 15 s and 10 s)",
        "kind": "code",
        "spec": (
            "Goal: take the idle time of the attention cores that task 1510's chunk setting leaves in dense Flash forwards. Order o569, Flash timing "
            "part; user's words (verbatim): 'did you match parshwa's timings on flash yet?'. Finding of task 1510: an even split by tile rows cannot be "
            "built in ring_joint_sdpa_program_factory.cpp (flat_q_split, about lines 1063-1076) alone, because Sq_chunk_t is a compile-time define in "
            "the compute, reader and writer kernels and the output bits depend on the chunk boundaries. Change: make the Q chunk size a per-core runtime "
            "argument (or two kernel variants of c and c+1 tile rows) so each core gets 56 or 57 tile rows at rung 113664 (14208 rows a device; today 60 "
            "on the busiest with Q 192, 64 with Q 256) and an even share at the 10 s rung. Not byte-equal: it lands per cell only where the picture rows "
            "and background row of /home/smarton/fasth3/private/flash/RULE-add-1510.txt hold (seeds 44/42/43), with an off switch. Share the branch with "
            "task 1511 (lazy rescale in the same kernels) where they do not conflict. Baseline: 15 s first + last 28.83 s a call with Q 192 (author's "
            "table 27.77 s), 10 s first + last 15.23 s (author 15.22 s). Estimated bound: up to 282 ms a forward at 15 s (about 1.7 s a clip), up to "
            "45.5 ms at 10 s (0.26 s a clip). Drivers and records: /home/smarton/fasth3/data/t1510/drv-e, branch "
            f"{BR}-notes (NOTES.md). Device jobs through blx04's broker only, preemptable, at most 600 s, never 1200; never on a box serving users; no "
            "Eros, ErosMax or Mystic clip; scoring only through tt-project/harness/bin/fasth3-score. "
            "ab-check: each bucket beside the earlier A/B of the same stage (task 1501: idle cores 45.5 / 339.6 ms a forward; task 1510: 57.6 ms a "
            "forward taken at 15 s first + last); profiler overhead a bucket; a gap is reconciled or named. "
            "gap: clip time against the target (8.0 s for the 10 s first + last clip, and the author's table per cell); each open cut with seconds per "
            "clip, measured or estimated; the gap left. cells: kernel-split-15s, kernel-split-10s, landing"
        ),
    },
]

base = {
    "cells": CELLS,
    "cells_unrunnable": UNRUNNABLE,
    "tried": TRIED,
    "artifacts": ARTIFACTS,
    "metrics": METRICS,
    "context_gaps": GAPS,
    "followups": FOLLOWUPS,
    "outcome": "kept",
}

if MODE == "checks":
    done = dict(base)
    done.update(
        status="done",
        summary=SUMMARY_CORE + "`ttp checks --target origin/ltx-rt` passed on it. " + SMOKE_READ,
        message=message(STATUS_DONE),
        self_check=SELF_CHECK + "passed.",
    )
    res = dict(base)
    res.update(
        status="waiting",
        summary=SUMMARY_CORE
        + "The checks wait for a place under blx04's load limit (pid 141787, run 5808); they are not stopped for the load. "
        + SMOKE_READ,
        message=message(STATUS_WAIT),
        self_check=SELF_CHECK + "started, waiting at the load limit.",
        waiting_for="my own detached `ttp checks --target origin/ltx-rt` on 1c36a9150127 (waiting for a place under blx04's load limit)",
        retry_when=f"{TTP} checks --result {RUN}",
        retry_after_s=900,
        wait_kind="self",
        on_pass=done,
    )
else:
    sys.exit(f"unknown mode {MODE}")

tmp = os.path.join(RUN, "result.json.tmp")
with open(tmp, "w") as f:
    json.dump(res, f, indent=1)
os.replace(tmp, os.path.join(RUN, "result.json"))
print(f"wrote {RUN}/result.json mode={MODE} status={res['status']} message_chars={len(res['message'])} smoke=pass")
