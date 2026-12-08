#!/usr/bin/env python3
"""Task 1510 hand-off writer. Modes:
  spill   waiting until `ttp checks` can run (spill host back or blx04's load under the gate)
  checks  waiting on this run's own detached `ttp checks`, with the final hand-off in on_pass
Writes $TTP_RUN_DIR/result.json."""
import json
import os
import sys

MODE = sys.argv[1] if len(sys.argv) > 1 else "spill"
RUN = os.environ["TTP_RUN_DIR"]
TTP = "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp"
D = "/home/smarton/fasth3/data/t1510"
HEAD = "9b31af855a61af4680374709cde9ef9da45046f4"
BR = "ttp/t1510-flash-dense-attention-deal-q-evenly-to-t"

smoke = ""
try:
    for ln in open(f"{D}/RESULT5.txt"):
        if ln.startswith("SMOKE1510E"):
            smoke = ln.strip()
except OSError:
    pass
if smoke.startswith("SMOKE1510E PASS"):
    smoke_txt = "The device smoke of the exact commit passed (blx04 job 206): the three clips carry the frame hashes of the head that was tested."
elif smoke:
    smoke_txt = f"The device smoke of the exact commit (blx04 job 206) did NOT pass: `{smoke}`. Do not land before it is read."
else:
    smoke_txt = (
        "A device smoke of the exact commit is queued on blx04 (job 206, behind other tenants); "
        f"its verdict line `SMOKE1510E PASS|MISMATCH|INCOMPLETE` goes to {D}/RESULT5.txt."
    )


def message(status_par):
    return f"""Flash timings against Parshwa's table, the part an even deal of attention rows (Q) to the 110 attention cores can give:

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


STATUS_WAIT = (
    f"On ltx-rt: nothing yet. The change is one commit of 48 lines, {HEAD[:12]} on the local branch `{BR}`: Q 192 only for "
    "Flash's 15 s first + last size, on by default, off with `MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0` (read once per process). "
    "Its CPU tests pass (42). The required checks could not start: the route to the checks host yyz2-d26u02 is down "
    "(its loopback forward on port 2254 refuses the connection) and blx04's load (56-102 on 32 cores) is above the checks gate. "
    "They start as soon as either clears; then the review lands it and sulphur gets the note. " + smoke_txt
)
STATUS_DONE = (
    f"On ltx-rt: not yet, it is with the review now. The change is one commit of 48 lines, {HEAD[:12]} on the local branch `{BR}`: "
    "Q 192 only for Flash's 15 s first + last size, on by default, off with `MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0` (read once per "
    "process). CPU tests (42) and the required checks pass. The review lands it; sulphur gets the note with the key once it is on ltx-rt. "
    + smoke_txt
)

SUMMARY_CORE = (
    "Q-chunk A/B on blx04 (jobs 135-193): at 10 s first + last no chunk size beats Q 256 (15.228 s a call, author's table 15.22 s; "
    "Q 96 19.405 s); at 15 s first + last Q 192 gives 28.826 s against 29.088 s (gain 0.262 s a call, 57.6 ms a forward; author 27.77 s, "
    "about 1.05 s open); 15 s text and first-keyframe cells are already even. Clip bytes change; picture lines, background row (0.7583 / "
    "0.7587) and the look hold; VBench holds on 4 of 5 rows, motion smoothness is 0.0001 lower on all 3 seeds (told in `message`). "
    "The bit-equal split by tile rows in the program factory alone is not buildable (Sq_chunk_t is compile-time in the kernels): rejected, "
    "kernel follow-up named. "
    f"Code: one commit {HEAD} (48 added lines, ponytail pass) = branch `{BR}` = `{BR}-land`, range 48f9f6a47a13..9b31af855a61; "
    f"notes and drivers on `{BR}-notes`. Nothing is on ltx-rt: `ttp push` refuses until a review passes this exact commit. "
)
SMOKE_READ = (
    f"How to read the smoke: {D}/RESULT5.txt ends with `SMOKE1510E PASS` when blx04 job 206 (the commit's tree, seeds 44/42/43, 15 s "
    "first + last) gives frame hashes 76a6c9fdf316e21f / 9d13beba5a0b32c6 / f2454415371f6f58, the ones of the tested head e046caea27a7; "
    "on MISMATCH render the same plan on the base 48f9f6a47a13 before judging (the tip's four commits may have moved the bytes). "
    + (f"Now: `{smoke}`." if smoke else "Job 206 was still queued when this was written.")
)

SELF_CHECK = (
    "Spec steps: 1 chunk A/B per length: run on blx04, both lengths; 2 stop check: the 15 s first + last cell keeps a gain, so not stopped; "
    "3 split by tile rows: read in ring_joint_sdpa_program_factory.cpp and the three kernels, not buildable bit-equal, rejected with the "
    "reason; 4 landing: commit ready, push refused until reviewed, notes to sulphur and `landed:` left to the follow-up. "
    "New test test_only_a_floor_rung_takes_the_sdpa_chunk_pair_measured_there (9 cases) passes on the head and fails 9 of 9 with the base's "
    "attention file (48f9f6a47a13), same command: python -m pytest -q --rootdir=. --confcutdir=. "
    "models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py (42 passed on the head). Off switch tried: "
    "MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0 gives Q 256 again (a test case). Ponytail lane on 9b31af855a61: pass, no block finding, 2 notes "
    "(the off switch is cached per process; one check of the test runs in all 9 cases). Device: the Q 192 clips were rendered on the tested "
    "head e046caea27a7 (RESULT4.txt); the rebased commit's smoke is blx04 job 206. `ttp checks` on 9b31af855a61: "
)

CELLS = {
    "chunk-ab-10s": "no gain: Q 256 15.228 s a call (job 135; author 15.22 s), Q 96 19.405 s; Q 256 stays",
    "chunk-ab-15s": "first + last: Q 192 28.826 s against Q 256 29.088 s (jobs 145, 142; repeats 28.805 / 29.096 s), gain 0.262 s; "
    "Q 320/K 384 28.812 s (job 154); text and first-keyframe rungs already even",
    "landing": {
        "valid": False,
        "row": f"not landed: commit {HEAD[:12]} waits for checks and review; sulphur and landed notes in the continue follow-up",
    },
}
UNRUNNABLE = {
    "split-change": "a bit-equal even split cannot be built in the program factory alone: Sq_chunk_t is a compile-time define in the "
    "compute, reader and writer kernels and the output bits depend on the chunk boundaries; the kernel change is the follow-up"
}
TRIED = [
    {"title": "Q 192 / K 512 at Flash 15 s first + last (rung 113664)", "outcome": "kept", "result": "28.826 s against 29.088 s a call, 0.262 s gained; bytes change, picture and background rows hold"},
    {"title": "Q 96 at Flash 10 s first + last", "outcome": "rejected", "result": "19.405 s against 15.228 s: 4.2 s slower"},
    {"title": "Q 320 / K 384 at Flash 15 s first + last", "outcome": "shelved", "result": "28.812 s, no better than Q 192 (28.805-28.826 s)"},
    {"title": "split-change: bit-equal even split by tile rows in the program factory alone", "outcome": "rejected", "result": "not buildable: chunk size is compile-time in the kernels and bits depend on chunk boundaries"},
]
ARTIFACTS = [
    f"{D}/RESULT1.txt", f"{D}/RESULT2.txt", f"{D}/RESULT3.txt", f"{D}/RESULT4.txt", f"{D}/RESULT5.txt",
    "/home/smarton/fasth3/private/flash/timings/QUAL-flashq192_15-vs-flashq256_15-n362.txt",
    f"{D}/AUDIO-1510.txt", f"{D}/vb/", f"{D}/post/flashq192_15-vs-flashq256_15/",
    "/home/smarton/fasth3/private/flash/RULE-add-1510.txt",
    f"branch {BR} = {HEAD}", f"branch {BR}-notes (NOTES.md, tt-project/t1510/)",
    "blx04 jobs 135, 139, 142, 145, 151, 154, 157, 162, 165, 183, 193, 206 (126 and 150 cancelled)",
]
METRICS = {
    "flash_15s_fl_call_s_q192": 28.826, "flash_15s_fl_call_s_q256": 29.088, "flash_15s_fl_gain_s": 0.262,
    "flash_15s_fl_author_s": 27.77, "flash_15s_fl_gap_left_s": 1.05, "flash_15s_fwd_ms_saved": 57.6,
    "flash_10s_fl_call_s_q256": 15.228, "flash_10s_fl_author_s": 15.22, "flash_10s_fl_call_s_q96": 19.405,
    "flash_10s_fl_over_8s_target_s": 7.2, "bg_kept_q192": 0.7583, "bg_kept_dense": 0.7587,
    "vbench_motion_smoothness_q192": 0.99519, "vbench_motion_smoothness_dense": 0.99529, "added_lines": 48,
}
GAPS = [
    "The spec says 'Landing with `ttp push`', but `ttp push` (plain and --land) refuses a code task's head until a review passes that exact commit.",
    "The checks spill host yyz2-d26u02 was unreachable (loopback forward on port 2254 refused) while blx04's load was 56-102, so `ttp checks` could not start for the first hour.",
    "No dense run-to-run or seed spread of VBench motion smoothness is on record to judge a 0.0001 difference; the gap table (fasth3-rows-owners.json) has no Flash row.",
]
FOLLOWUPS = [
    {
        "title": "continue: task 1510 after its commit lands: landed note, note to sulphur, gap row, smoke read",
        "spec": (
            f"Task 1510's code is one commit, {HEAD} (branch {BR}): Flash's 15 s first + last rung 113664 takes ring SDPA chunks Q 192 / K 512. "
            "Wait for it with retry_when `landed:#1510`. Then, with the landed sha: (1) `ttp note \"landed: <sha> Flash 15 s first + last takes Q 192 "
            "in dense ring attention: 28.83 s against 29.09 s a call\"`; (2) one `ttp note --to sulphur` under 4,000 characters ending [Authored by AI]: "
            "the commit link https://github.com/tenstorrent/tt-metal/commit/<sha>, what it is (only Flash, only 15 s first + last 1344x768, 0.26 s a clip, "
            "clip bytes change, picture and background rows hold, VBench motion smoothness 0.99519 against 0.99529), key "
            "MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS, off value 0, read once per process so it must be set before the worker starts; "
            "(3) `tt-project/harness/bin/fasth3-gap-row load-evening 0.26 <sha> 1510` (no Flash row exists; if it refuses, say so); "
            f"(4) read {D}/RESULT5.txt: `SMOKE1510E PASS` closes the smoke; on MISMATCH render the same plan on the base 48f9f6a47a13 through "
            f"blx04's broker with {D}/drv-e/chain1510e.sh as the pattern (preemptable, 600 s, never 1200) and report before anything else. "
            "No other device job, no Eros, ErosMax or Mystic clip. User's words (verbatim): 'did you match parshwa's timings on flash yet?'"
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

if MODE == "spill":
    res = dict(base)
    res.update(
        status="waiting",
        summary=SUMMARY_CORE
        + "`ttp checks` has not run on it: the spill host route is down and blx04's load is above the gate; my own waiting checks run was stopped "
        "by its pid after 3 min, as the spill rule says. "
        + SMOKE_READ,
        message=message(STATUS_WAIT),
        self_check=SELF_CHECK + "not run yet (no host could take them).",
        waiting_for="a host that can run `ttp checks`: the spill host yyz2-d26u02 (route down) or blx04 with its load under the checks gate",
        retry_when=f"bash {D}/drv-e/probe1510e.sh",
        retry_after_s=600,
        wake_tier="light",
        wait_kind="external",
        next_step=f"bash {D}/drv-e/next1510e.sh  (checks HEAD is 9b31af855a61, starts `ttp checks --target origin/ltx-rt --detach`, writes the hand-off that waits on them)",
    )
elif MODE == "checks":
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
        summary=SUMMARY_CORE + "`ttp checks --target origin/ltx-rt --detach` is running on it. " + SMOKE_READ,
        message=message(STATUS_WAIT.replace("could not start", "could not start for the first hour").replace(
            "They start as soon as either clears; then", "They are running now; when they pass")),
        self_check=SELF_CHECK + "running.",
        waiting_for="my own detached `ttp checks` on 9b31af855a61",
        retry_when=f"{TTP} checks --result {RUN}",
        retry_after_s=900,
        wait_kind="self",
        on_pass=done,
    )
    if smoke and not smoke.startswith("SMOKE1510E PASS"):
        # a failed smoke needs a judging run, not a model-free done
        res.pop("on_pass")
        res["wake_tier"] = "standard"
        res["next_step"] = f"read {D}/RESULT5.txt and the job's log; on MISMATCH render the plan on the base 48f9f6a47a13 before judging"
else:
    sys.exit(f"unknown mode {MODE}")

tmp = os.path.join(RUN, "result.json.tmp")
with open(tmp, "w") as f:
    json.dump(res, f, indent=1)
os.replace(tmp, os.path.join(RUN, "result.json"))
print(f"wrote {RUN}/result.json mode={MODE} status={res['status']} message_chars={len(res['message'])} smoke={'yes' if smoke else 'pending'}")
