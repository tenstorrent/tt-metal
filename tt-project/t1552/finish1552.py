#!/usr/bin/env python3
"""Task 1552: check the landing and write the hand-off.

Usage: finish1552.py <result.json to write>
Reads land.shas ("<square sha> <15 s sha>") beside this file, checks both
commits are on origin/ltx-rt and that the landing script noted them, fills
the two hashes into message.md and writes result.json. Exit 1 with a line
(and nothing written) when a check does not hold.
"""
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
LAND = "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1552-land"
PAGE = "/home/smarton/fasth3/private/erosmax-colour/t1552/README.md"
COMMIT = "https://github.com/tenstorrent/tt-metal/commit/"
T1552 = "[task #1552](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1552)"
T1520 = "[task #1520](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1520)"
SUBJECTS = (
    "minimax_h3: ErosMax's colour trims cover the 4, 8, 10 and 15 s 768x768 two-pass start-picture clips",
    "minimax_h3: ErosMax's colour trims cover the 15 s 1344x768 two-pass start-picture clip",
)

SLOP_LEFT = (
    "De-slop scan of the task branch (ttp slop --diff 84df873aec96..HEAD), after the hand-off check's send-back: "
    "fixed: the 9 duplicate-named helpers in the drivers under tt-project/t1552/ have names of their own, and the "
    "17 comment lines that named a host, a task id or an incident now state the rule; the rescan counts 0 of "
    "both. Left, with the reason: magic +274 and magic timing +9 are the frames, sizes, seeds, bands and the "
    "600 s job limit of the measured shapes, written where each measure uses them in one-off measurement and "
    "device-job drivers; long functions +4 (longest 361 lines) and globals +1 are in drive_t1552.py, the as-run "
    "driver of job 290, kept as it ran so the job's record matches its script. None of it reaches ltx-rt "
    "(no_push: the branch holds only notes and drivers); the landed 11-line diff scanned clean."
)


def stop(why):
    print("finish1552: " + why)
    sys.exit(1)


def land_git(*args):
    return subprocess.run(["git", "-C", LAND, *args], capture_output=True, text=True)


def main():
    out = pathlib.Path(sys.argv[1])
    for name in ("land.shas", "land1552.done", "land.noted-sq", "land.noted-15", "land.sulphur-sq", "land.sulphur-15"):
        if not (HERE / name).exists():
            stop(name + " is missing: the landing script has not finished")
    shas = (HERE / "land.shas").read_text().split()
    if len(shas) != 2 or any(len(s) != 40 for s in shas):
        stop("land.shas does not hold two full hashes")
    for sha, subject in zip(shas, SUBJECTS):
        if land_git("merge-base", "--is-ancestor", sha, "origin/ltx-rt").returncode != 0:
            stop(sha + " is not on origin/ltx-rt")
        if land_git("log", "-1", "--format=%s", sha).stdout.strip() != subject:
            stop(sha + " does not carry the expected subject")
    if "LANDING-LINES" in pathlib.Path(PAGE).read_text():
        stop("the page's landing lines are not filled")
    sq, l15 = shas
    lsq = "[%s](%s%s)" % (sq, COMMIT, sq)
    l15l = "[%s](%s%s)" % (l15, COMMIT, l15)
    message = (HERE / "message.md").read_text().replace("@SQ@", sq).replace("@L15@", l15)
    if "@SQ@" in message or "@L15@" in message:
        stop("message.md still holds a placeholder")

    stop_rows = (
        "limit: largest over smallest of the three seeds above 1.041 (still-showing blocks, trims on). "
        "15 s 1344x768: frame 120 1.027 ok, last frame 1.311 FAIL (1.064 1.055 1.383). "
        "15 s 768x768: frame 120 1.078 FAIL (1.021 0.973 1.048), last 1.116 FAIL. "
        "768x1344: 4 s last 1.961 FAIL, 5 s frame 24 1.068 FAIL, 6 s frame 120 1.244 FAIL, 8 s frame 24 1.079 FAIL."
    )
    result = {
        "status": "done",
        "outcome": "landed",
        "summary": (
            "ErosMax's colour trims now also cover 768x768 at 4, 8, 10 and 15 s (commit %s is on origin/ltx-rt) "
            "and 15 s 1344x768 (commit %s is on origin/ltx-rt): list entries only, off switch "
            "MINIMAX_H3_CHROMA_RAMP_TRIM=0, landed under the user's standing rule (message id 3135) because both "
            "miss line 1 on some frames. On the blocks that still show the start picture the trimmed clip is nearer "
            "1.00 than its same-noise twin on all 15 pairs (square on 0.991-1.049 against off 1.047-1.101 at frames "
            "0, 8, 24), with luma byte-equal; one blx04 job (290) on the landing code gave ten clips byte-equal to "
            "task 1520's. Line 1 misses: 15 s 1344x768 seed 44 last frame 1.081 (off 1.164), and every square pair "
            "at frame 24 or later (on 0.905-1.094, off 0.954-1.158). The gain by frame, the 15 s rise fix and the "
            "portrait fade are not built: step 3's stop check fails for every shape (seeds differ by 1.068 to 1.961 "
            "against a limit of 1.041), the rise follows content rather than frame number, and portrait stays "
            "without a trim. A note per commit is queued for sulphur; the page is %s." % (lsq, l15l, PAGE)
        ),
        "message": message,
        "no_push": (
            "the code reached origin/ltx-rt through this task's own ttp push from the land branch "
            "ttp/t1552-erosmax-colour-land: %s (square) and %s (15 s 1344x768); the task branch holds only notes "
            "and drivers" % (sq, l15)
        ),
        "cells": {
            "square-asis": (
                "landed: commit %s is on origin/ltx-rt; 768x768 at 4, 8, 10 and 15 s listed. Still-showing blocks, "
                "frames 0/8/24, 12 pairs: on 0.991-1.049, off 1.047-1.101, on nearer 1.00 on every pair and frame, "
                "none under 0.98. Line 1 (whole frame) misses on every pair at frame 24 or later: on 0.905-1.094, "
                "off 0.954-1.158; rows per seed and frame in the message" % sq
            ),
            "15s-asis": (
                "landed: commit %s is on origin/ltx-rt; 15 s 1344x768 listed. Still-showing blocks, frames "
                "0/8/24/120/last: s42 on 1.000 1.006 1.005 1.036 1.064 | off 1.050 1.083 1.082 1.116 1.145; s43 on "
                "1.000 1.004 1.011 1.019 1.055 | off 1.052 1.094 1.101 1.110 1.150; s44 on 1.000 1.003 0.993 1.009 "
                "1.383 | off 1.051 1.079 1.068 1.086 1.489. Line 1: s42 and s43 pass (0.984-1.013), s44 misses at "
                "the last frame, 1.081 (off 1.164)" % l15
            ),
            "gain-by-frame": (
                "measured on task 1520's clips, no commit: the stop check fails for every shape, so no gain by "
                "frame is built. " + stop_rows
            ),
            "15s-rise": (
                "not built, no commit (step 3's stop check): at the last frame the seeds differ by 1.311 "
                "(1344x768) and 1.116 (768x768), at frame 120 by 1.078 (768x768). The rise is smooth, absent at "
                "8 s (0.996-1.010) and starts near frame 48 on seed 42 and near frame 160 on seed 43, so it follows "
                "content, not frame number; a fix of the cause is not smaller than the gain. Proposal with pairs in "
                "the message"
            ),
            "portrait-fade": (
                "not built, no commit (step 3's stop check): 768x1344 seeds differ by 1.068 (5 s, frame 24), 1.244 "
                "(6 s, frame 120), 1.079 (8 s, frame 24) and 1.961 (4 s, last frame); a fade that holds frames 0, 8 "
                "and 24 exists only at 4 s. Portrait stays without a trim; pairs named in the message"
            ),
        },
        "tried": [
            {
                "title": "trims as they are on 768x768 at 4, 8, 10 and 15 s",
                "outcome": "kept",
                "result": "still blocks on 0.991-1.049 against off 1.047-1.101; landed " + sq,
            },
            {
                "title": "trims as they are on 15 s 1344x768",
                "outcome": "kept",
                "result": "still blocks on 1.000-1.064 (seed 44 last 1.383) against off 1.050-1.150 (1.489); landed "
                + l15,
            },
            {
                "title": "one gain by frame for the 15 s rise (1344x768 and 768x768)",
                "outcome": "rejected",
                "result": "seeds differ by 1.311 and 1.116 at the last frame, limit 1.041; nothing built",
            },
            {
                "title": "a fade for portrait 768x1344",
                "outcome": "rejected",
                "result": "seeds differ by 1.068 to 1.961 at 4, 5, 6 and 8 s, limit 1.041; nothing built",
            },
        ],
        "metrics": {
            "cells_landed": 2,
            "cells_not_built": 3,
            "pairs_read": 15,
            "lines_changed": 11,
            "device_jobs": 1,
            "line1_pairs_passing": 2,
            "line1_pairs_missing": 13,
        },
        "artifacts": [
            COMMIT + sq,
            COMMIT + l15,
            PAGE,
            "/home/smarton/fasth3/private/erosmax-colour/t1552/CURVES.txt",
            "/home/smarton/fasth3/private/erosmax-colour/t1552/head/STILL.txt",
            "tt-project/t1552/message.md",
            "tt-project/t1552/land.checks",
            "tt-project/t1552/land.push",
        ],
        "self_check": (
            "Ticked: both commits are ancestors of origin/ltx-rt and carry the expected subjects (checked by "
            "finish1552.py); each has its 'landed:' note and a note to sulphur (queued in the outbox as b13ded191b94a049 and 1247200e153429c9 behind the 10-an-hour limit) with the shapes and the off "
            "switch; the page's landing lines are filled; the message's rows were compared with the page, and the "
            "count '11 of 33' was recounted by hand. One device job, 290: device-lint, the blx04 broker, "
            "preemptable, 600 s, one model load, submitted and finished before the 20:12 EST hold on blx04 device "
            "jobs; none after it; no 1200; no speed measurement; no old Eros clip. Its ten clips are byte-equal to "
            "task 1520's, and luma is byte-equal on all 15 pairs (task 1520's CONTROL.txt). The job rendered tree "
            "73465035f199; the landed commits differ from it only in the test file's loop and in three ltx-rt "
            "commits that touch nothing under models/tt_dit/pipelines/minimax_h3. New test coverage: the existing "
            "test test_chroma_ramp_trim_is_only_for_the_listed_two_pass_start_picture_job got one loop over the "
            "listed lengths; command: python -m pytest -q "
            "models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py::"
            "test_chroma_ramp_trim_is_only_for_the_listed_two_pass_start_picture_job; on the base commit "
            "891bd27dc747 (the head's test against the base policy.py) it fails: '1 failed in 0.56s', "
            "AssertionError, policy.chroma_ramp_trim(..., 'image', 107, 1344, 768, ...) is False; on the head it "
            "passes. ttp checks --target origin/ltx-rt passed on the land head (4 checks; ltx-unit-tests.sh has "
            "one failure that is the same on the base, test_ltx_encoder_trace_control.py::EncoderTraceTests::"
            "test_pipeline_captures_encoder_after_dit_and_gemma, LTX code this task does not touch). Ponytail "
            "lane: pass, no findings, on the diff before the rebase (same patch-id 1042b2081f4c as the landed "
            "diff); it did not check the measured chroma numbers and read the test rather than ran it. ttp slop on "
            "the diff: nothing counted. Not checked on a device: 15 s and square clips on the exact landed hashes "
            "after the rebase (the rebase brought in only the three unrelated commits). tp-commit --check and the "
            "notes paths check were run before this file was written. " + SLOP_LEFT
        ),
        "slop_left": SLOP_LEFT,
        "context_gaps": [],
        "followups": [],
    }
    out.write_text(json.dumps(result, indent=1) + "\n")
    print("finish1552: wrote %s (%d chars of message)" % (out, len(message)))


if __name__ == "__main__":
    main()
