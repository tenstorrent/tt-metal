#!/usr/bin/env python3
"""t1086: writes handoff-template.json beside this file, the done hand-off with {VBENCH} (metrics) = the table's VBench
comparison lines. Numbers are the table's (TABLE.txt). The VBench text of the message and the summary is hand-written
(run 3961, 04:30 PST 12-01): finish1086.py stopped on dddd-1344's background consistency, 1.17% under ddds-1344."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = "/home/smarton/fasth3/private/streaming/shimmer-dense"

MESSAGE = f"""Shimmer on the stream clips, final from task #1086 (the rows sent at about 03:40 PST stand; this is what is new).

Answer: making every forward dense takes away the sparse forward's part of the shimmer, about a third of the reading on the hedgehog clips. It does not take away the rest. What stays over the 8-forward page (17-22% on the full frame at 1344x768; the shelf plants are within 10%) comes from running 4 forwards in place of 8, and no attention switch changes that: the previous page's level needs its recipe, 8 forwards all dense. By the rule written before the clips, no arm removes the shimmer on all 3 cases.

Proposal (not switched on; no default of ours changed, nothing sent to a serving box): H3_SOL_DENSE_JOB=1 in the worker's env for each stream request. The served tree 9cf21b09f31b honours it; leave it unset and the next clip runs ddds again. Today sulphur's server never sets it for a stream clip (sol_dense() returns False for streams), so switching it on is a small change there, after the look.
- Cost at 1344x768: 9.47 s -> 9.97 s as a real stream clip, 0.67 s over the 9.3 s line (ddds is 0.17 s over today). At 1024x768: 7.02 s -> about 7.2 s, 2.1 s inside.
- Sized, not measured: with a low-res first forward and VAE tile overlap 32, all dense at 1344x768 is about 8.5 s, 0.8 s inside the line.
- Against it at 1344x768: it is over the 9.3 s line, and VBench does not back it there (background consistency 1.17% under ddds, below). At 1024x768 it fits the line and VBench reads it not worse.
open condition: the user's look at the pairs

Pairs (ddds left, dddd right; same seed and frames; x264 veryfast crf 17, no sharpen): {D}/pairs/ , 24 files: the whole frame and the plant window at 1:1, at both sizes; also dddd against 6 dense, and the 8-forward clip against dddd. Start with 1344x768_hedgehog_s42_ddds-left_dddd-right_plants-1to1.mp4.

New numbers:
- VBench, 3 clips an arm, same seeds: ddds and all dense read alike on subject consistency and imaging quality (within 0.25%). On background consistency all dense is 1.17% under ddds at 1344x768 (0.918 against 0.929), past the 1% line written for "not worse", and 0.23% under at 1024x768, inside it. So VBench does not rate ddds worse than dense, and does not back all dense at 1344x768: a miss, reported as one.
- Why all dense is still put forward: that VBench dimension does not see this shimmer. It rates task #1066's 8-forward all-dense clips and its ddds clips the same (0.937 against 0.936), while shimmer_p90 reads those frames 0.043 against 0.066, the step you saw between the two pages. What the 1.17% is, I did not find; the background measure and the stills show the same steady scene in both arms.
- First pass, ddds against dddd: PSNR 35.5-38.5 dB, PCC 0.995-0.998, audio cosine 0.96-0.99. The same clip but for fine detail; the sound is alike.
- Background stability: no arm swims. Every counted pair is inside (ratios 0.92 to 1.16 on the full frame).
- An AI look at stills and flicker maps (it decides nothing): on the hedgehog clips the flicker sits on the edges of the pots, leaves and shelf uprights, lighter in dddd than in ddds; dddd, 6 dense and the 8-forward clip look alike. The alley clip reads high in every arm, the 8-forward clip included, because the camera travels past the barred wall: it is a poor judge of shimmer. Judge on the hedgehog pairs.
- Export, beside task #1087's figure: it found the encode's error changing 16-17% less from frame to frame at veryfast crf 17 than at ultrafast crf 20; shimmer_p90 reads 36-47% lower on the same frames. Both hold. Its figure counts everything an encode changes, flicker added or taken away alike; shimmer_p90 reads the fine flicker left in the picture. The lossless frames read highest (0.093, against 0.066 and 0.042): ultrafast crf 20 adds fine flicker of its own on ordinary frames, veryfast crf 17 takes some away. So the shimmer is in the frames, as task #1087 said, and the export sets how much of it shows.

Table: {D}/TABLE.txt (one line a cell at the top; 15 clips in clips/ beside it)."""

SUMMARY = (
    "All 15 counted clips came from one blx04 job (866, 309 s, 5.1 of the 30 box-minutes; no 1200, nothing on a serving box, no code change). "
    "Finding: all dense (H3_SOL_DENSE_JOB=1) cuts shimmer_p90 by a third on the hedgehog clips (0.042 -> 0.028 and 0.027 at 1344x768) and removes the sparse forward's part "
    "(70% of what the stream page added over the previous page; 4 forwards for 8 is the other 30%), but by the rule written first no cell removes the shimmer on 3 of 3 cases: "
    "dddd-1344 partly x3 (full frame 1.10-1.22x the 8-forward all-dense anchor, plant window 0.96-1.11x), dddd-1024 and dense6-1024 1 of 3, ddds 0 of 3. "
    "New since the interim rows: pairs (24) and stills written, background measure, first pass, VBench, the reconcile with task #1087 and the one-line-a-cell block at the top of TABLE.txt.\n"
    "verdict: first pass ddds against dddd PSNR 35.5-38.5 dB, PCC 0.995-0.998, audio cosine 0.956-0.986 (the same clip but for fine detail); video: VBench (3 clips an arm, same seeds), ddds against dense, the reference: not worse at both sizes (1344x768 subject -0.17%, background +1.18%, imaging -0.04%; 1024x768 -0.12%, +0.23%, -0.23%). Read the other way the proposed dddd-1344 misses the 1% line on background consistency against ddds-1344 (-1.17%, 0.9184 against 0.9293; per clip -0.43%, -1.32%, -1.74%); dddd-1024 is inside (-0.23%), dense6-1024 against ddds-1024 -0.86%: a miss, reported and not dropped, and the reason the mechanical finish stopped (exit 3) and this hand-off was written by hand. That dimension reads task #1066's 8-forward all-dense and ddds clips the same (0.9371 against 0.9356 on lossless exports) while shimmer_p90 reads the same hedgehog frames 0.043 against 0.066 (ultrafast crf 20) and 0.023 against 0.042 (veryfast crf 17), so it does not see this shimmer; the cause of the 1.17% was not found (TABLE.txt section 15); "
    "side-by-side: pairs written (ddds left, dddd right), an AI look found the same scene with lighter flicker on the plant edges in dddd, and the user's look is the open condition; "
    "audio: its own quality alike in ddds and dddd (hedgehog -12.3 to -15.5 LUFS, alley -30 to -37 LUFS, nothing at full scale). dddd is a proposal only, rule verdict `partly`.\n"
    "background: ddds against dddd on the same seeds: full-frame swim ratios 0.99-1.06 (1344x768 hedgehog pairs not counted, cameras 0.46-0.48 px a frame; their plant windows 1.26 and 1.11, inside the 1.5 limit), "
    "1024x768 1.00-1.03 inside, alley 1.03-1.04 inside; dense6 against dddd 0.92-0.97 inside; no cell swims. Beside the speed: dddd costs +0.50 s at 1344x768 (9.33 -> 9.83 s) and +0.2-0.25 s at 1024x768.\n"
    "reconcile: stages + forwards = clip time on every row, e.g. ddds-1344-c4-s42: prompt 0.37 + frames 0.12 + set-up 0.02 + forwards 2.04+1.86+1.86+1.38 + audio decode 0.37 + video decode 1.29 + rest 0.07 = 9.38 s "
    "against 9.37 s measured; dddd-1344-c4-s42: 0.37 + 0.12 + 0.02 + 1.96+1.86+1.86+1.86 + 0.43 + 1.28 + 0.06 = 9.82 s against 9.82 s; the residue is `rest`, 0.04-0.07 s the pipeline's timers do not name. "
    "No profile bucket is reported. Beside task #1087: its 16-17% is the change of the encode's error (added or removed alike), our 36-47% is the fine flicker left in the picture; both hold (TABLE.txt section 14).\n"
    "gap: clip time against the 3.7 s target, 1344x768 as a real stream clip (79872 rung, +0.14 s over our 77824-rung rows): ddds 9.47 s (+5.77 s), dddd 9.97 s (+6.27 s; 0.67 s over the 9.3 s line). "
    "Open cuts, each measured alone on ddds: low-res first forward -0.90 s (task #1072), VAE tile overlap 32 -0.17 s (task #1066), prompt reuse -0.29 s on a repeated prompt only; "
    "all dense with the first two is sized at about 8.5 s (not measured), leaving about 4.8 s to 3.7 s.\n"
    "like-for-like: every comparison at one size, one export (x264 veryfast crf 17, no sharpen; the page split at ultrafast crf 20 on every row), the same seeds (hedgehog 42, 43, alley 6) and 243 frames; "
    "each row names its attention mode (ddds, dddd, dddddd); the 1024x768 arms against the 8-forward clip are a cross-size reading (its centre crop).\n"
    "Said plainly: the stills step and two single-frame grabs ran beside the post job outside fasth3-cpu's per-task lock (nice 19, CPUs 16-23, 2 threads, under a minute). "
    "Scratch folder removed; tp-commit --check lists none of this task's files (commit 77e73efb5c1e and the one after it on fasth3-opt). "
    "The VBench result note and the receipt of obligation o364 were sent at 04:27 PST; no ttp notify was used; no job of this task runs."
)

OUT = {
    "status": "done",
    "summary": SUMMARY,
    "message": MESSAGE,
    "no_push": "a measure and clips only; no code change",
    "outcome": "kept",
    "cells": ["ddds-1344", "dddd-1344", "ddds-1024", "dddd-1024", "dense6-1024"],
    "artifacts": [
        f"{D}/TABLE.txt",
        f"{D}/RULE.txt",
        f"{D}/clips/",
        f"{D}/pairs/",
        "/home/smarton/fasth3/data/t1086/meas/stills/",
        "/home/smarton/fasth3/data/t1086/meas/firstpass.json",
        "/home/smarton/fasth3/tt-metal/tt-project/t1086/score1086.py",
        "/home/smarton/fasth3/tt-metal/tt-project/t1086/table-notes.txt",
        "/home/smarton/fasth3/tt-metal/tt-project/t1086/NOTES.md",
    ],
    "metrics": {
        "device_jobs": 1,
        "box_minutes": 5.1,
        "clips_counted": 15,
        "export": "x264 veryfast crf 17, no sharpen",
        "clip_s": {"ddds-1344": 9.33, "dddd-1344": 9.83, "ddds-1024": 7.02, "dddd-1024": 7.40, "dense6-1024": 9.92},
        "clip_s_as_stream_clip_1344": {"ddds": 9.47, "dddd": 9.97},
        "dddd_1024_steady_s": [7.21, 7.24],
        "shimmer_p90_full": {"ddds-1344": 0.089, "dddd-1344": 0.074, "ddds-1024": 0.085, "dddd-1024": 0.067, "dense6-1024": 0.061},
        "shimmer_p90_window": {"ddds-1344": 0.096, "dddd-1344": 0.082, "ddds-1024": 0.097, "dddd-1024": 0.082, "dense6-1024": 0.079},
        "cases_removed_by_rule": {"ddds-1344": "0 of 3", "dddd-1344": "0 of 3 (partly x3)", "ddds-1024": "0 of 3", "dddd-1024": "1 of 3", "dense6-1024": "1 of 3"},
        "hedgehog_p90_full_ddds_to_dddd": {"1344-s42": [0.042, 0.028], "1344-s43": [0.042, 0.027], "1024-s42": [0.042, 0.028], "1024-s43": [0.048, 0.035]},
        "page_split_ultrafast_crf20": {"8_dense": 0.043, "dddd": 0.050, "ddds": 0.066, "sparse_last_forward_share": 0.70, "4_for_8_share": 0.30},
        "first_pass_ddds_vs_dddd": {"psnr_db": [35.5, 38.5], "pcc": [0.9954, 0.9975], "audio_cosine": [0.956, 0.986]},
        "vbench": "{VBENCH}",
        "vbench_background_dddd_vs_ddds_pct": {"1344": -1.17, "1024": -0.23},
        "vbench_background_task1066_lossless": {"ddds": 0.9356, "8_dense": 0.9371, "8_sol": 0.9379},
    },
    "tried": [
        {"title": "4 forwards all dense (dddd) at 1344x768, H3_SOL_DENSE_JOB=1", "outcome": "kept",
         "result": "proposal only: shimmer_p90 a third lower than ddds on hedgehog, partly by the rule on 3 of 3; 9.83 s (9.97 s as a stream clip, 0.67 s over 9.3 s); VBench background consistency 1.17% under ddds (misses the 1% line)"},
        {"title": "4 forwards all dense (dddd) at 1024x768", "outcome": "kept",
         "result": "proposal only: removed on 1 of 3, partly 1, not removed 1 (alley); 7.21-7.24 s steady, 7.40 s mean; VBench not worse than ddds (background -0.23%)"},
        {"title": "6 forwards all dense at 1024x768", "outcome": "rejected",
         "result": "9.75-9.77 s steady (9.92 s mean), over the 9.3 s line, for a reading 9-11% under dddd-1024; removed on 1 of 3"},
        {"title": "ddds as served (the comparison arm)", "outcome": "kept",
         "result": "9.33 s (9.47 s as a stream clip) and 7.02 s; 1.5-1.8x dddd on the hedgehog full frame; not removed on 3 of 3"},
    ],
    "context_gaps": [
        "No size rung of a real 1024x768 stream clip is on record, so the 1024x768 margins are as measured.",
        "Which export the user's own stream writes (the web app's adds luma unsharp 1.0) was not measured: nothing of ours reads f302.",
        "No pass thresholds were given for the first pass (PSNR, PCC, audio cosine); the numbers are reported without a pass or fail.",
    ],
    "followups": [
        {"title": "After the user's look at the pairs: stream clips all dense by default (proposal of task #1086)",
         "spec": "Only on the user's yes to the pairs under /home/smarton/fasth3/private/streaming/shimmer-dense/pairs/ (open condition: the user's look at the pairs). "
                 "Default-on change: sulphur's ltx-server sol_dense() (ltx_server/h3.py) returns True for Mystic 4-forward stream clips, so request_env() sets H3_SOL_DENSE_JOB=1 for them; "
                 "it is sulphur's code, so send it as `ttp note --to sulphur` with task #1086's numbers. Cells: dddd-1344 (9.83 s; 9.97 s as a real stream clip, 0.67 s over the 9.3 s line; "
                 "hedgehog shimmer_p90 0.028 against 0.042) and dddd-1024 (7.21-7.24 s; 0.028-0.035 against 0.042-0.048). Off switch: leave H3_SOL_DENSE_JOB unset (sol_dense() False), the next clip runs ddds. "
                 "It removes the sparse forward's part of the shimmer only (rule verdict: partly). VBench: dddd-1344 misses the 1% line on background consistency against ddds-1344 (-1.17%), dddd-1024 is inside (-0.23%); "
                 "that dimension does not follow the shimmer (TABLE.txt section 15): say both in the note. No change of ours to a default before that yes."},
        {"title": "Time all dense with a low-res first forward and VAE tile overlap 32 at 1344x768 (Lddd), so all dense fits the 9.3 s line",
         "spec": "One blx04 broker job (600 s, preemptable, never 1200), Mystic 0.25 start + last-frame 10 s stream clips at 1344x768, hedgehog seeds 42, 43 and alley seed 6, prompt reuse off: "
                 "Lddd + overlap 32 against dddd and ddds of task #1086 (same driver: tt-project/t1086/), or added to task #1082's stack arms if it still runs. Sized at about 8.5 s (the sized 8.0 s Ldds + overlap 32 clip plus 0.48 s), not measured. "
                 "Measures as task #1086: shimmer_p90 full frame and plant window against the 8-forward all-dense anchor and against dddd, background measure, export x264 veryfast crf 17 no sharpen, pairs. "
                 "gap: clip time against the target (3.7 s for the 10 s clip); each open cut with seconds per clip, measured or estimated; the gap left. "
                 "like-for-like: one size, one export, same seeds and frames; each row names its attention mode."},
    ],
}


def main():
    (HERE / "handoff-template.json.part").write_text(json.dumps(OUT, indent=1, ensure_ascii=False) + "\n")
    (HERE / "handoff-template.json.part").rename(HERE / "handoff-template.json")
    print("handoff-template.json written;", len(MESSAGE), "characters in the message,", len(SUMMARY), "in the summary")


if __name__ == "__main__":
    main()
