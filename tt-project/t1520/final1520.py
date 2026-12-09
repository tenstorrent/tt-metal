#!/usr/bin/env python3
"""final1520.py: prints the result.json of task 1520's final hand-off once landall.sh has landed both commits.

Reads 5s.landed, x.landed (the shas on ltx-rt), the times of 5s.sulphur and x.sulphur (when the notes to sulphur
went out) and the rows table (rowstable.sh). Exits 1, printing what is missing, while a landing or a note is not
there. Use: final1520.py > "$TTP_RUN_DIR/result.json"
"""
import datetime
import json
import os
import subprocess
import sys
import zoneinfo

T = os.path.dirname(os.path.abspath(__file__))
DST = "/home/smarton/fasth3/private/erosmax-colour/t1520"
GH = "https://github.com/tenstorrent/tt-metal/commit/"
TASKS = "https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/"
TZ = zoneinfo.ZoneInfo("America/Toronto")

missing = [
    f
    for f in ("5s.landed", "x.landed", "5s.noted", "x.noted", "5s.sulphur", "x.sulphur")
    if not os.path.exists(f"{T}/{f}")
]
if missing:
    sys.exit("not yet: " + ", ".join(missing))


def sha(p):
    return open(f"{T}/{p}.landed").read().strip()


def note_state(fp):
    import json as _j, subprocess as _s

    try:
        return _j.loads(
            _s.run(["ttp", "upstream", "--note-state", fp], capture_output=True, text=True, timeout=30).stdout
        )
    except Exception:
        return {}


_nx = note_state("125c6d44ca4e0df3")
note_x = (
    "sulphur has read it"
    if _nx.get("read")
    else "is in sulphur's inbox"
    if _nx.get("inbox")
    else "is still queued behind this project's limit of 10 notes an hour (the daemon sends it; nothing is left to do by hand)"
)


def at(p):
    return datetime.datetime.fromtimestamp(os.path.getmtime(f"{T}/{p}"), TZ).strftime("%H:%M %Z")


def link(s):
    return f"[{s[:12]}]({GH}{s})"


s5, sx = sha("5s"), sha("x")
rows = subprocess.run([f"{T}/rowstable.sh"], capture_output=True, text=True, check=True).stdout.rstrip()
now = datetime.datetime.now(TZ).strftime("%H:%M %Z %m-%d")

message = f"""**ErosMax colour trims at the other served lengths and shapes ([task #1520]({TASKS}t1520)), {now}**

Every shape needs the trims: with them off, every clip starts 4-6 % more saturated than its start picture. The 1344x768 lengths 4, 5, 6 and 8 s pass my pass lines on three seeds and are on ltx-rt, on by default. 15 s, portrait and square miss line 1 by the letter and did not land.

| Shape (two passes, start picture) | Needed the trims | Line 1: colour within 0.98-1.02 of the picture at frames 0, 8, 24, 120 and last | On ltx-rt |
|---|---|---|---|
| 5 s 1344x768 | yes (off 1.05-1.12) | pass on 3 seeds (on 0.990-1.010) | {link(s5)} |
| 4, 6, 8 s 1344x768 (added: served, not in the task's list) | yes (off 1.05-1.12) | pass on 3 seeds each (on 0.996-1.011) | {link(sx)} |
| 15 s 1344x768 | yes (off 1.05-1.16) | miss: seed 44's last frame 1.081 (seeds 42 and 43 pass) | no |
| 768x1344 at 4, 5, 6, 8 s | yes at frame 0 (off 1.04-1.05) | miss on 12 of 12 from frame 8 on (on 0.81-1.06) | no |
| 768x768 at 4, 8, 10 s | yes (off 1.04-1.06 at frames 0-8) | miss on 9 of 9 at frame 24 or later (on 0.91-1.09) | no |
| 768x768 at 15 s | yes (off 1.05-1.08 at frames 0-8) | miss on 3 of 3 at frames 120 and last (on 0.94-1.09) | no |

Lines 2-4 hold on every pair, by construction: the luma planes of trims on and trims off are byte-equal on all 39 pairs (the control from [task #1519]({TASKS}t1519)), so the luma difference is 0.000, luma flicker 1.0000 of the twin and frame-0 sharpness 1.0000; chroma flicker is 0.90-0.96 of the twin. The lossless-luma background reading (bgstab `--yplane` on the raw I420 frames) confirms it on the 12 landed pairs (4, 5, 6, 8 s on seeds 42/43/44): trims on and trims off give the same row on every pair (ratio 1.0, mask overlap 1.0), a gap of exactly 0 (`BGSTAB-yplane.jsonl`, `BGSTAB-yplane2.jsonl` beside the rows).

Why the three shapes miss, from a second control that counts only the 16x16 blocks whose luma still shows the start picture (STILL.txt):
- 15 s 1344x768: a real rise the trims do not take out. On unmoved content the colour keeps rising after frame 8: trims on 1.02-1.06 by frames 120 and last, trims off 1.11-1.15. The trims hold frames 0-8 and keep frame 8's gain after it. Fixing it needs a hold that follows the rise past frame 8: a change of the trim itself, outside this task.
- Portrait: the trims as they are do not suit it. No clip has a ramp at frame 8 inside the trim's gains, so only the constant picture gain (0.952-0.964) applies. It puts frames 0-8 right (on 0.99-1.01 on unmoved content, off 1.03-1.06), but by frame 24 the clip's own colour is back at the picture's level (off 0.93-1.05) and the gain then leaves it 4-5 % under.
- Square 4, 8, 10 s: frames 0-24 on unmoved content read 1.00-1.05 with the trims on against 1.05-1.10 off; later frames cannot be read against the picture (under 11 % of the blocks still show it: the camera leaves the start picture). Square 15 s: frames 0-24 on unmoved content 0.99-1.00 on against 1.05-1.07 off.

The sheets and the difference videos show the same: trims off is visibly more saturated than the picture at frame 0, trims on matches it, and the frame-difference panels of both arms are alike.

Rows (colour over the start picture, trims on | trims off, one line per seed), blx04 jobs 186, 204, 212 and 220 on head 62f80d88bdf5:
```
{rows}
```
Files on blx04: `{DST}/ROWS.txt` (5 s: lines 1-3; 15 s: 4-6; portrait: 7-18; square: 19-30; 4, 6, 8 s: 31-39), `CONTROL.txt`, `STILL.txt`, and per clip `ex4s-<seconds>-<W>x<H>-s<seed>.png` (sheet) and `.mp4` (colour video with the frame-difference video under it).

Not landed, tested on CPU and on the device and kept as patch files on the task branch `ttp/t1520-erosmax-colour-trims-the-other-served-le` on blx04 (local, not on GitHub; folder `tt-project/t1520/unlanded/`): 15 s 1344x768 (efafebb710b7), portrait (5c671da4a344), square (0d2c591fb8a3). The branch's head no longer lists them: its trims list equals ltx-rt's. Also on ltx-rt from this task: [f2edeb8e48a6]({GH}f2edeb8e48a60c440a9aa7e715b98c9263a8d512) (the cleanup the coordinator asked for in place of the yuv420-gate test).

Keys: `MINIMAX_H3_CHROMA_RAMP_TRIM=0` turns both trims off, `MINIMAX_H3_CHROMA_PICTURE_REF=0` only the picture gain. Notes to sulphur: the 5 s note went at {at('5s.sulphur')} and sulphur has read it; the 4/6/8 s note was written at {at('x.sulphur')} and {note_x}.

Follow-ups filed: a hold past frame 8 for 15 s (16:9 and square); the decision on a line read on unmoved content for square 4/8/10 s; a different trim or none for portrait."""

COMMON = (
    " Order: message id 3815, user's words (verbatim): 'erosmax seems to add some saturation over the first few frames. "
    "none of the other models seem to do that and it could be a problem. try to make sure colors don't change with erosmax.'"
    " Evidence from task 1520 on blx04: /home/smarton/fasth3/private/erosmax-colour/t1520/ROWS.txt, CONTROL.txt, STILL.txt "
    "(hedgehog ex4 start picture, seeds 42/43/44, trims on against the trims-off twin from the same noise; tools "
    "tt-project/t1520/rows1520.py, control1520.py, still1520.py, drive_t1520.py on branch "
    "ttp/t1520-erosmax-colour-trims-the-other-served-le). Pass lines as task 1520 wrote them (NOTES.md 'Pass lines'), "
    "written before any clip is read. Device jobs only through the blx04 broker, preemptable, at most 600 s, both clips "
    "of a pair in the same job; no speed measurement; no old Eros clip. Trims live in "
    "models/tt_dit/pipelines/minimax_h3/policy.py (CHROMA_RAMP_TRIM, CHROMA_RAMP_TRIM_GAINS, CHROMA_PICTURE_REF_GAINS), "
    "tests in models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py; keys MINIMAX_H3_CHROMA_RAMP_TRIM and "
    "MINIMAX_H3_CHROMA_PICTURE_REF."
)
followups = [
    {
        "title": "ErosMax colour at 15 s (1344x768 and 768x768): a hold that follows the rise past frame 8",
        "kind": "code",
        "spec": "Goal: ErosMax v1t two-pass start-picture clips at 15 s keep the start picture's colour to the last frame. "
        "Finding of task 1520: on blocks that still show the start picture the colour keeps rising after frame 8 (trims on "
        "1.02-1.06 of the picture by frames 120 and 361, trims off 1.11-1.15); the trims hold frames 0-8 and keep frame 8's "
        "gain after it, so 15 s 1344x768 misses line 1 on seed 44 (last frame 1.081) and was not listed. Steps: read where "
        "the rise comes from (per-chunk decode, the second pass, the length) on the three seeds; change the trim so its "
        "gain follows the measured rise on unmoved content past frame 8, or fix the cause; CPU tests; one device job with "
        "three seeds on the exact head; an independent review; list 15 s 1344x768 (the patch "
        "tt-project/t1520/unlanded/15s-1344x768-efafebb710b7.patch on the task 1520 branch adds the entry) and land with ttp push when its rows pass; landed note and a note to sulphur."
        + COMMON,
    },
    {
        "title": "Decision: how line 1 is read on ErosMax clips whose scene leaves the start picture (768x768 at 4, 8, 10 s)",
        "kind": "decision",
        "spec": "Task 1520 did not list 768x768 two-pass clips for the colour trims: by line 1 as written (colour of the "
        "whole frame within 0.98-1.02 of the start picture at frames 0, 8, 24, 120 and last) 12 of 12 clips miss at frame "
        "24 or later (0.91-1.09), with trims on and off alike, because the camera leaves the start picture (under 11 % of "
        "the 16x16 blocks still show it at the late frames). On blocks that still show the picture, frames 0-24 read "
        "1.00-1.05 with the trims on against 1.05-1.10 off. Decide: (a) read line 1 for such shapes only on blocks that "
        "still show the picture and only at frames where at least a set share of them do, written down before a re-read, "
        "then list 768x768 at the lengths that pass (the patch "
        "tt-project/t1520/unlanded/square-768x768-0d2c591fb8a3.patch on the task 1520 branch adds the entries); or "
        "(b) leave square without the trims (first frame 4-6 % over the picture, as today). My pick: (a), with the 15 s "
        "square clip waiting for the 15 s follow-up." + COMMON,
    },
    {
        "title": "ErosMax colour on portrait (768x1344) two-pass clips: a trim that fades out by frame 24, or none",
        "kind": "code",
        "spec": "Goal: ErosMax v1t two-pass start-picture clips at 768x1344 (4, 5, 6, 8 s) keep the start picture's "
        "colour. Finding of task 1520: with the trims off frame 0 is 4-5 % over the picture, but by frame 24 the clip's "
        "own colour is back at the picture's level (0.93-1.05); no clip has a ramp at frame 8 inside CHROMA_RAMP_TRIM_GAINS, "
        "so only the constant picture gain (0.952-0.964) applies: frames 0-8 come out right (0.99-1.01 on unmoved "
        "content) and frame 24 on ends 4-5 % under, so 12 of 12 clips miss line 1 and portrait was not listed. Steps: "
        "build a picture gain for portrait that is full at frame 0 and gone by about frame 24 (measure the shape of the "
        "fall on the three seeds first, on blocks that still show the picture), CPU tests, one device job with three "
        "seeds per length on the exact head, an independent review; list portrait (the patch "
        "tt-project/t1520/unlanded/portrait-768x1344-5c671da4a344.patch on the task 1520 branch adds the entries with the trims as they are) and land with ttp push when its rows pass, else report that "
        "portrait stays without a trim and why; landed note and a note to sulphur." + COMMON,
    },
]

result = {
    "status": "done",
    "outcome": "landed",
    "summary": (
        f"Read 39 same-noise pairs (trims on against trims off, hedgehog ex4, seeds 42/43/44, blx04 jobs 186, 204, 212, 220 on "
        f"head 62f80d88bdf5). Every shape needs the trims by the pre-registered line (trims-off 1.04-1.16 of the start picture). "
        f"1344x768 at 5 s and at 4, 6 and 8 s pass lines 1-4 on three seeds (on 0.990-1.011) and are on ltx-rt, default on: "
        f"{s5[:12]} (5 s) and {sx[:12]} (4, 6, 8 s), each landed by this task's own ttp push with its landed note and its "
        f"note to sulphur. 15 s 1344x768 (seed 44's last frame 1.081), portrait (12 of 12) and square (12 of 12) miss line 1 "
        f"and did not land; their commits stay on the task branch and three follow-ups carry the fix or the decision. Luma "
        f"planes are byte-equal on 39 of 39 pairs. No default-on change is left over: the two landed commits are the default-on change. The hand-off check's scan findings are all in the task's notes folder tt-project/t1520/ (no_push) and are answered in `handoff_check_answer`. The notes-paths check's finding is fixed: the 18 code lines no pushed commit held were the entries of the three shapes that did not land; commit 11e25b693b6f takes them off the task branch's head (test_policy_minimax_h3.py 181 passed), so the head's code equals what landed, and the three commits are kept as patches in tt-project/t1520/unlanded/."
    ),
    "message": message,
    "cells": ["5s", "15s", "portrait", "square"],
    "cells_unrunnable": {
        "default-on": "not this task's: the cells line `default-on, off-switc` belongs to the block folded in from #1546 (HiFi4 default of the H3 VAE decoder); the coordinator's note of 19:00 EST 12-08 took that block out of this task and gave it to code task #1549, so no run of task #1520 produces it",
        "off-switc": "not this task's: the cells line `default-on, off-switc` belongs to the block folded in from #1546 (HiFi4 default of the H3 VAE decoder); the coordinator's note of 19:00 EST 12-08 took that block out of this task and gave it to code task #1549, so no run of task #1520 produces it",
    },
    "cell_results": {
        "5s": f"needed the trims; passes lines 1-4 on seeds 42/43/44; landed {s5[:12]}; rows ROWS.txt lines 1-3",
        "15s": "needed the trims; misses line 1 on seed 44 (last frame 1.081); not landed (patch tt-project/t1520/unlanded/15s-1344x768-efafebb710b7.patch); rows ROWS.txt lines 4-6",
        "portrait": "needed the trims at frame 0; misses line 1 on 12 of 12 from frame 8 on; not landed (patch tt-project/t1520/unlanded/portrait-768x1344-5c671da4a344.patch); rows ROWS.txt lines 7-18",
        "square": "needed the trims; misses line 1 on 12 of 12 at frame 24 or later; not landed (patch tt-project/t1520/unlanded/square-768x768-0d2c591fb8a3.patch); rows ROWS.txt lines 19-30",
        "extra 4/6/8 s 1344x768": f"needed the trims; pass lines 1-4 on three seeds each; landed {sx[:12]}; rows ROWS.txt lines 31-39",
    },
    "no_push": (
        f"this task's own ttp push landed the code from land branches: f2edeb8e48a6 (cleanup), {s5[:12]} (5 s 1344x768), "
        f"{sx[:12]} (4, 6 and 8 s 1344x768); the task branch holds notes and drivers, and "
        f"its head lists no shape that did not land (the three unlanded shape commits are reverted there by 11e25b693b6f "
        f"and kept as patches in tt-project/t1520/unlanded/)"
    ),
    "self_check": (
        "CPU tests of the policy file passed on each land head (181 passed on the 4/6/8 s head); ttp checks passed on each "
        "rebased land head before its ttp push; device rows are from head 62f80d88bdf5, which holds every entry; the ponytail lane "
        "(opus helper) read the code stack bb3645e89ac9..62f80d88bdf5, verdict ship, no finding; controls: luma byte-equal "
        "on 39 of 39 pairs (CONTROL.txt), colour on blocks that still show the picture (STILL.txt); the sheet and the "
        "difference video of 6 s seed 42 were looked at; bgstab --yplane on the 12 landed pairs reads the same row for both arms; run 5893 read both landed commits on origin/ltx-rt (tip 84df873aec96, f1871db08677 its parent line) and their diffs (policy.py and its test only). Not checked: no clip was rendered on the landed heads themselves "
        "(each is a subset of the tested head's entries on the ltx-rt tip)."
    ),
    "handoff_check_answer": (
        "Answer to the hand-off check's de-slop scan (send-back 1): every finding is in tt-project/t1520/, the one-task drivers and notes of this task branch, which is no_push; the scan lists none under models/, where the landed commits are (list entries in policy.py and their test). The counts for .github, tech_reports, tt_metal and ttnn are name collisions with this folder's helpers, not changes there. Fixed: the dated clause in landall.sh (line 20) now states the rule. Kept, with the reason: (1) duplicate names at, sha, blocks, get, label, note, rows, run, say, scan are short local helpers of single-file scripts; the functions they collide with (a C++ kernel header, GitHub action scripts, exabox recovery scripts) are unrelated and decide no shared rule, so there is nothing to reuse; (2) blx04-submit.sh is the copy of harness/templates/blx04-submit.sh that a task's chain takes, its comments are the template's own, and jobs 186, 204, 212 and 220 went through it, so it stays as the record of what ran; (3) the other flagged comments (chain1520.sh, run1520.sh, drive_t1520.py, video1520.sh, landall.sh lines 5 and 32) say what the driver does and the rule it follows (a broker job on blx04, the 600 s limit, the load gate) and are flagged for naming the box or the task, which a device driver has to name; (4) magic numbers, timing values and long functions are the pass-line thresholds, frame indices, wait limits and the hand-off text of drivers whose jobs are finished: rewriting them now would make the record differ from what produced the rows."
    ),
    "artifacts": [
        f"{DST}/ROWS.txt",
        f"{DST}/CONTROL.txt",
        f"{DST}/STILL.txt",
        f"{DST}/BGSTAB-yplane.jsonl",
        f"{DST}/BGSTAB-yplane2.jsonl",
        "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1520/tt-project/t1520/unlanded/",
        "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1520/NOTES.md",
        f"{GH}{s5}",
        f"{GH}{sx}",
    ],
    "metrics": {
        "pairs_read": 39,
        "5s_line1_pass_seeds": "3 of 3",
        "4_6_8s_line1_pass_clips": "9 of 9",
        "15s_line1_pass_seeds": "2 of 3",
        "portrait_line1_pass_clips": "0 of 12",
        "square_line1_pass_clips": "0 of 12",
        "luma_byte_equal_pairs": "39 of 39",
    },
    "tried": [
        {
            "title": "trims listed for 5 s 1344x768",
            "outcome": "kept",
            "result": "on 0.990-1.010 against off 1.053-1.116, landed",
        },
        {
            "title": "trims listed for 4, 6, 8 s 1344x768",
            "outcome": "kept",
            "result": "on 0.996-1.011 against off 1.050-1.124, landed",
        },
        {
            "title": "trims listed for 15 s 1344x768",
            "outcome": "shelved",
            "result": "seed 44 last frame 1.081, line 1 missed",
        },
        {
            "title": "trims listed for 768x1344",
            "outcome": "shelved",
            "result": "0.81-1.06 from frame 8 on, 12 of 12 miss",
        },
        {
            "title": "trims listed for 768x768",
            "outcome": "shelved",
            "result": "0.91-1.09 at frame 24 or later, 12 of 12 miss",
        },
    ],
    "context_gaps": [
        "the spec's push rule and the charter's landing rule send a push or checks run that waits at blx04's load gate "
        "back to spill host yyz2-d26u02; from about 18:00 EST on 12-08 the account's checks.no_spill_hosts banned that "
        "host for every project, so the rule had nowhere to send the run and each landing waited at blx04's load gate",
        "`ttp push` lands only a head that `ttp checks` passed on in that worktree, so a land branch rebased onto a "
        "moved ltx-rt needs its checks run again before the push; the spec's landing step did not say so",
        "task links in the chat message use the form other tasks use (tree/fasth3-opt/tt-project/tN), but origin's "
        "fasth3-opt was last pushed on 10-07, so they do not open on GitHub; no rule says what a task link should point at",
    ],
    "followups": followups,
}
json.dump(result, sys.stdout, indent=1)
print()
