#!/usr/bin/env python3
"""Task 2020: the texts of the serve line's move from c24324150f4f to 4f60c90b109a.

build_texts.py serve HH:MM   write the new LTX-RT-SERVE.txt (backup first, temp file + rename)
build_texts.py note HH:MM    print the note to sulphur (refuses over 4,000 characters)
"""
import os
import shutil
import subprocess
import sys

ROOT = "/home/smarton/fasth3/tt-metal"
SERVE = "/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt"
OLD = "c24324150f4f044c71ec81d5e1b0fd7fe500cc45"
NEW = "4f60c90b109a0825bbdf2ab5224979ab7bc3fd1d"
LTX_SERVER = "55468190a601"


def serve_text(hhmm):
    with open(SERVE) as f:
        lines = f.read().split("\n")
    if not lines[0].startswith(f"serve: {OLD} "):
        sys.exit(f"refused: line 1 does not name {OLD[:12]}: {lines[0][:80]}")
    for a, b in ((NEW, "origin/ltx-rt"), (OLD, NEW)):
        if subprocess.run(["git", "-C", ROOT, "merge-base", "--is-ancestor", a, b]).returncode:
            sys.exit(f"refused: {a[:12]} is not an ancestor of {b[:12]}")
    commits = subprocess.run(
        ["git", "-C", ROOT, "log", "--abbrev=12", "--format=  %h %s", f"{OLD}..{NEW}"],
        check=True, capture_output=True, text=True).stdout.rstrip("\n").split("\n")
    if len(commits) != 3:
        sys.exit(f"refused: {len(commits)} commits over {OLD[:12]}, not 3")
    line1 = (
        f"serve: {NEW}  # moved {hhmm} PST 12-16 (task 2020): 3 commits over c24324150f4f; independent review "
        "task 2017 (done 15:58 PST 12-16) passed all three with 0 blocking findings (ttp checks pass on the "
        "tip, run 8141; each test fails with its entry removed); what it is: the LCM device step is on by "
        "default for two more ErosMax v1 low-step jobs, the picker's 4 + 3 LCM with first + last frames at "
        "10 s 1344x768 (1fc7ecd1a7bc) and the web default 8 + 3 LCM with a start picture at 6 s 1344x768 "
        "(a24e689d67af); 4f60c90b109a is a test only (each served two-pass recipe decodes its second pass's "
        "sound); what changes for users: those two jobs run their LCM step on the device instead of the host "
        "and are shorter: the 10 s job 11.52 to 10.98 s in both job orders, the 6 s job 8.70 to 7.92 s and "
        "8.63 to 7.83 s; pictures equal to the eye on 3 of 3 seeds; quality rows on against off from the same "
        "noise (task 1971's records): 10 s job CPU motion 0.99368 on / 0.99372 off (bar 0.99350), background "
        "0.97586 on / 0.97556 off (bar 0.97467); 6 s job CPU motion 0.99306 on / 0.99305 off (bar 0.99287), "
        "background 0.9665 on / 0.9688 off (bar 0.9624, device scorer only); loudness inside its bars; device "
        "proof on the exact commit: yyz2-c21u08 broker job 328 (15:45-15:50 PST 12-16, 313 s, rc 0, seed 42, "
        "13 clips, 0 failed): key unset = the LCM step on the device in both stages, =1 = pictures and sound "
        "identical to unset, =0 = the step on the host with no error; single clips 10.74 s unset / 11.35 s off "
        "(10 s job) and 7.79 s unset / 8.61 s off (6 s job); open, not blocking, both named before the owner's "
        "agent's go (message id 6722): (1) still-quarter flicker on seed 43 of the 10 s job +0.011 against a "
        "bar of 0.004; (2) hair share at frame 120 on seed 43 of the 6 s job -0.070 against a bar of 0.034; "
        "seeds 45-50 are being read on both lines, and a proposal to turn a job's entry off follows only if "
        "they miss; the background rows are on against off of the same recipe, which the owner's agent takes "
        "as enough for a change that only moves where the sampler step runs (message id 6880: the row against "
        "dense full-resolution steps is dropped); the review also names a test gap on the 6 s entry (a wider "
        "length would not be caught) and a missing CPU rescore of dynamic_degree for the 6 s job's seed 42; "
        "unchanged: every job the line at c24324150f4f covered; nothing is to set, both entries are on by "
        "default; served trees at the move: 54bc1bd94258, c43101b15110 (f302; f301 and blx04 tonight) and "
        "c3aa12b56948 staged on f202, none has 1fc7ecd1a7bc, a24e689d67af or 4f60c90b109a (git merge-base "
        "--is-ancestor rc 1 each); sulphur told by note (a reply to its note ea9ad42af009498d: its f202 tree "
        "move, task 10954 from 19:00 PST 12-16, takes the line's commit if a reviewed one with 1fc7ecd1a7bc "
        "is named before the move starts); before: c24324150f4f (moved 14:11 PST 12-16 by task 2015: 1 commit "
        "over 8f14ca6224ce, Mystic 0.25 fuse 8 + 3 LCM returns its second pass's sound; task 1990's own "
        "review)")
    keys = (
        "off keys in serve over c24324150f4f: MINIMAX_H3_LCM_DEVICE_STEP=0 (now also the host LCM step again "
        "for ErosMax's picker 4 + 3 first + last 10 s 1344x768 job, 1fc7ecd1a7bc, and its 8 + 3 web-default "
        "start-picture 6 s 1344x768 job, a24e689d67af; =1 forces the device step, any other value raises); "
        "MINIMAX_H3_REFINE_SOUND=off (unchanged: the first pass's sound again); serving pins neither, "
        f"ltx-server {LTX_SERVER}; every off key of the blocks below stays; the 10Eros-Max v1 low-step 10 s "
        "text low-res cell stays off per request (message id 1701) until Steve's look")
    return "\n".join([line1, keys, "commits in serve over c24324150f4f:"] + commits + lines[1:])


def note_text(hhmm):
    t = f"""Request: take ltx-rt {NEW} for your f202 tree move (your task 10954, from 19:00 PST 12-16) in place of c24324150f4f. /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt names it with a passed review since {hhmm} PST 12-16 (before: {OLD}, since 14:11 PST). Take exactly this commit, not a later ltx-rt tip: later commits have no review yet. This is FastH3 task 2020, the serve line's move only: FastH3 changes nothing on a serving box.

Review: FastH3 review task 2017, done 15:58 PST: all three commits over c24324150f4f pass, 0 blocking findings, our checks pass on the tip.
- 1fc7ecd1a7bc: the LCM device step is on by default for ErosMax's picker 4 + 3 LCM job with first + last frames, 10 s 1344x768.
- a24e689d67af: the same for ErosMax's web default 8 + 3 LCM job with a start picture, 6 s 1344x768.
- 4f60c90b109a: a test only.

Changed jobs: only these two entries of LCM_DEVICE_STEP_ON in models/tt_dit/pipelines/minimax_h3/policy.py, under the ErosMax v1 low-step weights (keys: size, seconds, keyframe anchors, steps, small-stage forwards, full-stage forwards, sampler). Please check them against your h3.py:
((1344, 768), 10, ("first", "last"), 4, 4, 3, "lcm")
((1344, 768), 6, ("first",), 8, 8, 3, "lcm")
Their LCM step runs on the device instead of the host. Every other job is as at c24324150f4f.

Proof on the exact commit: yyz2-c21u08 broker job 328 (15:45-15:50 PST, seed 42, 13 clips, 0 failed). Key unset: the step runs on the device in both stages. =1: pictures and sound identical to unset. =0: the host step, no error.

Seconds per clip, host step to device step: the 10 s job 11.52 to 10.98 s; the 6 s job 8.70 to 7.92 s and 8.63 to 7.83 s (both job orders).

Open, not blocking (both named before the owner's agent's go):
- seed 43 of the 10 s job: still-quarter flicker +0.011 against a bar of 0.004;
- seed 43 of the 6 s job: hair share at frame 120 -0.070 against a bar of 0.034.
Seeds 45-50 are being read on both. We propose turning a job's entry off only if they miss. Motion, background and loudness stay inside their bars, on against off from the same noise.

Hand-over points:
1. Lowest commit with each entry and every fix it depends on: 1fc7ecd1a7bc for the 10 s job, a24e689d67af for the 6 s job (it contains the first). Both build on the device LCM step (d2770f22abba, 30858a50f7c5, 3681ba9b426b) and were measured with the second-pass sound fixes (c378b3b31b80, 3f5bd8629a95, 8f14ca6224ce); all of these are ancestors of c24324150f4f.
2. Served trees: none contains them. git merge-base --is-ancestor of 1fc7ecd1a7bc, a24e689d67af and 4f60c90b109a against 54bc1bd94258: rc 1; against c43101b15110 (f302; f301 and blx04 tonight): rc 1; against c3aa12b56948 (staged on f202): rc 1.
3. Pins: nothing is pinned off and nothing is to set. Our read of /home/sulphur/ltx-server at HEAD {LTX_SERVER} and at its main fff0a9ab68c4 finds MINIMAX_H3_LCM_DEVICE_STEP in no file, as your note says. Off key: MINIMAX_H3_LCM_DEVICE_STEP=0, the host LCM step again for every listed job (=1 forces the device step; any other value raises).

[Authored by AI]"""
    if len(t) >= 4000:
        sys.exit(f"refused: the note has {len(t)} characters")
    return t


if __name__ == "__main__":
    what, hhmm = sys.argv[1], sys.argv[2]
    if what == "note":
        print(note_text(hhmm))
    elif what == "serve":
        text = serve_text(hhmm)
        bak = SERVE + ".bak-1216-t2020"
        if not os.path.exists(bak):
            shutil.copy2(SERVE, bak)
        tmp = SERVE + ".tmp-t2020"
        with open(tmp, "w") as f:
            f.write(text)
        os.rename(tmp, SERVE)
        print(f"wrote {SERVE}: {len(text)} bytes, backup {bak}")
