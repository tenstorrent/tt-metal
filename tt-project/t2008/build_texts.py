#!/usr/bin/env python3
"""Task 2008: the texts of the serve line's move from c3aa12b56948 to d9b4f57fe8db.

build_texts.py serve HH:MM   write the new LTX-RT-SERVE.txt (backup first, temp file + rename)
build_texts.py note HH:MM    print the note to sulphur (refuses over 4,000 characters)
"""
import os
import shutil
import subprocess
import sys

ROOT = "/home/smarton/fasth3/tt-metal"
SERVE = "/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt"
OLD = "c3aa12b56948d8e4dc57859cbd2bf45964c4142c"
NEW = "d9b4f57fe8db913bc36615be13426f4db0b3f2fb"
LTX_SERVER = "7cd01018151a"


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
    if len(commits) != 4:
        sys.exit(f"refused: {len(commits)} commits over {OLD[:12]}, not 4")
    line1 = (
        f"serve: {NEW}  # moved {hhmm} PST 12-16 (task 2008): 4 commits over c3aa12b56948; independent review "
        "task 2002 (done 13:03 PST 12-16) passed all four with no blocking finding: 'serve line may move to "
        "d9b4f57fe8db: yes' (each diff holds only what its subject says, each changed test fails with its entry "
        "removed, ttp checks 4 of 4 on the head's tree, blx04 job 161 ran the default path and the off key on "
        "d9b4f57fe8db itself: the same sound bytes as the measured pair, an identical picture stream); what "
        "changes for users: ErosMax's (v1t) web default (8 small + 3 full LCM) at 5 s 1344x768 runs its LCM step "
        "on the device by default, with a start picture (43af2ee2c2d5: 6.41 s unset against 7.43 s off, blx04 job "
        "140; background against dense 1.035 / 0.987 / 1.125 on seeds 42 / 43 / 44, task 1971) and text only "
        "(b8e76868a126: 6.17 s against 7.06 s; background 1.19 / 1.03 / 1.14); first + last at 5 s keeps the host "
        "step; ErosMax fast (3 small + 1 full, Euler) returns its second pass's sound (d9b4f57fe8db, the first "
        "entry of the table c378b3b31b80; keyed by weights file, forwards and sampler, no size, length or "
        "anchors, so first + last frame and stream clips at 3 + 1 Euler too; side against mid from the same "
        "noise, first pass to second, three seeds: -13.22 / -11.28 / -9.96 dB to -15.51 / -14.21 / -11.11 dB, "
        "task 1990; the picture is the same bytes either way; reference-soundtrack jobs unchanged); nothing is "
        "to set, both are on by default; not in it: 3f5bd8629a95 (web default 8 + 3 LCM) and 8f14ca6224ce "
        "(picker 4 + 3 LCM) return the second pass's sound, landed 13:00 PST 12-16, their independent review is "
        "starting and the serve line follows it (task 1990 sends their note); served trees at the move: blx04 "
        "users 54bc1bd94258, f302 c43101b15110, c3aa12b56948 staged on f202, none has the four (git merge-base "
        "--is-ancestor rc 1 each); sulphur told by note; before: c3aa12b56948 (moved 10:48 PST 12-16 by task "
        "1987: the LCM steps of ErosMax's 8 + 3 LCM 10 s web-default jobs on the device by default, "
        "MINIMAX_H3_LCM_DEVICE_STEP=0 the off switch, the owner's agent's word in message id 6701)")
    keys = (
        "off keys in serve over c3aa12b56948: MINIMAX_H3_LCM_DEVICE_STEP=0 (now also the host LCM step again for "
        "ErosMax's 8 + 3 web-default 5 s 1344x768 jobs: start picture 43af2ee2c2d5, text b8e76868a126); "
        "MINIMAX_H3_REFINE_SOUND=off (the first pass's sound again, byte for byte, for ErosMax fast 3 + 1 Euler, "
        "d9b4f57fe8db, its table c378b3b31b80; the picture is the same bytes either way); serving pins neither, "
        f"ltx-server {LTX_SERVER}; every off key of the blocks below stays; the 10Eros-Max v1 low-step 10 s text "
        "low-res cell stays off per request (message id 1701) until Steve's look")
    return "\n".join([line1, keys, "commits in serve over c3aa12b56948:"] + commits + lines[1:])


def note_text(hhmm):
    t = f"""Serve line moved, nothing to set (FastH3 task 2008): /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt names ltx-rt {NEW} since {hhmm} PST 12-16 (before: {OLD}). The serve line's move only: FastH3 changes nothing on a serving box; you roll out by your own rules.

It adds 4 commits, all passed by an independent review (FastH3 task 2002, 13:03 PST: checks 4 of 4 on the head's tree; blx04 job 161 ran the default path and the off key on d9b4f57fe8db itself):
- 43af2ee2c2d5: the LCM step runs on the device by default for the ErosMax web default (8 small + 3 full LCM) at 5 s 1344x768 with a start picture. 6.41 s unset against 7.43 s off (blx04 job 140); background against dense 1.035 / 0.987 / 1.125 on seeds 42-44.
- b8e76868a126: the same for text only. 6.17 s against 7.06 s; background 1.19 / 1.03 / 1.14.
- c378b3b31b80: the table of two-pass recipes that return their second pass's sound, empty: it changes no request.
- d9b4f57fe8db: the table's first entry, ErosMax fast (3 small + 1 full, Euler): the clip returns the second pass's sound. Side against mid from the same noise, first pass to second, three seeds: -13.22 / -11.28 / -9.96 dB to -15.51 / -14.21 / -11.11 dB. The picture is the same bytes either way.

For users: nothing needs to be set, both changes are on by default. The ErosMax fast entry is keyed by weights file, forwards and sampler, with no size, length or anchors, so it also covers first + last frame and stream clips at 3 + 1 Euler. Reference-soundtrack jobs are unchanged. First + last at 5 s on 8 + 3 keeps the host LCM step.

Off keys:
- MINIMAX_H3_LCM_DEVICE_STEP=0: the host LCM step again (these two 5 s jobs and the 10 s jobs of the last move).
- MINIMAX_H3_REFINE_SOUND=off: the first pass's sound again, byte for byte.

Hand-over points:
1. Lowest commit with every fix it depends on: the device step at 5 s with a start picture 43af2ee2c2d5, at 5 s text only b8e76868a126 (both sit on the value check 3681ba9b426b, in the serve line since c3aa12b56948); the second-pass sound of ErosMax fast d9b4f57fe8db (its table c378b3b31b80 is its parent). The serve commit d9b4f57fe8db has all of them.
2. Served trees: none has them yet. blx04's users' tree 54bc1bd94258, f302's c43101b15110 (your task 11492) and c3aa12b56948 staged on f202 (your task 11471) each lack all four (git merge-base --is-ancestor: rc 1 for each).
3. Pins: ltx-server at {LTX_SERVER} pins neither key anywhere, so there is no pin to lift: set no key.

Not in this move: 3f5bd8629a95 (web default 8 + 3 LCM) and 8f14ca6224ce (picker 4 + 3 LCM) return the second pass's sound too. They landed on ltx-rt at 13:00 PST; their independent review is starting, the serve line follows it, and FastH3 task 1990 sends their note. Until then the serve line stays at d9b4f57fe8db.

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
        bak = SERVE + ".bak-1216-t2008"
        if not os.path.exists(bak):
            shutil.copy2(SERVE, bak)
        tmp = SERVE + ".tmp-t2008"
        with open(tmp, "w") as f:
            f.write(text)
        os.rename(tmp, SERVE)
        print(f"wrote {SERVE}: {len(text)} bytes, backup {bak}")
