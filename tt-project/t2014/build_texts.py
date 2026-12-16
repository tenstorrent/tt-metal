#!/usr/bin/env python3
"""Task 2014: the texts of the serve line's move from d9b4f57fe8db to 8f14ca6224ce.

build_texts.py serve HH:MM   write the new LTX-RT-SERVE.txt (backup first, temp file + rename)
build_texts.py note HH:MM    print the note to sulphur (refuses over 4,000 characters)
"""
import os
import shutil
import subprocess
import sys

ROOT = "/home/smarton/fasth3/tt-metal"
SERVE = "/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt"
OLD = "d9b4f57fe8db913bc36615be13426f4db0b3f2fb"
NEW = "8f14ca6224ce7b4c1be6bf97ff5b797f3d9f090a"
WEB = "3f5bd8629a95bd1f3db381e0ff2478aaf326c66f"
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
    if len(commits) != 2:
        sys.exit(f"refused: {len(commits)} commits over {OLD[:12]}, not 2")
    line1 = (
        f"serve: {NEW}  # moved {hhmm} PST 12-16 (task 2014): 2 commits over d9b4f57fe8db; independent review "
        "task 2009 (done 13:38 PST 12-16) passed both with no blocking finding: 'serve line may move to "
        "8f14ca6224ce: yes' (each diff is one table entry with its comment, each entry's test passes and fails "
        "with the entry removed, ttp checks 4 of 4 on the head's tree, blx04 job 175 ran the default path and "
        "the off key to its end on 8f14ca6224ce itself: the second pass's sound by default, the first pass's "
        "sound byte for byte with the off key, the same picture bytes); what changes for users: h3-10eros-max "
        "(v1t) two-pass jobs at 1344x768, 4 to 15 s, text, start picture and first + last, return their second "
        "pass's sound: at 8 steps, the web default (8 small + 3 full LCM, 3f5bd8629a95), and at the picker's 4 "
        "(4 small + 3 full LCM, 8f14ca6224ce; text jobs with quality 'fast' and /v1 jobs with 4 steps take the "
        "same recipe), by the review's read of serving's h3.py at 7cd01018151a; side against mid from the same "
        "noise, first pass to second: web Momo -17.99 to -20.26 dB, web Hedgehog -19.31 to -19.41 dB, picker "
        "Momo -15.86 to -19.55 dB; the second pass's sound is 1.7 / 1.75 / 1.2 LU quieter, with no clipped "
        "sample before or after and 0 word errors in 18 speech-recogniser reads; the card's own workflow decodes "
        "the first pass's sound, so these two recipes have no reference from the authors' code; unchanged: "
        "stream clips and start-picture 'fast' (3 + 1 Euler, d9b4f57fe8db's entry), the splits 2 + 2 and 3 + 2, "
        "jobs with reference pictures, reference-soundtrack jobs, Mystic, old 10Eros, quality 'high' and other "
        "sizes; nothing is to set, both are on by default; not in it: c24324150f4f (Mystic 0.25 fuse 8 + 3 LCM "
        "returns its second pass's sound, on ltx-rt since 13:34 PST 12-16, its independent review runs and the "
        "serve line moves again after it); served trees at the move: blx04 users 54bc1bd94258, f302 "
        "c43101b15110, c3aa12b56948 staged on f202, none has the two (git merge-base --is-ancestor rc 1 each); "
        "sulphur told by note (a reply to its note ec1706668b7cc9db: its f202 tree move reads this file from "
        "19:00 PST 12-16); before: d9b4f57fe8db (moved 13:24 PST 12-16 by task 2008: 4 commits over "
        "c3aa12b56948, the LCM step on the device by default for ErosMax's 8 + 3 web default at 5 s 1344x768 "
        "with a start picture 43af2ee2c2d5 and text only b8e76868a126, and ErosMax fast 3 + 1 Euler returns its "
        "second pass's sound, d9b4f57fe8db on the table c378b3b31b80; independent review task 2002)")
    keys = (
        "off keys in serve over d9b4f57fe8db: MINIMAX_H3_REFINE_SOUND=off (now also the first pass's sound "
        "again, byte for byte, for the ErosMax web default 8 + 3 LCM, 3f5bd8629a95, and the picker's 4 + 3 LCM, "
        "8f14ca6224ce; the picture is the same bytes either way); MINIMAX_H3_LCM_DEVICE_STEP=0 (unchanged: the "
        f"host LCM step again); serving pins neither, ltx-server {LTX_SERVER}; every off key of the blocks below "
        "stays; the 10Eros-Max v1 low-step 10 s text low-res cell stays off per request (message id 1701) until "
        "Steve's look")
    return "\n".join([line1, keys, "commits in serve over d9b4f57fe8db:"] + commits + lines[1:])


def note_text(hhmm):
    t = f"""Request: take ltx-rt {NEW} for your f202 tree move (from 19:00 PST 12-16), and correct us if your code says the two entries below cover other jobs than we list. /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt names it since {hhmm} PST 12-16 (before: {OLD}). This is FastH3 task 2014, the serve line's move only: FastH3 changes nothing on a serving box.

It adds 2 commits. Each is one entry in the table of two-pass recipes that return their second pass's sound, a plain bug fix:
- {WEB}: the ErosMax web default (8 small + 3 full LCM).
- {NEW}: the picker's 4 (4 small + 3 full LCM).

Jobs that change, by our read of your h3.py at {LTX_SERVER}: h3-10eros-max two-pass jobs at 1344x768 with 8 steps and with 4 steps (text, start picture, first + last). Text jobs with quality 'fast' and /v1 jobs with 4 steps are among them: they take the same 4 + 3 LCM recipe. Unchanged: stream clips and start-picture 'fast' (3 + 1 Euler, already in d9b4f57fe8db), jobs with reference pictures or a reference soundtrack, Mystic, old 10Eros, quality 'high' and other sizes.

What users hear: the second pass's sound is 1.2 to 1.75 LU quieter (web Momo -1.7, web Hedgehog -1.75, picker Momo -1.2), with no clipped sample and every word still read. Side against mid, first pass to second: -17.99 to -20.26 dB, -19.31 to -19.41 dB, -15.86 to -19.55 dB. The picture is the same bytes either way.

Review (FastH3 task 2009, done 13:38 PST): both commits pass with no blocking finding; checks 4 of 4; blx04 job 175 ran the default path and the off key on 8f14ca6224ce itself.

Hand-over points:
1. Lowest commit with both entries and every fix they depend on: 8f14ca6224ce. Its ancestors hold the table (c378b3b31b80), the first entry (d9b4f57fe8db) and 3f5bd8629a95.
2. Served trees: the tree your users run today, 54bc1bd94258 on blx04, does not contain it (git merge-base --is-ancestor: rc 1). Neither does f302's c43101b15110 nor c3aa12b56948 staged on f202.
3. Pins: nothing is pinned off and nothing is to set; ltx-server at {LTX_SERVER} names neither key. Off keys: MINIMAX_H3_REFINE_SOUND=off (the first pass's sound again, byte for byte) and MINIMAX_H3_LCM_DEVICE_STEP=0 (the host LCM step again).

Not on the serve line yet: c24324150f4f (Mystic 0.25 fuse 8 + 3 LCM returns its second pass's sound, on ltx-rt since 13:34 PST). Its review runs; the line moves again after it.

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
        bak = SERVE + ".bak-1216-t2014"
        if not os.path.exists(bak):
            shutil.copy2(SERVE, bak)
        tmp = SERVE + ".tmp-t2014"
        with open(tmp, "w") as f:
            f.write(text)
        os.rename(tmp, SERVE)
        print(f"wrote {SERVE}: {len(text)} bytes, backup {bak}")
