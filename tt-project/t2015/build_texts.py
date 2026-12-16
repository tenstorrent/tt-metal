#!/usr/bin/env python3
"""Task 2015: the texts of the serve line's move from 8f14ca6224ce to c24324150f4f.

build_texts.py serve HH:MM   write the new LTX-RT-SERVE.txt (backup first, temp file + rename)
build_texts.py note HH:MM    print the note to sulphur (refuses over 4,000 characters)
"""
import os
import shutil
import subprocess
import sys

ROOT = "/home/smarton/fasth3/tt-metal"
SERVE = "/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt"
OLD = "8f14ca6224ce7b4c1be6bf97ff5b797f3d9f090a"
NEW = "c24324150f4f044c71ec81d5e1b0fd7fe500cc45"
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
    if len(commits) != 1:
        sys.exit(f"refused: {len(commits)} commits over {OLD[:12]}, not 1")
    line1 = (
        f"serve: {NEW}  # moved {hhmm} PST 12-16 (task 2015): 1 commit over 8f14ca6224ce; task 1990's own "
        "review (run 8094, done 14:05 PST 12-16) passed it with 0 blocking findings (the tests fail without the "
        "change: 4 and 6 failures under two mutations, 7 pass on the tip; ttp checks and the ponytail lane "
        "passed); what it is: one entry in the table of two-pass recipes that return their second pass's sound, "
        "Mystic (the 0.25 fuse) at 8 small + 3 full LCM; what changes for users: nothing served today, since "
        "serving renders Mystic in one pass (two passes only as a test job's option, by the review's read of "
        "serving's h3.py); a Mystic two-pass 8 + 3 LCM job, once serving sends one, returns its second pass's "
        "sound; measured from the same noise, first pass to second (Momo seed 42, 10 s 1344x768): side against "
        "mid -17.40 to -18.27 dB over the whole band, -16.13 to -15.37 dB at 1-2 kHz (0.76 dB worse, inside the "
        "1.0 dB line), -12.26 to -12.50 dB at 2-4 kHz; peak -0.90 to -3.69 dBFS, samples over 0.9: 1 to 0; "
        "words the same; the picture is the same bytes; open, not blocking: the Mystic entry has no device run "
        "through the table on c24324150f4f itself (the job behind that row, blx04 job 190 on 8f14ca6224ce, "
        "replaced the function and went around the table; by code read the entry takes the same path as the "
        "web default, which blx04 job 175 ran on 8f14ca6224ce; a follow-up device job is filed); no reference from the authors' code: no two-pass Mystic workflow is "
        "on record, and the card's ErosMax 8 + 3 workflow decodes the first pass's sound; unchanged: every job "
        "the line at 8f14ca6224ce covered; nothing is to set, the entry is on by default; served trees at the "
        "move: blx04 users 54bc1bd94258, f302 c43101b15110, c3aa12b56948 staged on f202, none has it (git "
        "merge-base --is-ancestor rc 1 each); sulphur told by note (a reply to its note 7e8835ffb68ee6ac: its "
        "f202 tree move, from 19:00 PST 12-16, takes the line's tip with c24324150f4f if the line names it "
        "with a passed review before the move starts); before: 8f14ca6224ce (moved 13:56 PST 12-16 by task "
        "2014: 2 commits over d9b4f57fe8db, the ErosMax web default 8 + 3 LCM, 3f5bd8629a95, and the picker's "
        "4 + 3 LCM, 8f14ca6224ce, return their second pass's sound; independent review task 2009)")
    keys = (
        "off keys in serve over 8f14ca6224ce: MINIMAX_H3_REFINE_SOUND=off (now also the first pass's sound "
        "again for Mystic 0.25 fuse 8 + 3 LCM, c24324150f4f; the picture is the same bytes either way); "
        "MINIMAX_H3_LCM_DEVICE_STEP=0 (unchanged: the host LCM step again); serving pins neither, ltx-server "
        f"{LTX_SERVER}; every off key of the blocks below stays; the 10Eros-Max v1 low-step 10 s text low-res "
        "cell stays off per request (message id 1701) until Steve's look")
    return "\n".join([line1, keys, "commits in serve over 8f14ca6224ce:"] + commits + lines[1:])


def note_text(hhmm):
    t = f"""Request: take ltx-rt {NEW} for your f202 tree move (your task 10954, from 19:00 PST 12-16) in place of 8f14ca6224ce, and correct us if a Mystic form you serve runs two passes. /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt names it with a passed review since {hhmm} PST 12-16 (before: {OLD}, since 13:56 PST). This is FastH3 task 2015, the serve line's move only: FastH3 changes nothing on a serving box.

Review verdicts for the commits past d9b4f57fe8db:
- 3f5bd8629a95 (ErosMax web default, 8 small + 3 full LCM) and 8f14ca6224ce (the picker's 4, 4 small + 3 full LCM): FastH3 review task 2009, done 13:38 PST: both pass, 0 blocking findings. Device proof on the pushed head 8f14ca6224ce: blx04 job 175 (default: the second pass's sound; off key: the first pass's; picture md5 identical).
- c24324150f4f (Mystic 0.25 fuse, 8 small + 3 full LCM): task 1990's own review, done 14:05 PST: pass, 0 blocking findings. 7 tests pass on the tip; 4 and 6 fail under two mutations (table lookup removed; return forced to the first pass's sound); our checks and the ponytail lane passed.

Gate still open on c24324150f4f, not blocking for the review: its Mystic row has no device run on its exact head. The one Mystic device job (blx04 job 190, on 8f14ca6224ce) went around the table lookup. FastH3 task 2016 is queued to run that job on blx04; its proof lines follow in a later note.

What c24324150f4f adds over 8f14ca6224ce: 1 commit, one more row in the table of two-pass recipes that return their second pass's sound. Changed jobs over 8f14ca6224ce: only a Mystic (0.25 fuse) two-pass job at 8 small + 3 full LCM. By the reviewer's read of your h3.py you render Mystic in one pass (two passes only as a test job's option), so the row changes no clip you serve today. The jobs that 3f5bd8629a95 and 8f14ca6224ce change are listed in our note 78186b4b3fd47631 and are the same here.

Measured from the same noise, first pass's sound to second (job 190, Momo seed 42, 10 s 1344x768): side against mid -17.40 to -18.27 dB, peak -0.90 to -3.69 dBFS, words the same, picture bytes unchanged. One band is slightly worse: side against mid at 1-2 kHz -16.13 to -15.37 dB.

Card fact: the card's 8 + 3 LCM workflow decodes the first sampler's audio (VAEDecodeAudio 14 from LTXVSeparateAVLatent 35 from SamplerCustomAdvanced 21). So the second pass's sound for the web default, the picker's 4 and Mystic is the owner's order, not parity with the card. For Mystic no two-pass workflow is on record.

Hand-over points:
1. Lowest commit with the Mystic row and every fix it depends on: c24324150f4f. Its ancestors hold the table (c378b3b31b80), the ErosMax fast row (d9b4f57fe8db), 3f5bd8629a95 and 8f14ca6224ce.
2. Served trees: the tree your users run today, 54bc1bd94258 on blx04, does not contain it (git merge-base --is-ancestor c24324150f4f 54bc1bd94258: rc 1). Neither does c43101b15110 (f302; f301 and blx04 tonight) nor c3aa12b56948 staged on f202.
3. Pins: nothing is pinned off and nothing is to set; ltx-server at {LTX_SERVER} names neither key. Off key: MINIMAX_H3_REFINE_SOUND=off (the first pass's sound again for every listed recipe, picture unchanged). MINIMAX_H3_LCM_DEVICE_STEP=0 is unchanged.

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
        bak = SERVE + ".bak-1216-t2015"
        if not os.path.exists(bak):
            shutil.copy2(SERVE, bak)
        tmp = SERVE + ".tmp-t2015"
        with open(tmp, "w") as f:
            f.write(text)
        os.rename(tmp, SERVE)
        print(f"wrote {SERVE}: {len(text)} bytes, backup {bak}")
