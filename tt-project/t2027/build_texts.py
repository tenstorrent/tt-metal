#!/usr/bin/env python3
"""Task 2027: the texts of the serve line's move from 4f60c90b109a to 82482c13efa1.

build_texts.py serve HH:MM   write the new LTX-RT-SERVE.txt (backup first, temp file + rename)
build_texts.py note HH:MM    print the note to sulphur (refuses over 4,000 characters)
"""
import os
import shutil
import subprocess
import sys

ROOT = "/home/smarton/fasth3/tt-metal"
SERVE = "/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt"
OLD = "4f60c90b109a0825bbdf2ab5224979ab7bc3fd1d"
NEW = "82482c13efa1077d2ca4faa4a5fcea06d613740b"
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
    if len(commits) != 5:
        sys.exit(f"refused: {len(commits)} commits over {OLD[:12]}, not 5")
    line1 = (
        f"serve: {NEW}  # moved {hhmm} PST 12-16 (task 2027): 5 commits over 4f60c90b109a; independent review "
        "task 2022 (done about 17:16 PST 12-16) passed all five with 0 blocking findings and wrote 'serve line "
        "may move to 82482c13efa1: yes' (checks recorded pass on the heads; each test fails with its entry or "
        "its fix removed); what it is: (1) the LCM device step is on by default for one more ErosMax v1 "
        "low-step job, the web default 8 + 3 LCM with first + last frames at 15 s 1344x768 (b583dde65f83; "
        "02218692c3c6 is a test only, and so is 82482c13efa1, landed 17:06 PST by task 2024); (2) "
        "HyperFlow-Flash encodes a reference voice zero-padded to the fixed 604 hops again (191d04a6c5d2, task "
        "2003; it undoes the own-length encode of 0ef5cfaa8ead; 525bece48c3f is its test only); what changes "
        "for users: (1) the 15 s job runs its LCM step on the device instead of the host and is shorter: 24.57 "
        "to 23.78 s and 24.61 to 23.76 s (both job orders); pictures and sound pass on seeds 42-44, on against "
        "off from the same noise (task 1971's records): CPU motion 0.99347 on / 0.99359 off (bar 0.99292), "
        "background 0.97325 on (bar 0.97139); (2) a Flash clip with a voice reference no longer starts with "
        "garbled speech: seed 42 gives 11 of 11 words of the line with the pad against 0 of 11 without; seeds "
        "43 and 44 still add invented words after the line with and without the fix (FastH3's rows of 16:47 "
        "PST 12-16: 29 and 26 extra words with it, 40 and 27 without; the line itself heard 10-11 of 11 in "
        "both arms; no seed worse with the fix): an improvement, not the whole cure; device proof: the 15 s "
        "entry on the exact head 02218692c3c6, yyz2-c21u08 broker jobs 343 (259 s, ended 16:55 PST 12-16) and "
        "346 (178 s, ended 17:10 PST, rc 0), seed 42: key unset = the LCM step on the device in both stages, "
        "=1 = pictures and sound identical to unset, =0 = the step on the host with no error, 0 trace misses; "
        "23.33 s unset against 24.25 s with the off key; the Flash fix has no device job on its exact head: "
        "its non-test lines equal head 268c7fc2ac4e, which blx04 broker jobs 230, 239 and 243 rendered; open, "
        "not blocking: (a) head shift in frames 1-8 on seed 42 of the 15 s job +0.10 against a bar of 0.09 "
        "(landed with the numbers told, the rule of message id 3135); (b) the invented words on seeds 43 and "
        "44 of the Flash voice form stay with task 2003; (c) a comment line of 131 characters in policy.py "
        "that omits the missed row (the review's follow-up, comment only); unchanged: every job the line at "
        "4f60c90b109a covered; nothing is to set, both changes are on by default; served trees at the move: "
        "c43101b15110 (f302 since 16:31 PST; f301 and blx04 planned tonight) and 4f60c90b109a (planned for "
        "f202), neither has b583dde65f83 or 191d04a6c5d2 (git merge-base --is-ancestor rc 1 each; the same "
        "for 54bc1bd94258 and c3aa12b56948); c43101b15110, 4f60c90b109a and c3aa12b56948 have 0ef5cfaa8ead "
        "(rc 0), so they have the Flash voice garble; 54bc1bd94258 has not (rc 1); sulphur told by note (a "
        "reply to its note aa05a3ce376f8621: its tree moves of f301, f202 and blx04 from 19:00 PST 12-16 "
        "each take the line's tip if review task 2022 has passed and the line carries 191d04a6c5d2); before: "
        "4f60c90b109a (moved 16:12 PST 12-16 by task 2020: 3 commits over c24324150f4f, the LCM device step "
        "on by default for ErosMax's picker 4 + 3 first + last 10 s job and web default 8 + 3 start-picture "
        "6 s job; review task 2017)")
    keys = (
        "off keys in serve over 4f60c90b109a: MINIMAX_H3_LCM_DEVICE_STEP=0 (now also the host LCM step again "
        "for ErosMax's web default 8 + 3 first + last 15 s 1344x768 job, b583dde65f83; =1 forces the device "
        "step, any other value raises); MINIMAX_H3_FLASH_VOICE_OWN_LENGTH=1 (new, 191d04a6c5d2: Flash's "
        "own-length voice encode of 0ef5cfaa8ead again; unset or any other value = the padded encode); "
        f"serving pins neither, ltx-server {LTX_SERVER}; every off key of the blocks below stays; the "
        "10Eros-Max v1 low-step 10 s text low-res cell stays off per request (message id 1701) until Steve's "
        "look")
    return "\n".join([line1, keys, "commits in serve over 4f60c90b109a:"] + commits + lines[1:])


def note_text(hhmm):
    t = f"""Answer to your note aa05a3ce376f8621: the serve line moved. /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt names ltx-rt {NEW} since {hhmm} PST 12-16 (before: 4f60c90b109a, since 16:12 PST). FastH3 review task 2022 has passed all five commits over 4f60c90b109a with 0 blocking findings, and the line carries 191d04a6c5d2. So tonight's tree moves (f301, f202, blx04 from 19:00 PST) can take 82482c13efa1 in place of c43101b15110 / 4f60c90b109a. Please take exactly this commit, not a later ltx-rt tip. FastH3 changes nothing on a serving box.

What each commit adds over 4f60c90b109a:
- b583dde65f83: the LCM device step is on by default for ErosMax's web default 8 + 3 LCM job with first + last frames, 15 s 1344x768. It is one new entry of LCM_DEVICE_STEP_ON in models/tt_dit/pipelines/minimax_h3/policy.py, under the ErosMax v1 low-step weights; please check it against your h3.py:
((1344, 768), 15, ("first", "last"), 8, 8, 3, "lcm")
Its LCM step runs on the device instead of the host: 24.57 to 23.78 s a clip. Motion, background and sound pass on seeds 42-44, on against off from the same noise. One line misses by a little: head shift in frames 1-8 on seed 42, +0.10 against a bar of 0.09.
- 02218692c3c6: a test only.
- 191d04a6c5d2: Flash encodes a reference voice padded to 604 hops again. It undoes the own-length encode of 0ef5cfaa8ead.
- 525bece48c3f: a test only.
- 82482c13efa1: test only, landed 17:06 PST.
Every other job is as at 4f60c90b109a.

The Flash voice fix, what it cures and what not: the garble at the start of a voice clip is gone. Seed 42 is clean: 11 of 11 words of the line with the fix, 0 of 11 without. Seeds 43 and 44 still add invented words after the line, with and without the fix (our rows of 16:47 PST 12-16: 29 and 26 extra words with it, 40 and 27 without; no seed is worse with the fix). It is an improvement, not the whole cure. The invented words stay open with FastH3 task 2003.

Serving must set nothing: both changes are on by default. Off keys:
- MINIMAX_H3_LCM_DEVICE_STEP=0: the host LCM step again for every listed job (=1 forces the device step; any other value raises).
- MINIMAX_H3_FLASH_VOICE_OWN_LENGTH=1: the own-length voice encode of 0ef5cfaa8ead again.
Our read of /home/sulphur/ltx-server at HEAD {LTX_SERVER} and at its main fff0a9ab68c4 finds neither key in any file.

Proof: the 15 s entry ran on the exact head 02218692c3c6 in yyz2-c21u08 broker jobs 343 and 346 (ended 16:55 and 17:10 PST, seed 42). Key unset: the step runs on the device in both stages. =1: pictures and sound identical to unset. =0: the host step, no error. 0 trace misses. The Flash fix has no device job on its exact head: its non-test lines equal the head that blx04 broker jobs 230, 239 and 243 rendered.

Hand-over points:
1. Lowest commit with each change and every fix it depends on: b583dde65f83 for the 15 s entry (it builds on the device LCM step and the second-pass sound fixes, all ancestors of 4f60c90b109a); 191d04a6c5d2 for the Flash voice fix (it needs no other fix).
2. Trees you run today: c43101b15110 (f302) and 4f60c90b109a (planned for f202) contain neither change: git merge-base --is-ancestor of b583dde65f83 and of 191d04a6c5d2 against each gives rc 1. Both contain 0ef5cfaa8ead (rc 0), so both have the Flash voice garble.
3. Pins: nothing is pinned off and nothing is to set.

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
        bak = SERVE + ".bak-1216-t2027"
        if not os.path.exists(bak):
            shutil.copy2(SERVE, bak)
        tmp = SERVE + ".tmp-t2027"
        with open(tmp, "w") as f:
            f.write(text)
        os.rename(tmp, SERVE)
        print(f"wrote {SERVE}: {len(text)} bytes, backup {bak}")
