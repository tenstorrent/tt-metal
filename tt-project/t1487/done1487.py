#!/usr/bin/env python3
"""done1487.py: write task 1487's `done` hand-off (result.json with the chat `message`) once both commits are on
origin/ltx-rt and both note sets are sent. Run with python3 -I from the task worktree, after final1487.sh.
--dry: placeholders for what is not there yet, prints the message, writes nothing. Exit 4: something is not done.
The worker reads the printed message once and may edit result.json before it ends."""
import datetime
import json
import os
import subprocess
import sys
import zoneinfo

D = os.path.dirname(os.path.abspath(__file__))
W = os.path.abspath(os.path.join(D, "..", ".."))
DRY = "--dry" in sys.argv
H1, H2 = "15bb9b9ec9601964cb74102a7e5b4be672dc876e", "e1004b93bcb6bb60cd945812fe8f9bcea51da18b"
URL = "https://github.com/tenstorrent/tt-metal/commit/"


def git(*a):
    return subprocess.run(["git", "-C", W] + list(a), capture_output=True, text=True).stdout


def landed(head):  # the commit on origin/ltx-rt with this head's subject (a push may have rebased it)
    subj = git("log", "-1", "--format=%s", head).strip()
    for line in git("log", "origin/ltx-rt", "-400", "--format=%H%x09%s").splitlines():
        sha, s = line.split("\t", 1)
        if s == subj:
            return sha
    return None


def ended(n):  # end of push n in the project's zone
    m = json.load(open(open(os.path.join(D, "push%d.marker" % n)).read().strip()))
    t = datetime.datetime.fromtimestamp(float(m["ended"]), zoneinfo.ZoneInfo("America/Los_Angeles"))
    return t.strftime("%H:%M PST %m-%d")


def sent(n):
    p = os.path.join(D, "notes%d.sent" % n)
    lines = open(p).read().splitlines() if os.path.exists(p) else []
    return all(any(l.startswith(k) for l in lines) for k in ("landed", "sulphur", "obligation")), lines


subprocess.run(["git", "-C", W, "fetch", "-q", "origin", "ltx-rt"])
s1, s2 = landed(H1), landed(H2)
ok2, lines2 = sent(2)
ok1, lines1 = sent(1)
if DRY:
    s2 = s2 or "2" * 40
    t2 = "HH:MM PST 12-08"
else:
    if not (s1 and s2 and ok1 and ok2):
        print(
            "not done: first on ltx-rt %s, second on ltx-rt %s, notes 1 sent %s, notes 2 sent %s" % (s1, s2, ok1, ok2)
        )
        sys.exit(4)
    t2 = ended(2)
t1 = ended(1)
vb = open(os.path.join(D, "vbench.line")).read().strip()

message = """ErosMax colours (your order of 10:46 PST 12-07): both fixes are on ltx-rt and on by default.

1. The colour no longer rises over the first frames: %(u1)s (landed %(t1)s). On ErosMax two-pass start-picture clips (10 s, 1344x768), frames 1 onward are held at the colour of the clip's own frame 0. Colour against frame 0 at frames 1, 2, 4, 8, 24, 48, 120: now 0.997 1.002 0.999 1.000 0.998 1.000 1.016; before 1.028 1.039 1.044 1.045 1.044 1.045 1.063. It costs about 0.01 s a clip. Off: MINIMAX_H3_CHROMA_RAMP_TRIM=0 (the clip is then byte for byte as before).

2. The colour is held at the start picture: %(u2)s (landed %(t2)s). The device rendered frame 0 itself about 5 %% more saturated than the picture; the same clips are now held at the picture's colour, frame 0 included. Colour against the start picture at frames 0, 1, 2, 4, 8, 24, 48, 120: now 0.994 0.988 0.993 0.993 0.993 0.992 0.994 1.009; before 1.049 1.066 1.082 1.086 1.091 1.093 1.095 1.112. Brightness is the same (largest difference 0.004 grey level) and flicker is the same (sign 0.308 against 0.308, leaves 0.247 against 0.247, fur 3.912 against 3.914). Off: MINIMAX_H3_CHROMA_PICTURE_REF=0 gives the first commit's clip byte for byte; MINIMAX_H3_CHROMA_RAMP_TRIM=0 turns both off.

The rows are from blx04, hedgehog start picture, seed 44. Only this cell changes (ErosMax v1t, two passes, start picture alone, 10 s 1344x768): the fast stream clip and the HyperFlow 8-step clip came out byte for byte equal to the base.

What it costs: clips whose colour changes by itself lose 2.3-6.9 %% saturation over the whole clip, and two pan clips read 0.981-0.983 of the picture at frame 8 against 1.006 before.

VBench (subject consistency, background consistency, imaging quality; 9 pairs, each against its as-served twin, scored off blx04): 8 pairs are within 0.005 of the twin or above it. The miss is one pan clip (seed 44) with the picture gain: background consistency 0.908 against 0.918. The two other seeds of that pan lean the same way, by 0.003 and 0.005. Subject consistency and imaging quality do not move.

Sulphur has both keys and their off values. Not covered: the other lengths and shapes (5 s, 15 s, portrait, square) render as before, and the device rows are one scene and one seed (the 7 other VBench pairs are device clips with the picture gain applied afterwards on CPU).""" % {
    "u1": URL + s1,
    "u2": URL + s2,
    "t1": t1,
    "t2": t2,
}

summary = (
    "Both commits of the user's order on ErosMax colours (message id 3815) are on ltx-rt, each pushed alone with ttp push: "
    "%s (per-clip chroma ramp trim, key MINIMAX_H3_CHROMA_RAMP_TRIM, landed %s) and %s (picture-referenced gain, key "
    "MINIMAX_H3_CHROMA_PICTURE_REF, landed %s). Both are on by default in the one cell (ErosMax v1t two-pass start-picture "
    "clips, 10 s 1344x768); MINIMAX_H3_CHROMA_PICTURE_REF=0 gives the first commit's clip byte for byte and "
    "MINIMAX_H3_CHROMA_RAMP_TRIM=0 turns both off. Device rows (blx04, hedgehog, seed 44): colour against the start "
    "picture 0.988-1.009 over the clip against 1.049-1.112 as before, luma within 0.004 grey level, flicker unchanged. "
    "%s. Each landing had its landed note, its note to sulphur and its line on obligation o569 (progress, then receipt), "
    "each sent once. The data folder is removed and ledger entries 8154 and 8155 are closed."
    % (URL + s1, t1, URL + s2, t2, vb)
)

result = {
    "status": "done",
    "outcome": "landed",
    "summary": summary,
    "message": message,
    "no_push": "the task branch holds notes and drivers only; the code landed through this task's own ttp push: %s and %s"
    % (s1, s2),
    "artifacts": [
        URL + s1,
        URL + s2,
        os.path.join(W, "NOTES.md"),
        os.path.join(D, "vbench-rows.jsonl"),
        "/home/smarton/fasth3/private/erosmax-colour/RULE.txt",
        "/home/smarton/fasth3/private/erosmax-colour/t1487/device-p0c/read.txt",
        "/home/smarton/fasth3/private/erosmax-colour/t1487/device-p0c/crops/v1tp-crops.png",
        "/home/smarton/fasth3/private/erosmax-colour/t1487/device-p0c/clips/v1tp-p0c-played-pair.mp4",
    ],
    "metrics": {
        "first_commit_on_ltx_rt": s1,
        "second_commit_on_ltx_rt": s2,
        "second_commit_reviewed_head": H2,
        "ramp_trim_colour_vs_own_frame0_f1_2_4_8_24_48_120": "0.997 1.002 0.999 1.000 0.998 1.000 1.016 (off 1.028 1.039 1.044 1.045 1.044 1.045 1.063)",
        "p0c_colour_vs_picture_f0_1_2_4_8_24_48_120": "0.994 0.988 0.993 0.993 0.993 0.992 0.994 1.009 (as before 1.049 1.066 1.082 1.086 1.091 1.093 1.095 1.112)",
        "p0c_key_off_vs_first_commit": "equal byte for byte, warm, second render and cold (blx04 job 080)",
        "p0c_luma_max_diff_grey_levels": 0.004,
        "vbench_pairs_within_0.005": "8 of 9",
        "vbench_largest_drop": "0.0098 (pan seed 44, background consistency 0.9082 against 0.9180)",
        "cost_s_per_clip": 0.01,
    },
    "cells": {
        "device-on-off": "done: rows pass on head 15bb9b9ec960 (blx04)",
        "unchanged-cells": "done: fast stream clip and HyperFlow 8-step clip equal the base byte for byte",
        "push": "done: %s on origin/ltx-rt, %s, ttp push" % (s1[:12], t1),
        "sulphur-note": "done: one note per landing (%s)"
        % "; ".join(l for l in lines1 + lines2 if l.startswith("sulphur"))[:300],
        "p0c-build": "done: head e1004b93bcb6",
        "p0c-cpu-tests": "done: 190 pass on e1004b93bcb6",
        "p0c-device-on-off": "done: on arm passes P-1 to P-5 (blx04 job 055), key off equals the first commit byte for byte (blx04 job 080); rows made on head 1e107b01c3ec, which equals e1004b93bcb6 in product code",
        "p0c-checks": "done: ttp checks, 4 passed on e1004b93bcb6; the push ran its own checks",
        "p0c-review-cuts": "done: review tasks 1499, 1503 and 1504 passed; the six lean notes are task 1505's",
        "p0c-push": "done: %s on origin/ltx-rt, %s, ttp push" % (s2[:12], t2),
    },
    "tried": [
        {
            "title": "per-clip chroma ramp trim (first commit)",
            "outcome": "kept",
            "result": "colour against the clip's frame 0 within 0.997-1.016 (was 1.028-1.063), about 0.01 s a clip",
        },
        {
            "title": "picture-referenced gain, form p0c (second commit)",
            "outcome": "kept",
            "result": "colour against the start picture 0.988-1.009 (was 1.049-1.112); pan clips read 0.981-0.983 at frame 8",
        },
    ],
    "context_gaps": [],
    "followups": [
        {
            "title": "ErosMax colour trims: the other served lengths and shapes (5 s, 15 s, portrait, square)",
            "kind": "code",
            "spec": "Order: message id 3815 (ErosMax colours). The two trims on ltx-rt (keys MINIMAX_H3_CHROMA_RAMP_TRIM and "
            "MINIMAX_H3_CHROMA_PICTURE_REF) are listed only for ErosMax v1t two-pass start-picture clips at 10 s 1344x768. "
            "For each other served length and shape: pass lines written first, the ramp and frame-0 read on three seeds on "
            "blx04 through the broker, then the cell added to the list with its CPU tests, one device job on the exact head, "
            "an independent review and the landing on ltx-rt; sulphur told.",
        },
        {
            "title": "ErosMax picture gain on pan clips: background consistency reads lower on 3 of 4 pairs",
            "kind": "work",
            "spec": "VBench of task 1487 (rows: tt-project/t1487/vbench-rows.jsonl on branch "
            "ttp/t1487-erosmax-two-passes-per-clip-chroma-ramp-; NOTES.md table): with the picture gain "
            "(MINIMAX_H3_CHROMA_PICTURE_REF) the pan clips read 0.003, 0.005 and 0.010 lower on background consistency than "
            "their as-served twins (one pair of four over the 0.005 line; subject consistency and imaging quality do not "
            "move). Judge by eye and on device-rendered pan pairs (three seeds, key on against MINIMAX_H3_CHROMA_PICTURE_REF=0, "
            "same noise) whether the gain should be left out on clips whose colour changes by itself; pass lines first.",
        },
    ],
    "self_check": "The device rows are one scene and one seed (hedgehog, seed 44); the second commit's device rows were made on "
    "head 1e107b01c3ec, which stands for e1004b93bcb6 by the ast.dump proof of the changed pipeline files. The 7 CPU pairs of "
    "the VBench read are device clips with the picture gain applied afterwards on CPU (task 1494's clips), not renders of "
    "the landed head. One VBench pair misses the 0.005 line written first (pan seed 44, background consistency, 0.0098 "
    "under its twin) and 3 of 4 pan pairs lean lower: named in the notes, the chat message and a follow-up, not fixed. "
    "The first try of push 2 was refused by my own driver's check (grep -q under pipefail); the driver was fixed, the "
    "reviewed heads were not changed. /home/smarton/fasth3/data/t1487 (the device job outputs task 1494's rows name as "
    "sources) is removed; the VBench rows are kept in tt-project/t1487/vbench-rows.jsonl. Other lengths and shapes do not "
    "have the trims.",
}
print(message)
print("--- message %d characters; second commit %s" % (len(message), s2))
if not DRY:
    R = os.environ["TTP_RUN_DIR"]
    with open(os.path.join(R, "result.json.new"), "w") as f:
        json.dump(result, f, indent=1)
    os.rename(os.path.join(R, "result.json.new"), os.path.join(R, "result.json"))
    print("wrote", os.path.join(R, "result.json"))
