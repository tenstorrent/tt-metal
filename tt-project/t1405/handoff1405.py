"""handoff1405.py (task 1405): writes the hand-off result.json of a run from handoff-message.md and the rows below.
Usage: handoff1405.py <run dir>. Every figure is copied from the posted notes under notes/ and the section files."""
import json
import os
import sys

T = "/home/smarton/fasth3/tt-metal/tt-project/t1405"
P = "/home/smarton/fasth3/private/blur-textonly"
A = "https://github.com/tenstorrent/tt-metal/commit/f0920c13c0670a170ab52df4b971500092d69205"
run = sys.argv[1]
msg = open(T + "/handoff-message.md").read().strip() + "\n"

summary = (
    "Part A landed on ltx-rt as f0920c13c067 (04:31 PST 12-06): the two-pass text-only defaults hold only at scale 2/3 with the "
    "learned upscaler; test file 149 passed, review pass, head test blx04 job 267 with 9 of 9 compared clips equal by hash and the "
    "off-scale request keeping its picture. Part B: all 8 length rows (ErosMax and Mystic 8 + 3 at 4, 6, 8, 15 s, 2 seeds) are "
    "posted; ErosMax misses its rule at 4, 6 and 8 s by leaves flicker +4.8% to +5.9% (about 0.014 grey levels, inside the seed "
    "spread) and nothing was narrowed, by the coordinator's decision of 05:15 PST; the unpushed narrowing commit f1bfedcc79a4 is "
    "kept as local tag archive/t1405-lengths-narrowing; sulphur got the ErosMax rows (note 8907db5615a72c7e). Part C: Mystic as "
    "served (one pass of 4 Euler forwards, 3 seeds, blx04 job 276) MISSES with text alone: on the orbit scene frame 120 is 3.02 "
    "grey levels darker than the picture arm (2.0 allowed, 0 of 3 seeds pass) and background kept is 0.265 against 0.285; on the "
    "hedgehog the numbers hold but the look finds faults only text alone has on seeds 42 and 44; dynamic_degree holds 1.00 against "
    "1.00. No cell commit and no note to sulphur for part C: the coordinator decides (my pick: leave the picture in the prompt for "
    "Mystic one pass). The Mystic 8 + 3 default already in the tree passes at 6 s and holds by numbers at 4, 8 and 15 s; its off "
    "switch stays MINIMAX_H3_PROMPT_KEYFRAMES=1, so no default-on follow-up is needed. Nothing of this task still runs; the "
    "worktree sits on the task branch at f0920c13c067, equal to the landed commit."
)

cells = {
    "code-A": "landed: " + A,
    "cpu-tests-A": "test_lowres_steps_minimax_h3.py 149 passed through fasth3-cpu; the 6 new rows fail on base 4179135b06b9",
    "head-test-A": "blx04 job 267 on f0920c13c067: 9 of 9 compared clips EQUAL by crc32 and latent hash (6 required among them); "
                   "NARROW ex4-10-nu-s43 keeps the picture in the prompt (tt-project/t1405/evidence/head-h2-SPOT.txt)",
    "landed-A": "f0920c13c067 on origin/ltx-rt, 04:31 PST 12-06; an ancestor of the tip 71afe9c2c8b1; landed note posted 04:31 PST",
    "note-sulphur-A": "sent (tt-project/t1405/notes/sulphur-a.txt); sulphur's reply 629c4338bed092d8: nothing it serves changes",
    "rule-first": "RULE-LENGTHS.txt sha256 414b40624a75..., written 03:13:58 PST before any clip; note ROWS lengths-rule 03:14 PST",
    "erosmax-15s": "OPEN (L1-L4 hold): kept 0.5390 vs 0.1940; fur -27.4%, sign text -29.9%, leaves -58.0%; 25.24 / 24.74 s; job 271",
    "erosmax-4s": "MISS (L4): kept 0.8650 vs 0.8685; fur -7.3%, sign text -1.8%, leaves +5.2%; 7.21 / 8.65 s; job 271",
    "erosmax-8s": "MISS (L4): kept 0.8550 vs 0.8565; fur -7.8%, sign text -3.6%, leaves +4.8%; 10.95 / 10.46 s; job 271",
    "erosmax-6s": "MISS (L3, L4): kept 0.8595 vs 0.8535; fur -21.7%, sign text +3.5%, leaves +5.9%; 9.23 / 9.23 s; job 271",
    "mystic-15s": "OPEN (L1-L4 hold): kept 0.2180 vs 0.1820; fur -22.3%, sign text -27.3%, leaves -27.1%; 25.19 / 25.05 s; job 273",
    "mystic-4s": "OPEN (L1-L4 hold): kept 0.8725 vs 0.5490; fur -69.9%, sign text -91.8%, leaves -93.6%; 7.33 / 7.03 s; job 273",
    "mystic-8s": "OPEN (L1-L4 hold; look: faults only text alone has on s42 and s43): kept 0.6770 vs 0.5390; fur -30.9%, sign text "
                 "-10.0%, leaves -21.7%; 11.25 / 10.69 s; job 273",
    "mystic-6s": "PASSES: kept 0.8550 vs 0.5975; fur -59.0%, sign text -70.5%, leaves -85.7%; 9.21 / 9.33 s; job 273",
    "pairs": P + "/lengths/pairs/ (16 mp4) and " + P + "/mystic4/pairs/ (6 mp4); picture in prompt left, text alone right",
    "narrowing": "decided: nothing narrowed (coordinator's decision of 05:15 PST 12-06); f1bfedcc79a4 unpushed, local tag "
                 "archive/t1405-lengths-narrowing; note lengths-decision-applied 05:39 PST",
    "lengths-decision-applied": "applied: no narrowing commit pushed; branch back at f0920c13c067; note lengths-decision-applied "
                                "05:39 PST; the 04:47 PST ErosMax rows' 'narrowing commit follows' is superseded there",
    "note-sulphur-lengths": "note 8907db5615a72c7e sent 05:40 PST (tt-project/t1405/notes/sulphur-lengths.txt); ROWS sulphur-note "
                            "lengths erosmax",
    "mystic4-served-shape": "ROWS mystic4-served-shape 04:01 PST: ltx-server github/main b95356c60, ltx_server/h3.py:546-552, one "
                            "pass, steps 4 / 8 / full, no Mystic entry in TWO_PASS_SHAPES",
    "mystic4-rule": "ROWS mystic4-rule 04:07 PST: RULE-MYSTIC4.txt, first 110 lines sha256 76e8ae820de0...; two dated additions "
                    "(04:14 and 04:16 PST) before any part C clip; file now sha256 337d4ec45ebf...",
    "mystic4-hedgehog": "ROWS mystic4 hedgehog 05:43 PST: H1-H6 hold (kept 0.3040 vs 0.2100; fur -30.1%, sign text -8.9%, leaves "
                        "-38.2%; luma at f120 -4.90 vs -8.33); look: faults only text alone has on s42 and s44 = MISS for a landing",
    "mystic4-orbit": "ROWS mystic4 orbit 05:43 PST: MISS: (a) luma at f120 -15.057 vs -12.040 (-3.017, 2.0 allowed, 0 of 3 seeds); "
                     "(d) kept 0.265 vs 0.285; (b), (c), (e), (g) hold",
    "mystic4-motion": "ROWS mystic4-motion 05:50 PST: dynamic_degree 1.0000 vs 1.0000, line (f) holds (" + P + "/mystic4/ROWS-motion.txt)",
    "mystic4-landing": "decided by the rule: MISS, so no cell commit, no head test, no note to sulphur (C5); the coordinator decides",
    "hand-off": "this result.json; tt-project/t1405/handoff-message.md",
}

tried = [
    {"title": "A: two-pass text-only cells keyed on the small pass's scale (2/3) and upscaler (learned)", "outcome": "kept",
     "result": "landed as f0920c13c067; 149 CPU tests pass; head test job 267 9 of 9 clips equal by hash"},
    {"title": "B: giving ErosMax 8 + 3 at 4, 6 and 8 s the picture back in the prompt (commit f1bfedcc79a4, local tag "
              "archive/t1405-lengths-narrowing, never pushed)", "outcome": "rejected",
     "result": "rejected by the coordinator's decision of 05:15 PST 12-06: the misses are L4 leaves flicker +5.2% / +5.9% / +4.8% "
               "(about 0.014 grey levels; 6 s also L3 +3.5%), inside the picture arm's seed spread, with fur flicker 7.3% / 21.7% "
               "/ 7.8% lower, background kept the same and the look nearly identical"},
    {"title": "B: ErosMax 8 + 3 text alone at 15 s", "outcome": "kept",
     "result": "kept 0.539 against 0.194; flicker 27% to 58% lower; OPEN by the rule's letter only"},
    {"title": "B: Mystic 8 + 3 text alone at 4, 6, 8, 15 s (the tree's cell; no served request reaches it)", "outcome": "kept",
     "result": "L1-L4 hold at every length (kept 0.87 / 0.86 / 0.68 / 0.22 against 0.55 / 0.60 / 0.54 / 0.18); 6 s passes, the "
               "others OPEN by the look; no narrowing commit, the coordinator decides"},
    {"title": "C: text-only cell for Mystic as served (one pass of 4 Euler forwards, 10 s 1344x768)", "outcome": "rejected",
     "result": "MISS: orbit luma at f120 -3.017 grey levels against the picture arm (2.0 allowed, 0 of 3 seeds), kept 0.265 vs "
               "0.285; hedgehog numbers hold but the look finds faults only text alone has on s42 and s44; not landed"},
]

followups = [
    {"title": "decide: Mystic text-only cells after task 1405's rows (one pass of 4: MISS; tree's 8 + 3 at 4, 8, 15 s: OPEN)",
     "spec": "Decision for the coordinator, no device work. (1) Mystic one pass of 4 (as served): text alone MISSES RULE-MYSTIC4 "
             "(ROWS mystic4 orbit, ROWS mystic4 hedgehog, ROWS mystic4-motion of task 1405, 05:43-05:50 PST 12-06). Worker's pick: "
             "no change, the picture stays in the prompt. (2) The tree's Mystic 8 + 3 text-only default at 4, 8 and 15 s is OPEN by "
             "RULE-LENGTHS (numbers hold; at 8 s the look finds faults only text alone has: s42 a small grey object behind the "
             "hedgehog at frame 96 and the left-hand flowers lost, s43 a '$' on the price card from frame 96). No served request "
             "reaches this cell (serving runs Mystic in one pass). Worker's pick: keep it. Pairs: " + P + "/lengths/pairs/ and "
             + P + "/mystic4/pairs/. If (2) is to be narrowed, the pattern is the unpushed commit f1bfedcc79a4 (local tag "
             "archive/t1405-lengths-narrowing in /home/smarton/fasth3/tt-metal)."},
]

metrics = {
    "landed_commit": "f0920c13c067",
    "cpu_tests_passed": 149,
    "head_test_job": 267,
    "head_test_clips_equal": "9 of 9",
    "erosmax_leaves_flicker_text_vs_picture_4_6_8_15s": "+5.2% / +5.9% / +4.8% / -58.0%",
    "erosmax_kept_text_vs_picture_15s": "0.539 / 0.194",
    "mystic_kept_text_vs_picture_4_6_8_15s": "0.873/0.549, 0.855/0.598, 0.677/0.539, 0.218/0.182",
    "mystic4_orbit_luma_f120_text_vs_picture": "-15.057 / -12.040",
    "mystic4_orbit_kept_text_vs_picture": "0.265 / 0.285",
    "mystic4_hedgehog_kept_text_vs_picture": "0.304 / 0.210",
    "mystic4_dynamic_degree_text_vs_picture": "1.0000 / 1.0000",
    "first_last_3plus1_text_alone_10s_seconds": 6.909,
    "blx04_jobs": "267 (head test), 271 (ErosMax lengths), 273 (Mystic lengths), 276 (part C)",
    "exabox_jobs": "259706 bh-glx-110-a08u14 05:22:01-05:44:58 PST; 259709 bh-glx-110-a02u14 05:26:19-05:49:08 PST; CPU only, "
                   "both COMPLETED, VBench dynamic_degree of 3 clips each; nothing of ours runs there",
}

artifacts = [
    A,
    P + "/lengths/TABLE-LENGTHS.txt",
    P + "/lengths/pairs/",
    P + "/lengths/RULE-LENGTHS.txt",
    P + "/lengths/sections/",
    P + "/lengths/look/",
    P + "/mystic4/RULE-MYSTIC4.txt",
    P + "/mystic4/RULE-MYSTIC4.sha256",
    P + "/mystic4/pairs/",
    P + "/mystic4/sections/",
    P + "/mystic4/look/",
    P + "/mystic4/ROWS-motion.txt",
    T + "/handoff-message.md",
    T + "/notes/",
    T + "/evidence/head-h2-SPOT.txt",
    T + "/STATE.md",
]

context_gaps = [
    "Run 5052 timed out without a hand-off; this run rebuilt the state from disk (STATE.md, notes, progress.md).",
    "The spec's sources: line asks for the base model's official repo and primary papers; task 1385's sources record could not be "
    "found in its task record or tt-project/t1385/*.md, and they were not re-read (no model math changed here).",
    "The Mystic page on civitai answers 403 without a login; nothing is reported from it.",
    "The ErosMax rule as written (3% on flicker) is tighter than the picture arm's own seed spread at 4, 6 and 8 s; a rule with a "
    "noise floor would have spared the narrowing commit the coordinator then rejected.",
    "Outside the task folders (paths only): read /home/smarton/sulphur/ltx-server (git show and the remote URL, read-only); wrote "
    "under /home/smarton/fasth3/data/t1405 (ledger entry #7551 on blx04, about 30.6 GB, ends 2026-12-13 03:40 PST) and "
    "/home/smarton/fasth3/private/blur-textonly/{lengths,mystic4}; run 5052 used /tmp/rv5052 as review scratch and read "
    "/home/smarton/.tt-project/checks-env and tt-project/t1385/ponytail-4179135b06b9.json; exabox only through fasth3-score over "
    "the shared connection. Run 5052's 'checks1405: gone without an exit code' wake was harmless: the landing had already passed.",
]

res = {
    "status": "done",
    "outcome": "landed",
    "summary": summary,
    "message": msg,
    "cells": cells,
    "tried": tried,
    "followups": followups,
    "metrics": metrics,
    "artifacts": artifacts,
    "context_gaps": context_gaps,
}
out = os.path.join(run, "result.json")
tmp = out + ".tmp"
with open(tmp, "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
    f.write("\n")
os.replace(tmp, out)
print("wrote", out, os.path.getsize(out), "bytes; message", len(msg), "chars; cells", len(cells))
