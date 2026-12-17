#!/usr/bin/env python3
"""Writes the hand-off of task 2055 from the records: `message` is TABLE.md's text.
  handoff2055.py RUN_DIR --cpu-line "<what the CPU rescore said>" [--waiting]"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--cpu-line", required=True)
ap.add_argument("--waiting", action="store_true")
a = ap.parse_args()
T = Path("/home/smarton/fasth3/tt-metal/tt-project/t2055")
P = "/home/smarton/fasth3/private/fast-recipes-table/"
table = (T / "TABLE.md").read_text()
JOB1 = "job 313 on blx04 through its broker, 22:36:59-22:42:29 PST 12-16, tree 0f426385c2fe, chip clock 1350"
JOB2 = "job 315 on blx04 through its broker, 22:44:32-22:51:45 PST 12-16, tree 0f426385c2fe, chip clock 1350, seeds 42-51"
r = {
    "status": "done",
    "summary": (
        "The speed-against-quality table of the ErosMax recipes is written (tt-project/t2055/TABLE.md, the same text in "
        "`message`): on today's serve-line tree 0f426385c2fe on blx04, 10 at once, 8 + 3 takes 14.03 s a clip, fast 3 + 1 "
        "6.73 s (1.27 s under 8.0 s) and 3 + 2 8.66 s (0.66 s over); single clip 13.66 / 6.48 / 8.34 s. "
        "None of fast 3 + 1, 3 + 2 or 3 + 2 with the colour step and the refine pass's sound holds every written line "
        "against 8 + 3 from the same noise on seeds 42-44: each misses detail and hair against the start picture on all "
        "seeds, luma in the first frames, loudness, the sound floor and the look; fast 3 + 1 loses the most detail (14 to "
        "22 under a bar of 1.0 at frames 0 and 8) and invents background lights; 3 + 2 loses about half of that at frames "
        "0 and 8 but misses last-frame PSNR on all seeds and VBench background_consistency (on both backends). " + a.cpu_line + " "
        "Pass lines were committed at 22:11:14 PST 12-16 (72637aba0cbb, local on fasth3-opt), before any clip. "
        "Nothing landed, nothing changed on serving; the look was a model's read of stills and frame sheets, not a "
        "person's."),
    "message": table,
    "no_push": "measurement, drivers, clips and notes only",
    "cells": {
        "same-noise-job": JOB1 + ": 8 + 3, fast 3 + 1, 3 + 2 and 3 + 2 + colour step + refine sound on seeds 42-44 from the "
                          "same noise; single clip 13.66 / 6.48 / 8.34 / 8.29 s",
        "rows-fast31": "MISS: detail and hair at frames 0, 8, 24, 120 on all seeds (detail at frame 0: -14.3 / -17.0 / -13.9 "
                       "against a bar of 1.0), luma at frames 0 and 8 on all seeds and frame 24 on seeds 43 and 44, last-frame "
                       "luma on all seeds, loudness +1.51 / +1.78 / +2.57 LU, still-quarter flicker seed 44 (5.73x), background "
                       "ratio seed 44 1.286 (limit 1.250), sound floor seed 43 +2.00 dB and seed 44 +4.77 dB, last-frame PSNR "
                       "seed 43 -0.76 dB; words 10 of 10",
        "rows-fast32": "MISS: detail and hair at frames 0, 8, 24, 120 (about half of 3 + 1's loss at frames 0 and 8), "
                       "last-frame PSNR -1.29 / -1.32 / -1.25 dB (bar 0.5), VBench background_consistency 0.9711 against a "
                       "bar of 0.9741 (device backend; 0.9711 on CPU too), loudness seed 43 +1.57 and seed 44 +3.42 LU, still-quarter flicker seed 44 (3.58x), "
                       "sound floor seed 44 +3.05 dB; with the colour step and the refine pass's sound: last-frame lines "
                       "pass, but head shift on seeds 42 and 43, background ratio seed 44 1.256, sound floor seed 43 +3.01 "
                       "and seed 44 +7.06 dB; words 10 of 10",
        "look": "MISS on all three (a model's read of stills, 2x crops and frame sheets): fast 3 + 1 invents background "
                "lights and objects (clear on seeds 42 and 44) and has streaky fingers (clear on seed 43, frame 72); 3 + 2 "
                "has smeared hands (clear on seed 44, frame 42) with a background comparable to 8 + 3's; with the colour "
                "step, background repaint clear on seed 42",
        "b10-web83": JOB2 + ": 14.03 s a clip to the end of device work, 14.10 s to the finished video; 1-minute load 120",
        "b10-fast31": JOB2 + ": 6.73 s a clip to the end of device work, 6.80 s to the finished video, 1.27 s under 8.0 s; "
                             "1-minute load 63",
        "b10-fast32": JOB2 + ": 8.66 s a clip to the end of device work, 8.73 s to the finished video, 0.66 s over 8.0 s; "
                             "1-minute load 68",
        "table": "tt-project/t2055/TABLE.md, built from the records by mktable2055.sh --cpu (271 lines, with the CPU rescore "
                 "of the near VBench lines); a copy in " + P,
    },
    "artifacts": [
        "/home/smarton/fasth3/tt-metal/tt-project/t2055/TABLE.md",
        P,
        P + "INDEX.txt",
        P + "LOOK.md",
        "/home/smarton/fasth3/tt-metal/tt-project/t2055/PASS-LINES.md (commit 72637aba0cbb, 22:11:14 PST 12-16, before any clip)",
        "/home/smarton/fasth3/data/t2055/read/ (judge files, per-seed tables, seconds, vb-cpu.md)",
        "blx04 broker job 313 (same noise, 22:36:59-22:42:29 PST 12-16) and job 315 (10 at once, 22:44:32-22:51:45 PST 12-16), "
        "tree 0f426385c2fe, chip clock 1350",
    ],
    "metrics": {
        "web83_b10_s_a_clip": 14.03, "fast31_b10_s_a_clip": 6.73, "fast32_b10_s_a_clip": 8.66,
        "web83_single_s": 13.66, "fast31_single_s": 6.48, "fast32_single_s": 8.34, "fast32r_single_s": 8.29,
        "fast31_gap_to_8_s": -1.27, "fast32_gap_to_8_s": 0.66, "web83_gap_to_8_s": 6.03,
        "recipes_holding_every_line": 0,
    },
    "tried": [
        {"title": "fast 3 + 1 Euler (the Fast checkbox, as served)", "outcome": "shelved",
         "result": "6.73 s a clip 10 at once (1.27 s under 8.0 s); misses detail, hair, luma, loudness, sound floor, background "
                   "ratio on seed 44 and the look: the user's choice, not a pass"},
        {"title": "3 + 2 Euler as the tree runs it", "outcome": "shelved",
         "result": "8.66 s a clip 10 at once (0.66 s over 8.0 s); misses about half of 3 + 1's detail loss, last-frame PSNR, "
                   "VBench background_consistency, loudness, sound floor on seed 44 and the look"},
        {"title": "3 + 2 Euler + colour step + the refine pass's sound", "outcome": "shelved",
         "result": "8.29 s single clip; last-frame lines pass, still misses detail, head shift, background, loudness, sound "
                   "floor and the look; not servable from request keys alone"},
    ],
    "context_gaps": [],
    "followups": [
        {"title": "ErosMax 4 + 1 and 5 + 1 Euler against the same written lines (fast 3 + 1 has 1.27 s of room under 8.0 s)",
         "spec": "Fast 3 + 1 stands at 6.73 s a clip 10 at once on blx04 (task #2055, tt-project/t2055/TABLE.md), 1.27 s under "
                 "8.0 s, and misses detail and hair against the start picture by 14 to 22 at frames 0 and 8. Its room is "
                 "worth one more small forward (4 + 1, about 7.4 s, estimate) or two (5 + 1, about 8.05 s, estimate). "
                 "Neither is likely to hold every written line (3 + 2 only halves 3 + 1's detail loss with a whole extra full "
                 "forward): the two rows only give the user more points to choose from, so drop this if he has chosen. "
                 "Render both from the same noise as task #2055's job 313 (seeds 42-44, the same request and keys, "
                 "MINIMAX_H3_LOWRES_STEPS=4 or 5, REFINE_STEPS=1, Euler) against 8 + 3 with the kit in tt-project/t2055/ "
                 "(run2055.sh, after2055.sh, judge2055.py, PASS-LINES.md unchanged), time each 10 at once, and add the two "
                 "rows to the table. blx04 through its broker, one job at a time, -t 600 at most. Nothing lands.\n"
                 "gap: clip time against the target (8.0 s for the 10 s clip, message id 3131); each open cut with seconds "
                 "per clip, measured or estimated; the gap left",
         "kind": "work"},
    ],
}
if a.waiting:
    r.update({"status": "waiting", "waiting_for": "the CPU rescore of two VBench lines (detached t2055-cpuvb on yyz2-d26u08)",
              "retry_after_s": 300, "wake_tier": "standard",
              "retry_when": "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check "
                            "/home/smarton/fasth3/tt-metal/tt-project/state/runs/8327/t2055-cpuvb.rc",
              "next_step": "tt-project/t2055/finish2055.sh, then read the CPU rows, fix the top table's cells if a near line "
                           "misses, tp-commit, obligation receipt, hand-off done with TABLE.md as message"})
    del r["message"]
out = Path(a.run_dir) / "result.json"
tmp = out.with_suffix(".json.tmp")
tmp.write_text(json.dumps(r, indent=1))
tmp.replace(out)
print("wrote", out, r["status"], "message chars", len(r.get("message", "")))
