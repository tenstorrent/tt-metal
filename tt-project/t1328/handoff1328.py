#!/usr/bin/env python3
"""Task 1328: build the proposal (R/PROPOSAL.txt) and the hand-off (result.json) of run 4860.

  handoff1328.py <result folder> <run folder> [waiting]

Reads <result>/LOOK.txt (the AI look per seed, part (a) of the 07:25 PST settlement), <result>/REGRID-VERDICT.txt
(the regrid-4 lines) and <result>/VB10.txt (the 10-seed VBench line, optional). The numbers below are copied from
TABLE-H10.txt, TABLE-SHARP2P.txt, JUMP.txt and task #1324's table.txt (STREAM PAIR part 4).
"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1])
RUN = Path(sys.argv[2])
WAITING = len(sys.argv) > 3 and sys.argv[3] == "waiting"


def part(name, default):
    p = R / name
    return p.read_text().strip() if p.exists() and p.stat().st_size else default


LOOK = part("LOOK.txt", "AI look: not done.")
REGRID = part("REGRID-VERDICT.txt", "regrid-4: table not built yet.")
VB10 = part("VB10.txt", "VBench on the 10 seeds is still scoring; on seeds 44 and 42 the cut is within 0.002 of served "
            "(subject / background / imaging 0.9778 / 0.9865 / 0.7868 against 0.9782 / 0.9864 / 0.7870 on seed 44). "
            "It cannot change the verdict.")

SEEDS = """seed | fur detail 8/24/120 served -> cut | fur flicker | head travel px | step at frames 1-2 px
42   | 1.21/1.16/1.48 -> 1.24/1.31/1.49   | 1.09 -> 0.95 | 38.6 -> 33.5 better | 12.4 -> 11.4
43   | 1.29/1.36/1.23 -> 1.28/1.58/1.43   | 1.08 -> 1.40 | 24.2 -> 28.2 worse  |  8.5 ->  7.3
44   | 0.93/1.30/1.23 -> 1.04/1.69/1.68   | 1.10 -> 1.18 | 14.9 -> 26.4 worse  |  1.0 ->  1.4
45   | 0.91/1.22/1.24 -> 1.11/1.42/1.63   | 1.51 -> 1.56 | 16.3 -> 24.1 worse  |  4.1 ->  8.1 *
46   | 1.09/1.51/1.49 -> 1.14/1.69/1.44   | 1.00 -> 1.35 | 24.3 -> 23.3 same   |  2.2 ->  3.2
47   | 1.09/1.24/1.28 -> 1.25/1.29/1.58   | 0.78 -> 1.05 | 27.0 -> 23.0 better |  2.0 ->  5.0 *
48   | 1.01/1.23/1.33 -> 1.14/1.38/1.67   | 0.93 -> 1.21 | 24.3 -> 31.4 worse  |  1.0 ->  5.0 *
49   | 1.11/1.30/1.38 -> 1.29/1.61/1.75   | 0.88 -> 1.05 | 30.6 -> 25.0 better |  1.0 ->  1.0
50   | 1.00/1.28/1.20 -> 1.17/1.41/1.42   | 1.18 -> 0.98 | 35.5 -> 37.7 worse  |  4.5 ->  6.3 *
51   | 0.96/1.30/1.25 -> 1.20/1.32/1.42   | 1.23 -> 1.23 | 19.1 -> 26.2 worse  |  5.0 ->  2.0
mean | 1.06/1.29/1.31 -> 1.19/1.47/1.55   | 1.08 -> 1.20 | median +3.1         | * = counted by my rule line"""

KEYS = ("MINIMAX_H3_LOWRES_STEPS=3, MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned, "
        "MINIMAX_H3_REFINE_STEPS=1, MINIMAX_H3_SAMPLER=euler; load key MINIMAX_H3_LOWRES_UPSCALER = "
        "/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors (364309088 bytes, sha256 e45171c819d6...defe4e9); "
        "optional H3_VAE_TILE_OVERLAP=32")

P = "/home/smarton/fasth3/private/stream-2pass"

MESSAGE = f"""Two passes 3 small + 1 full (Euler) on ErosMax stream clips: not handed to sulphur. It reaches the speed target, but it adds shimmer on the fur and moves the head more than the served clip. Nothing changed in the tree or on any serving box.

Speed (10 s 1344x768 first+last-frame clip, on the device, blx04):
- as served, one pass 4 forwards: 9.97 s. Gap to the 8.0 s target: 2.0 s.
- 3 small + 1 full, Euler: 7.10 s (0.9 s under the target); with VAE overlap 32: 6.95 s.
- 3 small + 1 full, LCM: 7.53 s (worse on the head row than Euler).
It is the only measured cut that gets under 8.0 s, so the gap stays 2.0 s until it clears.

Gate on 10 seeds (42-51, same noise, served against the cut; blx04 job 738 of task #1324):
1. Fur detail at frames 8 / 24 / 120, raw export: 1.06 / 1.29 / 1.31 -> 1.19 / 1.47 / 1.55. Holds (sharper). With serving's sharpen: 1.76 / 2.12 / 2.19 -> 1.98 / 2.49 / 2.66. Holds.
2. Still-pixel flicker in the fur window: 1.078 -> 1.196 (+10.9%) raw, 1.134 -> 1.259 (+11.0%) sharpened, higher on 7 of 10 seeds. FAILS (line: under +3%). Whole frame: 1.016 -> 0.911 (-10.3%), holds.
3. Brightness against the start picture at 8 / 24 / 120: -5.94 / -6.41 / -7.30 -> -5.59 / -5.88 / -6.59 grey levels. Holds.
4. Background: the camera is still, so the tool gives no verdict; nothing swims by it. Its motion ratio cut / served is 0.78-1.44, above 1.2 on seeds 46 and 51.
5. {VB10}
Head travel in the first frames (task #1324's row): worse on 6 seeds, better on 3, same on 1, median +3.1 px. Miss.
Pose step at frames 1-2, both counts: 0 of 10 by task #1324's rule; 4 of 10 (seeds 45, 47, 48, 50) by my rule line (3 px or more and over 1 px above served).
{LOOK}

For scale: TT Console LightX2V reads fur detail 2.39 / 2.45 / 2.31 and fur flicker 0.89 / 2.83 / 2.50 (seeds 44 / 42 / 43) on the same window. The cut's fur flicker rises about as much as its fur detail (+11% against +12 to +18%), and stays under Console's mean of 2.07. That is a reading, not a pass: the line was written before the rows were read.

Per seed (raw export, fur window):
```
{SEEDS}
```

Keys of the cut (not sent): {KEYS}.

Sharpen rows (serving's unsharp 5:5:0.5): the sharpen multiplies the detail number by 1.6-1.85 on every shape and costs flicker x1.3 on the whole frame, x1.15-1.2 on the fur. No shape of ours reaches Console's fur line (2.09 / 2.15 / 2.01) on the raw export. Web two passes 4 + 3 LCM: whole frame 1.09 / 1.23 / 1.18 plain (under the line 1.20 / 1.32 / 1.22), 1.85 / 2.11 / 1.98 sharpened (on the line, all three seeds), flicker x0.71-0.77 of the served sharpened clip. 8 + 3 LCM seed 44: 1.23 / 1.27 / 1.51 plain, 2.12 / 2.20 / 2.65 sharpened. 8 + 3 Euler seed 42: under the line plain, on it sharpened, sign flicker high (1.82). These rows went to sulphur at 07:25 PST (note 7a6a7c82227201e4): keep the sharpen on, and it is not a fix.

{REGRID}

Not run: the second scene (it was to run only after the gate cleared).

What I changed for your "pass everything without my word": no rule and nothing in the tree. The cut stays off because it fails your own line "no added shimmer", not because it waits for a yes. The fix of the small pass (fur flicker, head travel) and the re-gate are filed as the next task and need no word from you.

Files on blx04, folder {P}:
- pairs, served left, cut right, labelled: pairs/H31e-s42.mp4 ... H31e-s51.mp4 (seeds 45, 47, 48, 50 among them); LCM: pairs/H31l-s<seed>.mp4
- sheets, served on top, cut below: sheets/pose-s45.jpg, pose-s47.jpg, pose-s48.jpg, pose-s50.jpg (frames 0-11) and sheets/look-s<seed>.jpg (head at 2x, frames 0-3)
- tables: TABLE-H10.txt (the gate), TABLE-SHARP2P.txt (sharpen), TABLE-REGRID.txt, JUMP.txt; rules: RULE-SHARP2P.txt
Who looked at clips: an AI only (frame sheets). No person has looked."""

SUMMARY = ("3 small + 1 full Euler on ErosMax stream clips was not handed to sulphur: on task #1324's 10 seeds the gate "
           "(rule line D7) fails on fur-window still-pixel flicker (+10.9% raw, +11.0% sharpened against a 3% line), "
           "and the head-travel row is a miss (worse on 6 of 10 seeds, median +3.1 px). Fur detail, brightness and "
           "whole-frame flicker hold; background gives no verdict (still camera). The cut measures 7.10 s against "
           "9.97 s as served (target 8.0 s), so the gap stays 2.0 s. regrid-4 (blx04 job 761): same seconds as "
           "served and no arm is a candidate by line D6. Sharpen rows went to sulphur (note 7a6a7c82227201e4). "
           "No tree change; the proposal with pairs, sheets and the per-seed table is the message.")

res = {
    "status": "waiting" if WAITING else "done",
    "summary": SUMMARY,
    "message": MESSAGE,
    "outcome": "shelved",
    "no_push": "rows, pairs, sheets and notes only; no tree change",
    "artifacts": [f"{P}/PROPOSAL.txt", f"{P}/TABLE-H10.txt", f"{P}/TABLE-SHARP2P.txt", f"{P}/TABLE-REGRID.txt",
                  f"{P}/RULE-SHARP2P.txt", f"{P}/JUMP.txt", f"{P}/NOTE-SULPHUR.txt", f"{P}/pairs/", f"{P}/sheets/",
                  "/home/smarton/fasth3/tt-metal/tt-project/t1328/NOTES.md"],
    "metrics": {
        "clip_s_served": 9.97, "clip_s_3p1_euler": 7.10, "clip_s_3p1_lcm": 7.53, "clip_s_3p1_overlap32": 6.95,
        "target_s": 8.0, "gap_s_as_served": 1.97,
        "fur_detail_raw_served_8_24_120": "1.06/1.29/1.31", "fur_detail_raw_cut_8_24_120": "1.19/1.47/1.55",
        "fur_flicker_raw_pct": 10.9, "fur_flicker_sharp_pct": 11.0, "whole_flicker_raw_pct": -10.3,
        "head_travel_worse_seeds": 6, "head_travel_median_px": 3.1,
        "pose_count_task1324": "0 of 10", "pose_count_D5e": "4 of 10 (45, 47, 48, 50)",
        "gate_D7": "FAIL (fur-window flicker)", "regrid4_clip_s": "9.97-10.24 (served 10.06-10.24 in the same job)",
    },
    "cells": {
        "sharp-rows": "step A, sharpened stream export, seeds 44 and 42: 3+1 LCM PASS, overlap 32 + 3+1 LCM PASS, "
                      "3+1 Euler PASS (seed 44 detail 1.48/1.76/1.71 against 1.36/1.38/1.28, sign flicker x0.90, "
                      "leaves x1.01); sharpen = detail x1.6-1.85, flicker x1.3 whole frame; rows sent to sulphur "
                      "(note 7a6a7c82227201e4)",
        "web2p-4p3-sharp": "4+3 LCM, seeds 44/42/43: plain 1.09/1.23/1.18 under the line 1.20/1.32/1.22, sharpened "
                           "1.85/2.11/1.98, 1.96/2.04/2.01, 2.00/2.04/2.11 on the line; sharpened flicker x1.29-1.31 "
                           "over plain, x0.71-0.77 of served sharpened; fur raw under Console's blur line",
        "web2p-8p3-sharp": "8+3 LCM seed 44: plain 1.23/1.27/1.51 (under at 24), sharpened 2.12/2.20/2.65 on the line, "
                           "flicker x1.31-1.32 over plain; 8+3 Euler seed 42: plain under at 8/24/120, sharpened "
                           "1.91/1.93/1.71 on the line, sign flicker 1.817",
        "head-10seed": "task #1324, 10 seeds: head travel worse on 6, better on 3, same on 1, median +3.1 px (MISS); "
                       "pose step 0 of 10 by task #1324's rule, 4 of 10 by line D5 (e) (seeds 45, 47, 48, 50); gate D7: "
                       "fur detail holds (+0.13/+0.18/+0.24 raw, +0.22/+0.38/+0.47 sharp), fur-window flicker FAILS "
                       "(+10.9% raw, +11.0% sharp), whole-frame flicker -10.3%, brightness holds, background no "
                       "verdict, VBench pending",
        "handover": "not sent, by rule: gate D7 fails (fur-window flicker) and the head row is a miss; the proposal "
                    "with pairs, sheets and the per-seed table is the message",
        "regrid-4": REGRID,
    },
    "cells_unrunnable": {
        "second-scene": "by rule: step C runs only after the 10-seed gate clears; it did not",
        "olderos": "dropped by the coordinator's later cells line (no old Eros arm)",
    },
    "tried": [
        {"title": "two passes 3 small + 1 full, Euler, on stream clips", "outcome": "shelved",
         "result": "7.10 s against 9.97 s (target 8.0 s); gate fails on fur-window flicker +10.9%, head travel worse "
                   "on 6 of 10 seeds"},
        {"title": "two passes 3 small + 1 full, LCM", "outcome": "rejected",
         "result": "7.53 s; head travel worse on 7 of 10, median +4.8 px; pose jump on seed 44; softer than served "
                   "on the fur at frame 8, seed 44"},
        {"title": "VAE tile overlap 32 on top of 3 + 1", "outcome": "shelved",
         "result": "6.95 s; step A rows pass; waits with the cut"},
        {"title": "regrid-4: one pass, 4 Euler forwards on a grid ending at 0.35 (ga) or 0.28 (gb)",
         "outcome": "rejected", "result": "same seconds as served; fur at frame 8 not lifted (mean -0.13 / -0.17), "
                                          "fur flicker higher; not a candidate by line D6"},
        {"title": "serving's sharpen as a fix for blur on two-pass shapes", "outcome": "rejected",
         "result": "detail number x1.6-1.85 but background edges, not strands; flicker x1.3; no shape reaches "
                   "Console's fur line raw"},
    ],
    "notes": [
        "changed for user msg 3227 / 3231 ('pass everything without my word'): no rule and nothing in the tree; the "
        "proposal no longer waits for a yes: the cut stays off because it fails the order's own line 'no added "
        "shimmer' (gate D7) and the fix with its re-gate is filed as a follow-up that needs no word from the user",
        "VBench row (5) of the gate: 2 of 20 rows in at 07:57 PST; detached job h10_1328 of run 4826 rebuilds "
        "TABLE-H10.txt when the list ends (marker log/done.h10); it cannot change the verdict",
        "who looked at clips: an AI only (frame sheets, mine and the chat agent's); no person",
        "sulphur note 7a6a7c82227201e4 (sharpen rows) was sent by run 4826 and not sent again; no notify sent; "
        "nothing sent to sulphur for regrid-4 or for the cut's keys",
        "blx04 jobs of this task: 761 (regrid-4, 235 s, exit 0); the 10-seed clips are task #1324's job 738 (read only)",
        "machine ledger entries 7378, 7390, 7395 stay open: data under /home/smarton/fasth3/data/t1328 kept until "
        "2026-12-12; eu/*.yuv removed; /home/smarton/chat-run/perframe.py read only, hash unchanged",
    ],
    "context_gaps": [
        "whether the 3% fur-window flicker line should be read against the rise in fur detail (the cut is 12-18% "
        "sharper on the fur and flickers 11% more); the rule as written decides here",
    ],
    "followups": [
        {"title": "Stream clips: cut the fur-window flicker and head travel of two passes 3 small + 1 full Euler, "
                  "then re-gate on 10 seeds",
         "spec": "urgent: order o497 (user msg 3131, 3227, 3231): 8.0 s or less on the device for the 10 s "
                 "first+last-frame ErosMax stream clip, no added shimmer. task #1328 found 3 small + 1 full Euler at "
                 "7.10 s against 9.97 s as served, but its gate (rule line D7 in "
                 "/home/smarton/fasth3/private/stream-2pass/RULE-SHARP2P.txt, table TABLE-H10.txt there) fails on "
                 "fur-window still-pixel flicker (+10.9% raw, +11.0% sharpened, line 3%) and task #1324's head-travel "
                 "row is a miss (worse on 6 of 10 seeds, median +3.1 px; table "
                 "/home/smarton/fasth3/private/head-dip-rate/table.txt). Arms to try on blx04 through the broker "
                 "(600 s jobs, never 1200), hedgehog ex4 first+last-frame, seeds 44, 42, 43 first, same noise, served "
                 "one pass 4 Euler as the base: (a) the full forward's start noise level lowered and raised one "
                 "notch (less re-noise should cut fur flicker; watch fur detail), (b) the head-dip fix task #1324 "
                 "names applied to the small pass, (c) 3 small + 1 full with the start and last pictures re-encoded "
                 "at full size for the full forward if the tree upsamples them today. Per arm: seconds per clip "
                 "(block order, fasth3_ab.py), fur detail raw and sharpened at 8/24/120 (window 100,330,320,240, "
                 "margin 16), fur-window and whole-frame still-pixel flicker, brightness, head travel and the "
                 "frame 1-2 step (tt-project/t1328/jump1328.py). An arm that holds all five rows of D7 on 3 seeds "
                 "runs task #1324's 10 seeds (42-51) and, when it holds there too with head travel not worse than "
                 "served, a second first+last-frame scene with camera motion (seeds 44, 42) for the background "
                 "row; then the keys go to sulphur with the rows. gap: clip time against the target (8.0 s for the "
                 "stream clip; 3.7 s for the 10 s clip); each open cut with seconds per clip, measured or "
                 "estimated; the gap left. Nothing changes on a serving box."},
    ],
}
if WAITING:
    res["waiting_for"] = "the regrid table and the pose sheets (CPU queue on blx04)"
    res["retry_when"] = (f"test -e {P}/log/done.regrid -o -e {P}/log/failed.regrid")
    res["retry_after_s"] = 300
    res["wake_tier"] = "standard"
(R / "PROPOSAL.txt").write_text(MESSAGE + "\n")
RUN.mkdir(parents=True, exist_ok=True)
tmp = RUN / "result.json.tmp"
tmp.write_text(json.dumps(res, indent=1))
tmp.rename(RUN / "result.json")
print("message chars", len(MESSAGE), "status", res["status"])
