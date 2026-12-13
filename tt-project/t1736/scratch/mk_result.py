#!/usr/bin/env python3
"""Write result.json of task 1736's run: mk_result.py <run dir> <status> <extra json file or ->. Text kept here so a later run edits one place."""
import json
import pathlib
import sys

run, status, extra = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
X = json.loads(pathlib.Path(extra).read_text()) if extra != "-" else {}
T = "https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t"
t = lambda n: f"[task #{n}]({T}{n})"
d_fl = X.get("d_fl", "first+last: table pending")
s_fl = X.get("s_fl", "first+last: table pending")
table = f"""| | The author's Flash (Parshwa) | Ours (ltx-rt a03c58046a92 on yyz2-d35u02, seeds 42 / 43 / 44) |
|---|---|---|
| Settings | 1344x768, 243 frames (10 s), 6 forwards; SOL on every block of all 6 forwards, tau 1.25 as relayed (his code default is 1.0) | same size, frames and forwards; stock runs full attention on all 6 |
| Clock | 1 untimed call, then the median of 3; text encode to decode, export outside | the same span, per seed, export (0.2-0.3 s) outside |
| Text 10 s | 10.44 s SOL, 13.54 s dense | stock 13.99 / 13.94 / 14.04 s; his setting on all 6 forwards 9.35 / 9.38 / 9.56 s; first forward dense 10.07 / 10.11 / 10.26 s |
| First+last 10 s | 12.87 s SOL, 15.22 s dense | stock 14.93 / 14.63 / 15.06 s; his setting on all 6 forwards 11.11 / 10.80 / 11.21 s; first forward dense 11.39 / 11.42 / 11.75 s |
| Our LoFi against his SOL | block-sparse attention | different: LoFi keeps every token pair and lowers the multiply precision. His method is in our tree as H3_SOL_ATTN |
| Gap by stage, dense (ours / his) | | text encode 0.20 / 0.16, set-up 0.12 / 0.21, six forwards 12.35 / 12.25, video decode 1.38 / 1.41, audio decode 0.06 / 0.43: 14.12 / 14.47 s |
| Picture lines, his setting on all 6 | | text: misses on 3 of 3 seeds, another sample of the prompt and VBench imaging under stock's range on every seed (0.550 / 0.568 / 0.605 against 0.636 / 0.740 / 0.699); {s_fl} |
| Picture lines, first forward dense | | text: keeps stock's scene on 3 of 3 seeds, misses three lines on one seed each (background swim +28 % and flicker +5 % on seed 44, edge sharpness at frame 120 -4 % on seed 42); {d_fl} |
| What serving his number takes | | {X.get("takes", "the first forward dense and his setting on forwards 2-6 is under his number on both job kinds; a preset is the coordinator's to queue, no default changed here")} |"""
lines = [
    "Parshwa's speed: 10.44 s for the 10 s text clip with SOL (13.54 s dense) and 12.87 s for first+last (15.22 s dense). Our tree with his setting on all 6 forwards renders text in 9.35-9.56 s and first+last in 10.80-11.21 s; with the first forward dense 10.07-10.26 s and 11.39-11.75 s; stock 13.94-14.04 s and 14.63-15.06 s.",
    X.get("verdict", "His setting on all 6 forwards draws another picture than stock from the same noise and loses VBench imaging on every text seed; that loss is the picture, not the faster camera (on frames where both clips move alike: 0.550 against 0.639 on seed 42, 0.593 against 0.687 on seed 44). The first forward decides the scene: with it dense the scene is stock's."),
    X.get("arms", "Tau 1.0 (his code default) on all 6 forwards: 9.72 / 9.75 / 9.89 s, its text table is open. His setting plus LoFi on forwards 3-6 gives the same clips by bytes as his setting alone."),
    f"Gap to 8.0 s on text: 1.35-1.56 s with his setting on all 6, 2.07-2.26 s with the first forward dense. Open cuts: LoFi on forwards 3-6 of stock (1.3 s, {t(1700)}), low-res first forward (1.18 s, {t(1713)}); none measured that reaches 8.0 s with the lines held.",
    "Check of the sum (seed 42, first forward dense, text): set-up 0.83 (holds the dense forward's extra) + six forwards 7.72 + audio decode 0.06 + video decode 1.38 = 9.99 s against 10.07 s measured; first+last: 0.02 + 0.16 + 0.75 + 8.95 + 0.06 + 1.39 = 11.33 s against 11.39 s.",
    "No person watched. Clips, pairs and tables: /home/smarton/fasth3/private/flash-sol/ on blx04 (README.txt lists them).",
]
res = {
    "status": status,
    "summary": X.get("summary", ""),
    "message": table + "\n\n" + "\n".join(f"- {l}" for l in lines),
    "cells": ["table", "stock-3seeds", "sol-all6-3seeds", "lofi-3to6", "picture-lines"],
    "no_push": "measurement, sheet and notes only",
    "artifacts": [
        "/home/smarton/fasth3/private/flash-sol/README.txt",
        "/home/smarton/fasth3/private/flash-sol/rows/RULE-TABLE-S-vs-A.txt",
        "/home/smarton/fasth3/private/flash-sol/rows/WHERE-S-vs-A.txt",
        "/home/smarton/fasth3/data/flash-sol/post/",
        "/home/smarton/fasth3/tt-metal/tt-project/t1736/NOTES.md",
    ],
    "metrics": {
        "author_text_sol_s": 10.44, "author_text_dense_s": 13.54, "author_fl_sol_s": 12.87, "author_fl_dense_s": 15.22,
        "stock_text_s_s42_s43_s44": "13.99 / 13.94 / 14.04 (job a), 13.84 / 13.89 / 13.93 (job b)",
        "sol_all6_tau125_text_s_s42_s43_s44": "9.35 / 9.38 / 9.56", "sol_all6_s_per_forward": "1.288-1.290",
        "sol_first_dense_text_s_s42_s43_s44": "10.07 / 10.11 / 10.26", "lofi3456_text_s_s42_s43_s44": "12.58 / 12.64 / 12.71",
        "stock_fl_s44_s": 15.06, "sol_all6_fl_s44_s": 11.21,
        "sol_all6_rule": "OVER the allowance: 19 seed reads, 9 means",
        "sol_all6_frame_pcc_s44_s42_s43": "0.27 / 0.44 / 0.06 (rule's first pass)",
        "sol_all6_imaging_quality_minus_stock_s42_s43_s44": "-0.087 / -0.172 / -0.094",
        "sol_all6_motion_smoothness_minus_stock_s42_s43_s44": "+0.0013 / -0.0047 / -0.0004",
        "gap_to_8s_sol_all6_s": "1.35-1.56", "gap_to_8s_first_dense_s": "2.07-2.26",
        **X.get("metrics", {}),
    },
    "tried": [
        {"title": "The author's setting in our tree: Sol-Attn on every block of all 6 forwards, tau 1.25", "outcome": "rejected",
         "result": "9.35-9.56 s (4.4-4.6 s under stock, 0.9-1.1 s under his 10.44 s); misses task 1700's rule on 3 of 3 seeds (another sample of the prompt, luma, imaging quality, background)"},
        {"title": "First forward dense, forwards 2-6 sparse, tau 1.25", "outcome": X.get("d_outcome", "shelved"),
         "result": X.get("d_result", "10.07-10.26 s; scene kept (frame correlation 0.56-0.89 against stock); rule table pending")},
        {"title": "LoFi attention on forwards 3-6 of stock", "outcome": "shelved", "result": "12.58-12.71 s (1.3 s under stock); the VBench imaging line of task 1700 holds on 1 of 3 seeds"},
        *X.get("tried", []),
    ],
    "context_gaps": X.get("context_gaps", []),
    "followups": X.get("followups", []),
}
for k in ("waiting_for", "retry_when", "retry_after_s", "wake_tier", "next_step", "outcome"):
    if k in X:
        res[k] = X[k]
(run / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print("result.json", status, len(res["message"]), "chars message")
