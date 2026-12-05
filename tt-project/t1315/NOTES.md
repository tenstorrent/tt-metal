# Task 1315: Eros-family first+last-frame clips at 4 steps end soft (device arms)

All times PST, 2026-12-05. No push: rows and a recommendation only.

## State at 03:50 PST

- Rule written before any clip: `/home/smarton/fasth3/private/blur-4step/RULE-BLUR.txt`
  (the line is **1.40** in true units since the chat's tools were fixed at 02:50 PST; pass judged on the raw export).
- Data: `/home/smarton/fasth3/data/t1315/` (tree copy `tree-f08d45a1ebf1` = ltx-rt f08d45a1ebf1, run on task 1140's
  build e73131f2687c; outputs `out/<label>/`; ex4 pictures in `frames/`; `cases.json`).
  The prompt is the video part (tail) of the chat's `mode_matrix_inputs/ex4/prompt.txt`.
- Chains (one model load per job, 600 s preemptable, launched 03:46 PST with `ttp detach`, plans in `plans.txt`):
  - `c1315v1t` job 725: ErosMax v1t, serving's matmul keys. Arms sv, r347, lcm4, e8, c8, r3; optional r533, 2p4.
  - `c1315q7a` job 726: old Eros q7a. Arms sv, p30, e8; optional p31, p28.
  - `c1315v1tm` job 727: v1t with the tree's own matmuls (higher fidelity than served). sv; optional e8, r347.
  - `c1315q7ah`: q7a with hifi2 matmuls and AGMM accurate. sv; optional e8, p30. Waits on the 3-jobs-per-task cap.
- A chain ends by writing `c1315<label>.done` (rc) and `.results` here; a job that runs out of time (rc 7)
  gets one more job, which resumes at the first clip without a `.json`.

## Arms

| arm | what runs |
| --- | --- |
| sv | as served for streams: one pass, 4 Euler forwards, `MINIMAX_H3_LOWRES_STEPS=0` (v1t) |
| r347, r533 | sv plus one full-size refine forward: `MINIMAX_H3_REFINE_STEPS=1`, `MINIMAX_H3_REFINE_DENOISE=0.1` / `0.2` (starts at sigma 0.347 / 0.533) |
| r3 | sv plus `MINIMAX_H3_REFINE_STEPS=3` from 0.3 (the card's second pass at full size) |
| lcm4 | 4 forwards, `MINIMAX_H3_SAMPLER=lcm` |
| e8 | 8 Euler forwards, one pass (reference) |
| c8 | 8 LCM forwards, one pass (the card's one-pass line "LCM/simple, 8-12 steps") |
| 2p4 | two passes: 4 small LCM + learned upscale + 3 full LCM (the chat's rows; cross-check only) |
| p30, p31, p28 | old Eros: sv plus one forward from PDD node 30 / 31 / 28 (sigma 0.444 / 0.279 / 0.631), by a driver hook; serving would need a tree change (a refine pass on the PDD grid) |

Old Eros card line: 8 steps Euler, shift 12/3: `olderos-card` = q7a e8. Shift is the same as ours on both models.

## What changed for the 03:38 PST update (user msg 3172)

- Line 1.9 (old scale) became 1.40 (true units): dated line added to the rule file; every row is computed with the
  fixed tools (perframe.py sha256 b0b87a0e…, bands.py 63c6423e…, both of 02:46 PST).
- The raw-Y table shrinks to a one-clip agreement check.
- Arm 2p4 is only a cross-check of the chat's two-pass rows; job room goes first to arms that may reach 1.40.
- The served stream shape = arm sv exported with `unsharp=5:5:0.5:5:5:0`; cross-check against the chat's
  `cb/b1/sem-s4x.mp4` (ErosMax) and `soe-s4x.mp4` (old Eros) when they exist.
- Two time labels in the rule file were wrong (my clock estimate ran about 50 min ahead); a correction line is appended.

## Next step (after the chains end)

1. `cat tt-project/t1315/c1315*.done`; read `out/<label>/renders.jsonl` (warnings, `timed`, `noise_sha256` equal per seed across arms).
2. Export each clip twice from its `.yuv` through `harness/bin/fasth3-cpu` (raw; with the unsharp), 24 fps,
   x264 veryfast crf 17 mbtree=0.
3. Rows: `python3 -I /home/smarton/chat-run/perframe.py` and `bands.py` on every export and on `cb/b1/ttc-s4x.mp4`;
   luma at frames 8 and 120; flicker in the sign-text and leaves boxes; last-frame match; seconds with the stage split.
4. Crop sheets, difference videos, page, `/home/smarton/fasth3/private/blur-4step/TABLE-BLUR.txt`, verdicts by the rule.
5. `ttp obligation receipt o496`, result.json with the 12 cells.
