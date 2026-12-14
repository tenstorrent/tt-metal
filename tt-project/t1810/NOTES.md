# t1810 notes (LightX2V, sheet + anchored start picture at two brightness levels)

- Rule: RULE-twolevel.txt, commit 04c9cbfc7197 (18:00:49 PST 12-13), before any clip. Not rewritten.
- Gain for arm (b): 0.685 on coded sRGB R, G, B (level 128.51 -> 88.03; about 0.40 in linear light).
- Scripts: drive1810.py (both arms in one process: warm 41, b 42-44, a 42-44), job1810.sh (box side),
  send1810.sh (under the box lock, END_BY 19:10 PST), run1810.sh (detached). Commit 36385fe02622.
- Box ledger entry 10124 (folder /mnt/raid/smarton/fasth3-d30u08/t1810, files only, expires in 7 days).
- Launched 18:05:59 PST 12-13: `ttp detach run1810`; log `tt-project/state/runs/7128/run1810.log`,
  job log `/home/smarton/fasth3/data/ref-cells-base/jobs/t1810-1.log`, rows and look frames come back to
  `/home/smarton/fasth3/data/ref-cells-base/out/twolevel-lx/{a,b}/` (frames.yuv stay on the box).
- Read: local, `tt-project/harness/bin/fasth3-cpu python tt-project/t1810/read1810.py` (rows, verdict, grids).
  Nothing of ours runs on yyz2-d30u08 after 19:10 PST.
- Next: read rows, apply the rule, section in /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md, notes ROWS and
  PATHS, result.json.

## 18:09 PST job t1810-1 over (rc 0, 143 s on the box, load1 6.99)
- Log /home/smarton/fasth3/data/ref-cells-base/jobs/t1810-1.log; rows and look frames pulled to
  /home/smarton/fasth3/data/ref-cells-base/out/twolevel-lx/{a,b}.
- Noise hashes of both arms equal task 1789's sheet + start rows (seeds 42-44, warm 41), from the log lines.
- Middles (levels): (b) picture 88.0: 76.8 / 80.1 / 79.6; (a) picture 128.5: 67.6 / 83.2 / 78.7.
  Ma - Mb = -9.2 / +3.1 / -0.9 -> rule: own level 3 of 3 (reader to confirm).
- Next: run read1810.py through fasth3-cpu, look at the grid page (ginger cat), write the CELLS-base.md section and
  fix line, ROWS and PATHS notes, tp-commit, result.json (done, no_push).

## 18:13 PST read (read1810.py through fasth3-cpu): own level 3 of 3, fixed distance 0 of 3
- Rows: /home/smarton/fasth3/data/ref-cells-base/out/twolevel-lx/read/{rows.md,rows.json,twolevel-lx-grid.jpg}.
- Middles (a) / (b): s42 67.6 / 76.8, s43 83.2 / 80.1, s44 78.7 / 79.6; against each picture -61.0 / -11.2,
  -45.3 / -7.9, -49.8 / -8.4. Ma - Mb = -9.2 / +3.1 / -0.9 (rule: |Ma - Mb| <= 10 -> own level).
- Noise of both arms = task 1789's sheet + start rows on every seed; arm (a) = task 1789's clips frame for frame
  (max whole-frame Y difference 0.0).
- Look (grid page, by me): the ginger cat of the sheet is in the clip 3 of 3 in each arm (s42, s43: walks in by
  frame 120, across at 180; s44: in by frame 24). Arm (a): frames 0 and 8 as the picture, dimmer by 24, darker scene
  from 60. Arm (b): at the dimmed picture's look from frame 0 to the end. s44: sign and background repainted from
  about frame 60 in both arms.
- Sheet: whole mean 107.6, inner 111.3, 28% of pixels black, non-black part 150.3: the recipe's level (77-90) is
  neither the sheet's nor the picture's.
- 18:15 PST ROWS note posted. Box-hours row for the job is in /home/smarton/fasth3/data/box-hours/2026-12-13.tsv.

## 18:16 PST sources for step 4 (a subagent's read; check the load-bearing lines before quoting)
- Adapter folder /home/smarton/models/lightx2v-h3-turbo: no card, 6 safetensors + SHA256SUMS (fl2v 4-step v1.0,
  v1.2, v1.3; ref2v 4-step v1.0; ref2v 8-step v1.0; hyperflow 8-step v1.0).
- Tree b5fe2096ada7: an anchored picture is packed as reference rows beside the sheet (packing_ref2va.py:315-322),
  at the clip's grid at frame-0 time, no clock slot (:371-377); sheet and anchor both noised to
  MINIMAX_H3_KEYFRAME_NOISE_AUG = 0.999 (packing.py:75); no switch for anchor noise or strength;
  MINIMAX_H3_LORA_STRENGTH (default 1.0) only through create_pipeline; MINIMAX_H3_FIRST_LATENT_HOLD is for
  start-picture jobs only (policy.py:195-200).
- Authors' code: no references + first-frame mode (tt-project/t1542/NOTES.md:12-17); with our anchor layout on CPU
  it darkens too (-36.3 at frame 24).
- Not on record: start picture also as a plain reference beside the sheet; a changed anchor noise; adapter strength
  below 1.0 or the reference transformer with no 4-step adapter; the ref2v 8-step v1.0 file.
- Next: check those lines, write the CELLS-base.md section + fix line, copy rule and grid to the private folder,
  PATHS note, tp-commit, result.json (done, no_push, six cells, the one test job as a follow-up).
