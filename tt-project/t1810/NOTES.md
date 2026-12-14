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

## 18:24 PST authors' pages read, candidates for step 4, the test job (state before the write-up)
- Authors' pages (public, read by a fetch subagent): HF card https://huggingface.co/lightx2v/Minimax-h3-Turbo lists no
  ref2v adapter; GitHub README https://github.com/ModelTC/Minimax-H3-Turbo lists "Ref2VA Turbo 4-step v0.1" (544p,
  4 steps, shift 12 / 3, euler; CFG and strength not stated); HF file tree holds ref2v 4-step v0.1, 4-step v1.0 768p,
  8-step v1.0 768p and 8-step v1.1 768p (newer than ours); references together with a first/last frame: not stated;
  nothing on brightness or darkening; roadmap "Improve the visual quality and consistency of Ref2VA and FL2VA Turbo".
- Verified by me: t1542/NOTES.md:12-17 (no references + first-frame mode in the authors' code), :27-29 (task 1296,
  authors' code, both pictures as plain references: 117.9 at frame 0, 77.2 at frame 24, flat about 75 after);
  t1802/RULE-forwards.txt:8 (task 1802's 8 forwards used the 4-step file); research/survey.md:72-87.
- The ref2v 8-step v1.0 file is on blx04 (/home/smarton/models/lightx2v-h3-turbo, sha256 9bac880b1a5d...), not on
  yyz2-d30u08 (nothing new may be brought there).
- Candidates (none run; no fix known): 1 HyperFlow 8 forwards (on record, holds: task 1789); 2 ref2v 8-step adapter
  at 8 forwards (never run with an anchor); 3 the 4-step adapter at strength under 1.0 (never run); 4 a stronger
  anchor (latent-1 hold or less anchor noise; needs code; this job speaks against it: frame 0 is carried, then the
  clip leaves); 5 the picture also as a plain reference (record speaks against: task 1296); 6 no step adapter at
  full steps (diagnosis only); 7 host-side level match (the serving host's own step).
- The one test job (follow-up): arms (e) ref2v 8-step v1.0 at 8 forwards and (w) the 4-step file at strength 0.7,
  4 forwards; sheet + start picture as it is, seeds 42-44, task 1789's noise, beside arm (a) of this task; rule
  before clips (carried = middle within 20 levels of the picture and the cat held; a sharpness read so a soft clip
  is not called a fix); blx04 or a lane that has the file; about 4-5 box-minutes, timeout at most 600 s.
- pair1810.py / pair1810.sh: side-by-side clips on the box's CPUs under the shared lock (only until 19:00 PST).
- Left: pair clips (optional), the CELLS-base.md section + fix line (line 14), copy rule + grid (+ clips) to
  /home/smarton/fasth3/private/fl2v-ref/, PATHS note, tp-commit, result.json (done, no_push, six cells).

## 18:28 PST write-up done (state at hand-off)

- Pair clips made at 18:23 PST (CPU only on the box, shared lock, rc 0): `out/twolevel-lx/read/twolevel-s<seed>.mp4`
  (1344x410, 243 frames, (a) left, (b) right); copies `private/fl2v-ref/cells-base/twolevel-lx-s<seed>.mp4`. One frame
  looked at (s42 frame 120): labels and sides right, the cat in both panels, (a) darker than (b).
- Section added to `/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md` at 18:26 PST (line 320 on) and the fix line
  (line 14) updated, by `apply_section.py` from `SECTION-cells-base.md` (both here; the script refuses a second run).
- Rule copied to `private/fl2v-ref/RULE-twolevel.txt`; grid to `private/fl2v-ref/cells-base/twolevel-lx-grid.jpg`.
- Notes posted: FIRST, ROWS (18:15 PST), PATHS (18:27 PST).
- Nothing of ours runs on yyz2-d30u08 (the job ended 18:08:55 PST; the pair step ended 18:23:55 PST). Ledger entry
  #10124 (our folder `/mnt/raid/smarton/fasth3-d30u08/t1810` on the box, raw frames in it) stays open, expires in 7 d.
- Result: own level 3 of 3, fixed distance 0 of 3; reference held 3 of 3 per arm. No fix known; the one test job
  (ref2v 8-step adapter at 8 forwards; 4-step adapter at strength 0.7) is the follow-up in result.json.
- Next step: none here. A later read of the raw frames goes to yyz2-c21u08 (no FastH3 job on yyz2-d30u08 after 19:10 PST).
