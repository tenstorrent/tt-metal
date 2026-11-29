# t1020: 20-seed check of the 10Eros-Max v1.0 Turbo 10 s text default at 4 steps against dense full-resolution steps (o93)

## State
- Staged commit: 1bdbeebd963c45eb9bffd8501ad3988a790c0401 = the tip of origin/ltx-rt on 2026-11-29 03:55 PST (holds
  8c48287586b, the low-res default of #1001, and 1bdbeebd963, the Sol last forward of #1006). Binaries: worktrees/t889
  (its ttnn and tt_metal equal this commit: no build). Model: /home/sulphur/models/v1/v1t.safetensors, read in place.
- Scripts: prep1020.sh (data folder /home/smarton/fasth3/data/t1020), run1020.sh (one broker job), chain1020.sh (the
  detached chain), drive_t1020.py (the device driver), cases.json (the 20 prompts).

## Plan, written before the first submit (2026-11-29 04:05 PST)
- Cell: 10Eros-Max v1.0 Turbo, text job, t2va pipeline, 1344x768, 243 frames (10 s), 4 forwards.
- Arms on the same 20 seeds and prompts (seed N with prompt N of cases.json), one model load, arms as blocks (#866),
  each arm one untimed clip first:
  - D (`dense`): H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0: 4 dense forwards at 1344x768.
  - S (`def`): no H3_SOL_* variable and no MINIMAX_H3_LOWRES_STEPS: today's default, 3 forwards at 896x512 and one
    Sol forward at 1344x768.
- Proof of the path, per clip, in results.jsonl: `lowres_line` (the pipeline's "low-res first stage" log line, None
  for D), `sol_schedule` (the schedule the request set: None for D), `sparse` (per forward, read from the attention
  module after each forward: D all False, S False, False, False, True) and the forward times. The driver asserts
  them, so a job that passed ran the paths named here.
- Device jobs: blx04 only, through its broker, preemptable, 600 s limit (the job ends itself at 570 s).
  One job is planned: load 63 s + first clip 29 s + audio warm 4 s + D (1 untimed + 20 clips at about 9.4 s with the
  export) 197 s + S (1 untimed about 10 s + 20 at about 5.5 s) 120 s + start and stop 20 s = about 430 s,
  **7 to 8 box-minutes**. A preempted job or one that runs out of time is resubmitted and resumes with the clips it
  has not written: at most 3 jobs, at most 30 box-minutes. Only if the rule misses: one more job (arms F and L,
  about 8 box-minutes).
- AdaLN rows: D 36 + S 36 = 72 of 128, so both arms fit one table (#866).

## The earlier rows (verified before the run)
- 1.30x (#1006, 4 pairs, cam1 and cam2 prompts): its reference was the arm with MINIMAX_H3_LOWRES_STEPS=0 only. On
  that head the full-resolution path ran Sol on its last forward: job 266's results.jsonl has sol_steps
  [[0,dense],[1,dense],[2,dense],[3,sparse]] and forwards 1.96, 1.78, 1.78, 1.25 s for that arm. So the 1.30x was low-res
  against full resolution with a Sol last forward, not against dense. Its dense-side seed-to-seed spread was large too.
- 0.81x (#875 job 960, sheet row lowres-v1t-10s-4-first3, 4 counted pairs): a dense reference (H3_SOL_ATTN unset was
  dense on that older head, last forward 1.89 s), but the fox prompt, which names no camera move, seeds 0-4.
- Neither is a 20-seed comparison against dense on camera-move prompts. This task is.

## Rule, fixed before the first score
The cell misses when any of (i) to (iii) is true:
- (i) background, tt-project/t990/bgstab.py, residual motion in px a frame inside the static-background mask. Pairs
  count as the sheet counts them (sheet990.py:38-39, 234-240): both cameras move at least 0.5 px a frame, their speeds
  within 3x of each other, mask at least 5% of the frame. The arm's number is the one in its own mask (`ratio_own`),
  as the sheet uses for low-res cells. The line is the sheet's cell line, sheet990.py:277:
  `line = 1 + 2 * cv / sqrt(n)`, with cv = 0.3275, the dense seed-to-seed SD over mean the sheet holds for this
  very cell (t990 table.json, cell lowres-v1t-10s-4-first3: "0.15-0.38 px, SD 33% of the mean (5 dense clips)"), and
  n the counted pairs: **1.146 at 20 pairs** (1.164 at 16). Miss when the mean of the per-pair ratios S/D is over the
  line AND mean S minus mean D is over 0.1 px a frame.
  A single pair is "outside" when its ratio is over 1 + 2 * cv = 1.655 (sheet990.py:274); those are listed and looked at.
- (ii) VBench imaging_quality, mean of S minus D over the 20 pairs, is -0.010 or lower AND the look at the worst,
  median and best pair (by imaging delta) shows S visibly softer. A delta of -0.005 or above holds on this measure;
  between -0.010 and -0.005 the look decides.
- (iii) the look shows the background swimming, seams or new artifacts in S on any of the three pairs.
Also reported, not part of the rule: sharpness (variance of the Laplacian of the luma at 672x384, the step-cache
checks' number), how many of 20 are softer by over 1% on imaging and on sharpness, VBench subject, background and
motion, audio loudness and clipping of both arms, clip seconds per arm.

## After the device chain (written about 04:25 PST, before the first score)
One detached job, `post1020.sh <the ab chain's rc file> 1bdbeebd963c`, does all that needs no judgement:
1. `score1020.sh`: waits for the chain's rc file (no scoring loads the host while the device job times its decodes),
   then VBench through one `fasth3-score --list` (quick rows of the first 5 pairs, of the rest, then motion), sharpness
   and audio (`measure1020.py`) and the background rows (`t990/bgstab.py`) through `fasth3-cpu`, the first-5-pairs
   progress report (not a verdict), then `rows.def.txt`, `timing.txt`, `reconcile.txt` in the out folder and the sheet
   (`report1020.py --sheet`: tables.txt, numbers.json, index.html, the media of the worst, median and best pair).
2. The cause job (spec step 8: arms F and L, one blx04 job, `chain1020.sh 1bdbeebd963c cause`) starts by the numbers
   alone, before the look: only when all 20 pairs are scored and rule (i) misses by numbers or the imaging mean delta
   is at or under -0.010 (where the look decides). Why before the look: the task is urgent, a miss needs arm F's clips
   for the removal anyway, and #1006's 5 seeds (imaging 0.7840 -> 0.7542) make that branch the likely one; when the
   look then says the cell holds, the job only names the stage behind the numbers. Its scores against the same dense
   clips land in `<sheet>/cause-F` and `<sheet>/cause-L`.
The verdict (the look at the three pairs, VERDICT.txt, EARLIER.txt) is the worker's, on the wake after post1020 ends.
Tested on 3 pairs made of #1006's clips (run 3637, `test1020/`), with a stand-in for the cause chain.

## Next steps
1. (done) prep1020.sh 1bdbeebd963c; chain1020 (label ab) detached; post1020 detached; hand off waiting on post1020's rc.
2. On wake: `chain1020ab.results`, the paths from `tables.txt` (dense: no sparse forward, no low-res line; def: three
   low-res forwards and a sparse last forward), the three pairs' look, VERDICT.txt and EARLIER.txt, then
   `report1020.py <out> --sheet <sheet> --no-media`.
3. Holds: note to sulphur, done. Misses: the cause sheets, the smallest removal commit, tests, checks, land.
