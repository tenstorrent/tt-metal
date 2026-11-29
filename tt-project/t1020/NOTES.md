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

## Update of 04:15 PST (user msg 1656), taken in on run 3640 before the first job started
User's words (verbatim): 'Until your 20-seed check against dense full resolution is in, the low-res first steps for
10Eros-Max Turbo 10 s text (first 2 and first 3, and Sol on the last step on top) must not reach serving', 'Make the
reference arm truly dense and full resolution this time.' and 'Report the 20 seeds the same way as the step-cache
check: per seed numbers, how many are worse and by how much, worst / median / best pairs.'
- Path proof, a gate before any score or report (`report1020.py <out> --arms dense,<arm> --base-out <ab out> --proof`,
  called first by score1020.sh; its text is `proof.<arm>.txt` in the out folder and PROOF.txt in the sheet):
  - D, every clip (the warming request, the untimed clip, the 20 kept): the job log (`batch/run.log`) has the same
    clips as results.jsonl and no 'low-res first stage' line before any of them; the record has no low-res line, no
    sparse forward, no Sol-Attn schedule, H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0, 4 forwards, each kept forward
    1.5 s or more (a sparse forward of this cell takes about 1.25 s, a low-res one under 1 s). Fails: exit 5,
    nothing is scored or reported, **D is rendered again first**.
  - S: one 'low-res first stage: 3 of 4 forwards at latent 32x56' line per clip in the job log, sparse on forward 4
    only, schedule tau 1.13 and dense steps 3, no switch in the env. That is the path of sulphur's v1 Turbo workers
    (H3_SOL_ATTN=1, H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, H3_SOL_COUNT_LOWRES and MINIMAX_H3_LOWRES_STEPS unset;
    sulphur note 9b80f1825d7ddec4); their MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160 only sizes a table. Fails: exit 6,
    nothing scored or reported; then add an arm with exactly sulphur's env and judge on it.
  - run1020.sh now writes run.log line by line (tee -a), so a job the broker stopped leaves its lines for the proof.
- Report format (first-5 progress report, tables.txt, sheet, VERDICT.txt, hand-off): per seed D / S for background,
  imaging, sharpness and clip seconds; for each of the three how many of 20 are worse and by how much (over 1%, 5%,
  10%, mean and median change, the largest); worst / median / best pair by imaging side by side, plus the pair with
  the largest background ratio when it is not one of the three.
- Cause job (only on a miss by the numbers): arms F (MINIMAX_H3_LOWRES_STEPS=0 only: Sol on the last forward at full
  resolution), L (H3_SOL_COUNT_LOWRES=0 only: first 3 low-res, dense last) and T (MINIMAX_H3_LOWRES_STEPS=2 with
  MINIMAX_H3_LOWRES_SCALE=2/3: first 2 low-res, no sparse forward) on the same seeds, two blx04 jobs (the second
  resumes), sheets `<sheet>/cause-F`, `cause-L`, `cause-T`, each with its own path proof. The report then says for
  first 2, first 3 and Sol on the last step each whether it holds; the removal commit takes out only what misses.
  AdaLN rows: the cause arms with the base request need up to 144 rows, over the 128-row table, so they run as blocks
  with an untimed first clip each (#866).
- Code reading for sulphur (pipeline_minimax_h3.py at 1bdbeebd963; sent 04:50 PST as note 5b58ce657c67402a with
  `ttp note --to sulphur`, because `--reply 923e52067fdb8240` was refused: no note of that id came to FastH3): the
  three statements hold (table keyed by header hash, v1t one row; condition rows return unchanged; setting
  MINIMAX_H3_LOWRES_STEPS drops the Sol count default). Not in them: (a) the key has no pipeline task, so a text job
  on a ref2va pipeline that loaded v1t takes the stage too, unwarmed (`lowres_default_requests()` is empty there);
  (b) with the switch at 0 and Sol on, the 4th full-resolution forward is still sparse (arm F's path).
- Tested end to end on stand-in clips (run 3640, `test1020/`: proof exit 0, 5 and 6, the first-pairs note, the sheet,
  the cause stage with F, L and T).

## Next steps (steps 1 and 2 done; step 3 is replaced by the section below)
1. (done) prep1020.sh 1bdbeebd963c; chain1020 (label ab) detached from run 3637 (rc file
   state/runs/3637/chain1020.rc); post1020 relaunched from run 3640 with the proof gate (rc file
   state/runs/3640/post1020.rc; the run-3637 one was stopped). Wake when `<out>/score.def.rc` exists
   (out = /home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab).
2. On wake: `score.def.rc` 5 or 6 means the proof failed: read `proof.def.txt`, render that arm again (5: D) before
   anything else. 0: `chain1020ab.results`, PROOF.txt, tables.txt, the look at the worst / median / best pair and the
   largest-background pair, VERDICT.txt (with the proof line) and EARLIER.txt, then
   `report1020.py <out> --arms dense,def --base-out <out> --sheet <sheet> --no-media`.
3. Holds: verdict to sulphur (the MINIMAX_H3_LOWRES_STEPS=0 switch can come off), `ttp obligation receipt o93`, done.
   Misses: the cause sheets (first 2, first 3, Sol on the last step each), the smallest removal commit with host test
   rows, tests, `ttp checks --target origin/ltx-rt`, ponytail lane, `ttp push --detach`, `ttp note "landed: ..."`,
   the commit to sulphur (the switch stays until then), `fasth3-gap-row low-res <saved s> <commit> 1020`.

## Verdict of the 20 seeds and what is left (run 3654, 2026-11-29 09:00 PST)
- **MISS by rule (iii), the look.** Sheet and VERDICT.txt: /home/smarton/fasth3/private/lowres-v1t-10s-20seeds/.
  - (i) background holds: 0.277 -> 0.337 px a frame (+0.060, limit 0.1), mean ratio 1.53, median 1.13, 16 pairs.
    Seed 16 (7.13x) is a failure of the measure: S pans at 12 px a frame and the flow breaks at 12 frames apart
    over the lower half of the frame; at 4 frames apart the pair gives 0.22 against 0.29 px (1.3x). Seeds 1 and 7
    are scored in dense masks of 5% and 9% of the frame that do not fit S's layout. No swim on inspection.
  - (ii) imaging holds by the mean (-0.0033 +- 0.0093; median -0.0080; without seed 5 about -0.011; paired test p
    0.18): the look decides. Sharpness is higher in S on 16 of 20 (+17.7%), partly the artifacts themselves.
  - (iii) S shows new artifacts (garbled small faces, smeared or streaky textures, doubled edges) on the worst
    (seed 0), median (seed 15) and best (seed 5) pair. Blind check on all 20: A/B crop sheets with random sides,
    rated by fresh opus subagents that read only the sheets; S the worse picture on 16 and 17 of 20 (clearly on 13
    each), D on 2 and 0; more artifacts S 16 and 16, D 1 and 0; softer S 11 and 13, D 5 and 1. Sheets, keys and
    ratings: <sheet>/blind/. Stills rated by AI plus the worker's own look: no person has rated them.
- Sent: verdict to the chat (`ttp progress report result --key t1020-verdict`, 08:55 PST), miss note to sulphur
  (97241cff9f5497a1, reply to 9a02652a5fc5d9ee: the MINIMAX_H3_LOWRES_STEPS=0 switch stays until the removal commit
  is on ltx-rt; their switched path, arm F, is being checked), `ttp obligation progress o93`.
- Cause job: `cause1020.sh 1bdbeebd963c` detached from run 3654 at 08:47 PST (rc file state/runs/3654/cause1020.rc;
  post1020.sh would not start it: the numbers alone hold). It runs chain1020.sh with label cause (arms F, L, T, two
  600 s blx04 jobs; ids in chain1020cause.results), then score1020.sh per arm against the same dense clips with
  T1020_MS=0 (no motion rows), then blind1020.py per arm. End marker: <out>-cause/cause.rc
  (out-cause = /home/smarton/fasth3/data/t1020/out/1bdbeebd963c-cause). Sheets: <sheet>/cause-F, cause-L, cause-T;
  blind sheets <out-cause>/blind-<arm>/pairNN.png, keys <out-cause>/blind-key.<arm>.json (do not show a rater the key).
- On wake (cause.rc exists):
  1. Each arm's PROOF (score.<arm>.log ends 5 or 6 when an arm did not run its path), tables.txt in each cause sheet.
  2. The look per arm as for S: one fresh opus subagent per arm reads only <out-cause>/blind-<arm>/ and rates each
     pair (softer, more artifacts, worse overall, clear or slight, one line); unblind with the key; tally.
  3. Name the cause. L (low-res 3 steps, dense last forward) bad like S: the low-res first steps are the cause, the
     cell leaves LOWRES_DEFAULTS and SOL_COUNT_LOWRES_DEFAULTS (pipeline_minimax_h3.py about 688-704). L clean and S
     bad: Sol on the last forward after low-res is the cause, the cell leaves SOL_COUNT_LOWRES_DEFAULTS only. F
     (what sulphur's switch serves now) bad against dense: tell sulphur at once (H3_SOL_ATTN=0 for the cell) and
     report it; that is the Sol default of the cell, a wider removal than this task's, so name it as a follow-up
     unless it is the only cause. T is reported only: no new default from this task.
  4. Removal commit on ttp/t1020-... (host test rows in tests/models/minimax_h3/test_lowres_steps_minimax_h3.py),
     the named host tests, `ttp checks --target origin/ltx-rt`, ponytail lane on the exact head, `ttp push --detach`,
     `ttp note "landed: <sha> ..."`, the commit to sulphur (`ttp note --reply 9a02652a5fc5d9ee`),
     `tt-project/harness/bin/fasth3-gap-row low-res <saved s, negative: the cell goes back to its full-resolution
     time> <commit> 1020`, the cause result and the commit to the chat, `ttp obligation receipt o93`.
- Still open, not part of the rule: motion rows of dense against def (22 of 40 clips scored at 08:40 PST; post1020,
  pid 4171034 from run 3640, keeps trying them and rebuilds the sheet when they end; it reads VERDICT.txt).

## Prepared removal commits (run 3654, 2026-11-29 09:10 PST): not pushed, they wait for the cause result

Worktree `tt-project/worktrees/t1020`, branch `ttp/t1020-20-seed-check-of-the-low-res-first-steps`, rebased on
origin/ltx-rt 74dc49db5e1 (rebase again on the tip before landing):
- `e18c680af49`: `SOL_COUNT_LOWRES_DEFAULTS` lists no cell (the cell's full-resolution forward after low-res runs
  dense by default). Lands **alone** if L is clean and S bad (cause: the sparse last forward):
  `git branch -f <branch> e18c680af49` in the worktree.
- `0d577051422` on top: the cell leaves `LOWRES_DEFAULTS`. **Both** land if L is bad like S (cause: low-res).
- Each head passes `tt-project/harness/checks/h3-host-tests.sh` from the worktree (257 passed, 1 skipped).
- 32 added lines in 2 files (`git diff --numstat origin/ltx-rt...HEAD`): no size rule.
- The commits were made with `SKIP=check-models-do-not-import-tests`: that hook fails on
  `models/tt_dit/tools/diffvae_bench.py:756`, an LTX file on ltx-rt this task does not touch (LTX work is stopped).
- Before landing: amend the messages with the cause result (which arm showed it, F's clip seconds: the second
  commit's last line names 8.91 s, the all-dense time, while the default after the removal runs Sol on the last
  forward, about 8.4 s), `ttp checks --target origin/ltx-rt`, the ponytail lane on the exact head, then the push
  and the notes of step 4 above.

## Update (run 3654, 2026-11-29 09:25 PST): removal commits reworked, cause chain restarted. Replaces the shas and the driver name in the two sections above

- Removal stack in the worktree, not pushed: `6b842c93a28` (`SOL_COUNT_LOWRES_DEFAULTS` is deleted, not emptied;
  `_sol_first_step(lowres_forwards)` reads only `H3_SOL_COUNT_LOWRES`) and `d0f4ee808a8` on top (the cell leaves
  `LOWRES_DEFAULTS`). `e18c680af49` and `0d577051422` are superseded. L clean and S bad: land `6b842c93a28` alone
  (`git reset --hard 6b842c93a28` in the worktree). L bad like S: land both.
- Host tests (`ttp clip -- bash tt-project/harness/checks/h3-host-tests.sh` from the worktree): 257 passed, 1 skipped
  on each head (run 3654 out/clip-11.log for d0f4ee808a8, clip-12.log for 6b842c93a28). The new tests on the base
  pipeline code: first commit's tests 1 failed, 256 passed
  (`test_the_full_resolution_stage_counts_the_lowres_forwards_only_under_the_switch`); the stack's tests 2 failed,
  255 passed (that one and `test_other_requests_stay_at_full_resolution_by_default[...-72-4-size4]`).
- Lean-code check: pass 1 blocked on the dead empty table (fixed by deleting it), pass 2 blocked on one false comment
  sentence about ref2va (deleted); nothing else was found. A last pass on the exact landing head is still to run
  (spec: run 3654 pony/spec.txt; diffs pony/stack3.diff, patch-id 1ee91092d8539ac6, and pony/first3.diff,
  a2c12ec13f04d813; the result goes to `$TTP_RUN_DIR/ponytail.json`).
- Cause chain: jobs 386 and 391 were cancelled in the queue ("[CANCELLED before it started] cancelled by smarton")
  while sulphur's ordered load (job 379, `yield_guard.py --ordered-load`) held blx04. They never started: 0
  box-minutes. `chain1020.sh` now counts such a cancel as no try and waits for the running job to end before the
  next submit (17bd00d478b). The driver runs again as `cause1020b` (state/runs/3654/cause1020b.rc and .log);
  its first real job is 395, started 09:10 PST.
- On wake, as in the verdict section. Before the landing: rebase on the ltx-rt tip, amend the last line of the
  commit message with F's measured clip seconds and the cause. Money is short (about $3.5 left of $25.57): blind
  look for L and F first (one fresh opus subagent each, sheets only), T by its numbers if it does not fit.

## Done (run 3664, 2026-11-29 10:25 PST): cause named, removal landed. Nothing is left to run

- Job 395's exit 7 was the driver's own out-of-time stop inside the 600 s limit (512.4 s; log: `1 passed`, device
  closed cleanly, `stopped=out of time before T:timed:12`, `T1020_EXIT=7`; broker: clean software exit, device
  healthy). Arms F and L finished in it; arm T's last clips came from job 409 (176.4 s, exit 0). Job 349 (dense and
  default) took 417.2 s. 18.4 box-minutes in all, every job 600 s preemptable.
- Blind look of the cause arms: one pass an arm, one fresh opus rater an arm on the sheets only (ratings and keys:
  `<sheet>/blind/cause-<arm>-ratings.txt`, `cause-<arm>-key.json`, `cause-ratings-unblinded.json`).
  - L (3 low-res forwards, dense last): worse picture on 20 of 20 (clearly 11), more artifacts on 19; imaging
    0.7210 -> 0.7077 (lower on 16). MISSES: the low-res forwards are the cause.
  - F (low-res off, Sol on the last forward): same on 16, F slightly worse on 1 (seed 9), dense on 3; imaging
    +0.0014; background 0.280 -> 0.286 px; 8.41 s a clip. HOLDS.
  - T (first 2 low-res at 2/3, dense): T worse on 7, dense worse on 10, same 3; imaging +0.0131; background
    0.277 -> 0.324 px (mean ratio 1.48, seeds 1, 7, 8, 16 at 1.7x or more; seed 8's bands along the top and bottom
    are unexplained and unwatched); 6.76 s a clip. HOLDS by the rule; no default from this task.
- Landed on ltx-rt at 10:22 PST: `f8748586bc9` (`SOL_COUNT_LOWRES_DEFAULTS` deleted) and `0177141a772` (the cell
  leaves `LOWRES_DEFAULTS`); the same trees as 6b842c93a28 and d0f4ee808a8, messages reworded with the cause and
  8.41 s. `ttp checks --target origin/ltx-rt`: 4 of 4 passed; its 5x rerun of the added tests was skipped (the LTX
  script collects none), so `test_lowres_steps_minimax_h3.py` ran 5 times by hand: 42 passed each. Lean-code check:
  pass, no findings (run 3664 ponytail.json).
- Notes to sulphur: f5487f71893ea37d (arm F's per-seed rows, reply to 305315c52c01a2c2) and 608d8f5162e7fc5f (the
  miss, the commits, what jobs return to; reply to 9a02652a5fc5d9ee).
- Gap row: `fasth3-gap-row low-res 0 0177141a772 1020` (the row had 3.36 s from #1006). Receipt on o93 recorded.
- Sheet: VERDICT.txt has a CAUSE section and index.html is rebuilt with it.
- Open, for a later task if ordered: T as a default for this cell (saves 1.65 s against today's 8.41 s) needs its
  background watched on seeds 1, 7, 8, 16 and a second blind pass; T with Sol on its last forward was not run.
