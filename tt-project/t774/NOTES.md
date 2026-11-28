# Task 774: step cache (First Block Cache) for 50-step MiniMax H3

Times PST. Code: branch `ttp/t774-step-cache-first-block-cache-for-50-step`, head b4c28601d55 (= fbdc36cd1a9 of the
first attempt, cherry-picked onto origin/ltx-rt aedc3555778; the one conflict, `_step_cache` beside ltx-rt's
`_set_sol_attention` in `pipeline_minimax_h3.py`, keeps both). Switch `MINIMAX_H3_STEP_CACHE="<threshold>[,<warmup
steps>[,<max reused in a row>]]"`, unset = off. No notes commit on the branch: it lands on ltx-rt by fast-forward.

CPU tests (11-27 10:02): `LD_LIBRARY_PATH=$W/build_Release/lib TT_METAL_HOME=$W PYTHONPATH=$PWD:$W/ttnn:$W/tools
python -m pytest --rootdir=. -q models/tt_dit/tests/unit/test_minimax_h3_step_cache.py
models/tt_dit/tests/models/minimax_h3/test_scheduler_minimax_h3.py .../test_policy_minimax_h3.py` with
W=/home/smarton/fasth3/data/t774/tree and the root's python_env: 201 passed, 1 skipped. The new test file on the base
commit's code (git archive of aedc3555778 + the test file): collection error, `ImportError: cannot import name
'step_cache'`. The commit was made with `SKIP=black,check-models-do-not-import-tests`: black reformats unrelated
lines of the two existing files, and the import hook fails on models/tt_dit/tools/diffvae_bench.py (not ours).

## Device runs
All on blx04 through the broker, base h3 as sulphur serves it (50 steps = 49 forwards, bucketed, untraced, dense
ladder, 1344x768), model code = snapshot `bfbdc` (fbdc36cd1a9 on #769's tree), build b6a4576a6e21.
- Since 11-27 10:00 the jobs run on `/home/smarton/fasth3/data/t774/tree`, a reflink copy of #769's built worktree
  (TREE_HEAD c4fd100bf553; equal to the snapshot outside models/tt_dit when copied), because #769 is done and its
  worktree can go. run774.sh has no df/du check any more (rule #804).
- Pick (plan c2, jobs 801, 815, 843, about 25 box-minutes; data `data/t774/pick_f158/`): device L1 against torch
  0.99971; off against a never-reusing cache: equal output, step 1.191 s against 1.200 s.

| 6 s clip | threshold | wall s | reused of 49 | computed step s | reused step s | denoise s |
|---|---|---|---|---|---|---|
| dump_ex1 (first clip of the job) | none | 72.05 | 0 | 1.2103 | - | 70.83 |
| dump_ex2 | none | 60.65 | 0 | 1.2115 | - | 59.52 |
| trial_0_ex1 | 0.06276 | 32.56 | 25 | 1.2090 | 0.0369 | 30.07 |
| trial_1_ex1 | 0.08807 | 26.52 | 30 | 1.2136 | 0.0406 | 24.58 |
| trial_1_ex2 | 0.08807 | 24.24 | 31 | 1.2105 | 0.0376 | 23.09 |
| trial_2_ex1 | 0.13306 | 18.41 | 36 | 1.2103 | 0.0385 | 17.26 |

  Reconcile trial_1_ex1: 19 x 1.2136 + 30 x 0.0406 = 24.28 s of 24.58 s denoise (0.3 s: scheduler and host steps).
  First pass on ex1 (post774.sh on the pick clips, `data/t774/posttest/`): PSNR against the uncached clip 21.6 /
  22.7 / 18.7 dB for 0.063 / 0.088 / 0.133; loudness -8.9 / -8.9 / -8.4 LUFS against -9.0; the overview sheet shows
  the same scene with content differences and no smearing at that scale. One prompt, one seed: no verdict.
- A/B and quality set (plan c3, launched 11-27 10:05 as detached `chain774c3`, log and rc in `state/runs/3179/`):
  `ab6` = 6 s, ex1 and ex2 x seeds 0-4, arms off:0.06276:0.08807:0.13306 back to back per prompt and seed, mp4 kept
  -> `data/t774/out_ab_f158/`; `ab10` = 10 s (243 frames), ex1 x seeds 0,1, arms off:0.08807:0.13306 ->
  `data/t774/out_ab_f243/`. Expected about 6 jobs, about 55 box-minutes (update B: every arm in the same job, the
  model loaded once per job; nothing finished is re-run). Job ids: `tt-project/t774/c3.results`.
  Then drive774c3.sh runs post774.sh (firstpass.txt, sheet in `/home/smarton/fasth3/private/t774-stepcache/`),
  `fasth3-score --list out_ab_f158/vb.list` (40 clips, exabox), sum774.py -> `data/t774/summary_c3.txt`, and
  lpips774.py -> `out_ab_f158/lpips.txt` (best effort).

## Result (18:55 PST 11-27): measured, verdict written, handed off for review

Branch `ttp/t774-step-cache-first-block-cache-for-50-step`, head 0b096124198: one code commit, rebased on
origin/ltx-rt d7b4928b5ca (one conflict in pipeline_minimax_h3.py: ltx-rt's `_denoise_lowres` and our `_step_cache`
both added after `_set_sol_attention`; both kept; `git range-diff aedc3555778..b4c28601d55 origin/ltx-rt..HEAD`
shows only context lines differ). CPU tests 201 passed, 1 skipped; `ttp checks --target origin/ltx-rt` 5 passed.
The opus ponytail review ran on b4c28601d55 (no block finding) and was not rerun for the identical diff.

6 s (158 frames), 10 clips per arm, blx04 jobs 853 859 864 868 870 (`data/t774/summary_c3.txt`):
| arm | whole clip s | denoise s | reused of 49 | computed step s | reused step s | speedup |
|---|---|---|---|---|---|---|
| off | 61.41 | 59.83 | 0 | 1.2207 | - | 1.00 |
| 0.06276 | 31.36 | 29.73 | 24-26 | 1.2126 | 0.0374 | 1.96 |
| 0.08807 | 25.27 | 23.71 | 30-31 | 1.2120 | 0.0377 | 2.43 |
| 0.13306 | 18.74 | 17.21 | 36 | 1.2105 | 0.0367 | 3.28 |

10 s (243 frames), 2 clips per arm, jobs 872 874, speed only (no clips saved): off 110.34 s; 0.08807 45.54 s
(30 reused, 2.42x); 0.13306 36.98 s (34 reused, 2.98x); computed step 2.21 s, reused 0.056 s.
Reconcile (0.08807, 6 s): 18.5 x 1.212 + 30.5 x 0.0377 = 23.57 s of 23.71 s denoise; 0.13 s is scheduler and host
steps. Whole clip = denoise + VAE decode (0.87-2.2 s) + encode and export.

Quality: `/home/smarton/fasth3/private/t774-stepcache/VERDICT.txt` (VBench per arm, motion measure from
`motion774.sh` -> `out_ab_f158/motion.txt`, the look over all 20 sheets). 0.06276 passes cleanly. 0.08807 and 0.13306
show no artifact and level VBench on four dimensions; their cost is slightly lower motion (frame difference -6% and
-9%; dynamic degree flag on 3 and 4 of 10 clips against 5) and a different sample of the prompt on several seeds.
Target 2.5x is met at 0.13306 if that cost is accepted. Default stays off.

Open for the review and after: play the `sbs_*` clips; 10 s quality (no clips saved); LPIPS (no lpips module in the
VBench env or python_env; `out_ab_f158/lpips.txt` holds only the traceback); the device evidence is from
fbdc36cd1a9 on #769's tree, the branch has CPU tests only; the cache was not run with H3_SOL_ATTN=1 or with
MINIMAX_H3_LOWRES_STEPS. Ledger entry #6440 keeps `data/t774` and the sheet folder until 2026-12-04 10:05 PST.

## Plan c3 progress (10:17 PST 11-27)

- Job 851 (ab6.1, 10:03-10:10 PST, 6.4 box-minutes): 0 clips. Its warm clip took 223.3 s
  (encoder 25.8, denoise 61.6 for 3 steps, audio 104.6, VAE 31.3): the first run on the frozen
  tree, so its compiled-kernel cache was most likely cold. After it 136 s were left and the first
  clip needed 146 s, so the job ended clean (`[t774] done 0 clips this job`). Not a failure, not
  a measurement; nothing to redo.
- Job 853 (ab6.2, submitted 10:14 PST): pipeline built in 89 s, warm clip steady 1.19 s/step:
  the cache is warm now. About 3 sets of 4 arms fit a job, so ab6 needs about 4 more jobs.
