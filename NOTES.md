# t769 notes (10Eros-Max non-attention matmuls; batch member #774 below)

## State 2026-11-27 15:50 PST (#858, run 3224): ltx-rt merged in for the checks, off arm of the repeat done, read this first

- `ttp checks` failed on tip 346bc0068283 (run 3220's detached run) before any check ran: the new push check
  `tt-project/harness/checks/h3-host-tests.sh` (#843) needs
  `models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py`, which is only on ltx-rt after this
  branch's fork point (10ec0ea5585). Fix: merge of origin/ltx-rt 98bac7b10f3e, commit f08aae48c712. One conflict, in
  `pipeline_minimax_h3.py`: #774's `_step_cache` and ltx-rt's `_set_sol_attention` / `_denoise_lowres` were added at
  the same place; both kept as they are. Checked: the merged file against ltx-rt shows only our changes, against the
  old tip only ltx-rt's. The merge commit skips the `black` hook, which wanted to reflow two files the merge only
  carries. #769's four files are the same before and after the merge, so the code head stays 9946d9659952.
- On f08aae48c712: 40 CPU tests pass (the two #769 files, 23, and #774's step cache file, 17) and `ttp checks` passed
  (4 checks, run 3224).
- Repeat pair, off arm: blx04 job 877, exit 0, six clips (`/home/smarton/fasth3/data/t769/out_rep6off_f158/`).
  fl2v seeds 0-2: 1167, 1168, 1170 ms/step; e2e 11.77, 12.08, 11.19 s; without the VAE decode stage 10.13, 10.15,
  10.12 s; VAE 1.63, 1.94, 1.06 s. The host `blend` rows of its log run from 0.11 to 1.93 s: the VAE stage moves by
  about 0.9 s inside one arm, so "not slower" is judged per step and on e2e without that stage.
- Defaults arm (`d6r`): at 15:46 PST still to be submitted; the chain (pid 3332151, log
  `tt-project/state/runs/3214/chain858g.log`) retries every 30 s while another FastH3 job (#863's) holds our one
  place on blx04. Nothing is lost and nothing is resubmitted by hand.
- The wait ends the task without a model run: once `tt-project/state/runs/3214/chain858g.rc` is there,
  `tt-project/t858/final858.py` reads the pair (rule in the next section) and writes the `done` hand-off from run
  3224's waiting hand-off, or exits 3 and wakes a worker.

## State 2026-11-27 15:35 PST (#858, run 3220): the final hand-off is written without a model run

- Round 1 (below) stands: both lengths ran with the defaults, the look passes, the steps are faster at both lengths;
  the 6 s e2e was 0.43 s higher only in the VAE decode's host clip assembly (not this change's; #864 lands its fix).
- The 6 s repeat pair (chain858g, `tt-project/t858/g858.plan`; blx04 job 877 first) is read by
  `tt-project/t858/final858.py`, the wait's `on_pass_cmd`. It writes the pair's table to
  `/home/smarton/fasth3/data/t769/fl2v858/repeat.txt` and, on a pass, the `done` hand-off with the landing follow-ups
  (`followups858.py`). Pass, on the three fl2v clips per arm (medians): the defaults are not slower per step and not
  slower in e2e without the VAE decode stage.
- Not a pass (exit 3: a job failed, clips missing, or the defaults slower): a worker wakes, quotes the job log's last
  20 lines and first error line, and hands back with the numbers and the pick between sweeping the pins at 9728 and
  6592 rows and keeping fl2v on today's settings. Do not widen the work.
- `ttp checks` on that tip (346bc0068283) failed on a scope error of a new push check: see the section above.

## State 2026-11-27 15:27 PST (#858, run 3214): fl2v round 1 read, 6 s repeat pair running, read this first

Finding 1 is done (section below). Finding 2, round 1: blx04 broker jobs 856 (defaults, 10 s), 858 (off switches,
10 s), 861 (defaults, 6 s), 863 (off, 6 s), all exit 0, no crash (`tt-project/t858/f858.results`).

| clip | arm | ms/step | e2e s | denoising s | VAE decode s | of it host `blend` s |
|---|---|---|---|---|---|---|
| 10 s (243 frames) | off | 2233 | 20.27 | 17.96 | 1.60 | 0.32 |
| 10 s | defaults | 1907 | 18.57 | 15.33 | 2.38 | 1.10 |
| 6 s (158 frames) | off | 1168 | 11.08 | 9.46 | 1.00 | 0.21 |
| 6 s | defaults | 1102 | 11.51 | 8.91 | 1.96 | 1.17 |

- Steps: defaults faster at both lengths (10 s: 326 ms/step, 6 s: 66 ms/step). e2e: 10 s 1.70 s faster; 6 s
  0.43 s slower, all of it in the VAE decode's host `blend` row (clip assembly on the host; the change has no
  decode code). The blend ran 0.06 to 3.62 s over the eight clips of the four jobs (cold clips: defaults 3.62 and
  2.14, off 3.51 and 0.06) with the decode's device time equal (6 s cold: 1.33 against 1.35 s). #769's job with one
  group of settings (`out_balanced_f243`, nine clips in a row) has VAE stage times from 1.44 to 2.92 s. #851's
  README names the cause: the blend stalls on new memory pages when blx04's host is busy.
- Clips: `/home/smarton/fasth3/data/t769/out_fl2v{def,off}_f{243,158}/fl2v_ex1_s0.mp4`.
- Look (`/home/smarton/fasth3/data/t769/fl2v858/strip_f<n>.png`, `ends_f<n>.png`, `mid_f<n>.png`; look858.py, root
  commit 33725b9c901): at both lengths the default clip's first and last frames follow the given images (first
  29.4 and 29.5 dB, last 31.9 and 32.4 dB; off 29.2/29.9 and 32.0/32.5). No tile seams, bands or blocks in the
  quarter, middle and three-quarter frames at full size. Both arms show white panels with bags, the car, the owl
  and the logo beside the scene in the middle of the clip: the fl2v prompt of ex1 describes a reference sheet, and
  the off clip has the panels too, so they are not from the change. The two arms differ in content (mean 15.1 and
  16.8 dB between them), as two runs of a generative model with different arithmetic do; neither looks worse.
- Remaining gap to NVIDIA's 3.7 s for the 10 s clip (msg #990): 18.57 s with the defaults, about 14.9 s to go.

Repeat pair (why: "not slower" at 6 s rests on one pair whose e2e went the wrong way for a reason outside the
change, and in both pairs the defaults job ran first): plan `tt-project/t858/g858.plan` (root commit 33725b9c901),
off first, then defaults, 158 frames, set `speed` (ex1, seeds 0-2, t2v and fl2v, no mp4), launched 15:27 PST as
`ttp detach chain858g` from run 3214. State and results: `tt-project/t858/g858.{state,log,results,done}`. Outputs:
`/home/smarton/fasth3/data/t769/out_rep6{off,def}_f158/`.

Next (the wake after chain858g ends):
1. `cat tt-project/t858/g858.results tt-project/t858/g858.done`. A failed job: last 20 log lines and first error line.
2. `python tt-project/t769/sum769.py rep6off rep6def`; per clip `sections` in `gen_*.json`, and the `blend` rows in
   each `run.log`. Judge on the three fl2v clips per arm: ms/step, e2e, and e2e without the VAE stage.
3. Pass (defaults not slower in the steps, and the e2e gap follows the host blend, not the arm): write it here, run
   `ttp checks`, build the follow-ups with `python -I tt-project/t858/followups858.py "fl2v checked on blx04 jobs
   856, 858, 861, 863 and <repeat ids>: <one line>"`, hand off done with `no_push`. Fail (defaults slower in e2e again
   with a fast blend in the off job only): hand back with the numbers and the pick between sweeping the pins at 9728
   and 6592 rows and keeping fl2v on today's settings; do not widen the work.

## State 2026-11-27 10:37 PST (#858, run 3190): fix of review #852, first fl2v chain launched

Task #858 fixes review #852's two findings on this branch. It does not push: #859 re-reviews first.

Finding 1 (cuts, CPU only): done.
- `45abe222602b`: the sixth field of `MINIMAX_H3_AGMM_PIN_<K>_<N>` is gone (`_pin_override` equals b6a4576a6e21's),
  the `ep = ...` rewrap is reverted, `test_pin_override_reaches_bucketed_pins`, `test_default_mode` and
  `test_caller_mode_beats_flag` are deleted, `test_ff_up_and_qkv_flags` lost its mode parametrize.
  `test_balanced_lists_only_the_layers_it_changes` is deleted whole: without its two Wormhole asserts only an assert
  that `test_bucketed_attention_pins` already makes was left.
- `9946d9659952`: that test's docstring rewrapped to 120 columns (ponytail note). Code head: `9946d9659952`.
- The two test files: 23 passed on `9946d9659952` (run 3190 `out/clip-1.log`). `ttp checks` on `45abe222602b`: rc 0
  (the 7 `test_ltx_dit_trace_reload.py` failures are on the base too); rerun on `9946d9659952`: rc 0 too (run 3190 `checks.json`).
- Ponytail lane (opus, fresh context): no block findings.

Finding 2 (fl2v on blx04 with the defaults): chain running.
- Driver: `tt-project/t769/run769.sh` set `fl2v` (root commit dd8202ab26b): fl2v, ex1, seed 0, one warm clip
  then one saved clip, bucketed path. Snapshot `b858` = `45abe222602b` (model code equals the code head's).
- Plan `tt-project/t858/f858.plan`: d10/o10 = defaults/off switches at 243 frames, d6/o6 at 158 frames.
- Chain: `tt-project/t858/chain858.sh` with `tt-project/t858/blx04-submit.sh` (t769's without the no-device refusal,
  as t813 and t856; root commit 83d7bc4ee5f), launched 10:26 PST as `ttp detach chain858` from run 3190.
  State, log, results: `tt-project/t858/f858.{state,log,results,done}`. First job: blx04 broker job 856 (d10).
- Outputs: `/home/smarton/fasth3/data/t769/out_fl2v{def,off}_f{243,158}/` (`fl2v_ex1_s0.mp4`,
  `gen_fl2v_ex1_s0.json`, `arm.json`, `run.log`, `complete_fl2v`).

Next (the wake after the chain ends):
1. `cat tt-project/t858/f858.results tt-project/t858/f858.done` (job ids, exits; 0 in .done = all four lines ok).
   A failed job: quote its log's last 20 lines and first error line (`/var/log/tt-device-broker/*_<id>.log`).
2. Numbers: `python tt-project/t769/sum769.py fl2voff fl2vdef` (ms/step and e2e per clip, gap of defaults).
3. Look: `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I
   tt-project/t858/look858.py` writes `/home/smarton/fasth3/data/t769/fl2v858/strip_f<n>.png` and `ends_f<n>.png`
   (given first and last images beside the clips' frames). Read the PNGs: first and last frames follow the given
   images, no seams or artifacts, defaults not worse than off.
4. Pass: write the numbers and clip paths here and in the hand-off. The follow-ups for the hand-off come from
   `python -I tt-project/t858/followups858.py "fl2v checked on blx04 jobs <ids>: <one line>"` (root commit
   e0ec989ae50): run 3171's landing spec with the code head `9946d9659952`, `45abe222602b` split by stage, 23 tests,
   and the pick test below; the held draft-PR spec unchanged. Fail: quote the log, do not widen the work; hand back with the pick between sweeping
   the pins at 9728 and 6592 rows and keeping fl2v on today's settings.

Pick test (10:35 PST, temp worktree, removed): on origin/ltx-rt `98bac7b10f3e` the ten code commits pick cleanly in
history order, tree `2112de08aef2` (23 passed). By stage: stage 1's three commits plus `45abe222602b`'s hunks in
`agmm_config.py` and `test_minimax_h3_agmm_pins.py` give tree `267cb9379719` (18 passed); stage 2's five plus the
rest of `45abe222602b` and `9946d9659952` give the same final tree.

First fl2v result (job 856, defaults, 10 s): 18.57 s e2e (denoising 15.33, VAE decode 2.38), about 1907 ms/step, no
crash; first frame against the given first image 29.4 dB, last 31.9 dB. Job 858 (off switches, 10 s) went in at
10:33 PST.

## State 2026-11-27 09:50 PST (run 3171): finished, read this first

Both stages are kept; the hand-off is `tt-project/state/runs/3171/result.json` (status done). Nothing is landed.
- The spec changed while the scoring ran, so the wake did not run `final769.sh`; this run ran its judge by hand:
  `python tt-project/t769/final769.py <vb> <vb-exa-check> 920286a01ad8`, rc 0 (all 20 clips scored, Slurm job 241570).
- VBench, 5 seeds, 10 s clips, against today's output (`vb/vbench_balanced.txt`, `vbench_lofi.txt`,
  `vbench_rail.txt`): no dimension of stage 1 or stage 2 is "lower" by #707's rule.

  | dimension | today | seed sd | stage 1 (gap, se) | stage 2 (gap, se) | rail, not in the code (gap, se) |
  |---|---|---|---|---|---|
  | subject_consistency | 0.9649 | 0.0093 | 0.9661 (+0.0013, 0.0019) | 0.9655 (+0.0006, 0.0016) | 0.9627 (-0.0022, 0.0017) |
  | background_consistency | 0.9830 | 0.0018 | 0.9830 (+0.0000, 0.0008) | 0.9834 (+0.0004, 0.0015) | 0.9833 (+0.0003, 0.0011) |
  | motion_smoothness | 0.9947 | 0.0001 | 0.9949 (+0.0001, 0.0001) | 0.9946 (-0.0002, 0.0001) | 0.9947 (-0.0000, 0.0001) |
  | imaging_quality | 0.7683 | 0.0069 | 0.7609 (-0.0073, 0.0042) | 0.7666 (-0.0017, 0.0046) | 0.7594 (-0.0089, 0.0036) |

  Stage 1 alone is 0.0073 lower on imaging_quality (1% of the score, 1.7 standard errors: "outside spread, not
  significant"). Stage 2 contains stage 1's pins and is only 0.0017 lower, and the rail arm, whose math is closer
  to today's than stage 2's, is 0.0089 lower ("lower"): at 5 seeds a gap of about 0.007 on this dimension is noise.
- Audio, judged by its own quality (user msg 1179), the same measures for today's output and both stages
  (`tt-project/t769/audio769.py`, `asr769.py`, root commit a4faf265a00; results
  `/home/smarton/fasth3/data/t769/audio/audio.txt`, `speech.txt`). Mean of 5 seeds (sd):

  | measure | today | stage 1 | stage 2 |
  |---|---|---|---|
  | loudness, LUFS | -12.2 (0.9) | -12.4 (1.0) | -12.2 (0.9) |
  | loudness range, LU | 2.5 (0.4) | 2.6 (0.5) | 2.7 (0.7) |
  | true peak, dBFS | -0.5 (0.3) | -0.5 (0.3) | -0.6 (0.2) |
  | samples at full scale, % | 0.20 (0.08) | 0.18 (0.08) | 0.23 (0.06) |
  | quiet floor, dBFS (10th percentile of 50 ms RMS) | -48.8 (3.5) | -48.7 (4.1) | -48.8 (3.7) |
  | energy in the voice band 300-3400 Hz, % | 77.2 (9.0) | 76.8 (8.7) | 76.8 (9.4) |
  | words of the scripted line heard (distil-whisper large-v3), % | 100 | 100 | 100 |

  The prompt has a spoken line (the owl's 20 words); the recognizer hears all 20 in all 15 clips. Lip sync was not
  measured. The 0.2% of samples at full scale is in today's output too.
- Pick test on today's ltx-rt `aedc35557784` (15 commits past the fork point, the sparse ring attention balance
  work): #769's 8 code commits cherry-pick cleanly in history order and grouped by stage, both giving tree
  `1bf3ca05c7d8`; the two test files pass there (36 passed, t769's ttnn build). The scratch worktree is removed.
- Still unmeasured, and the landing task's e2e covers both: the delivered head on a device (the token refiner's
  to_qkv stays HiFi2; the scored stage 2 clips ran it at LoFi), and #769 on top of today's ltx-rt attention work.

## State 2026-11-27 08:55 PST (run 3155)

Only the VBench verdict is open, and the last step is a script.
- Scoring moved to an exabox node's CPUs: blx04's places took 18-24 min a clip (2 of 20 done by 08:40 PST).
  `fasth3-score --exabox --list /home/smarton/fasth3/data/t769/q/clips-exa.txt` runs detached as `score769x`
  (run 3155; log and rc file `tt-project/state/runs/3155/score769x.log`, `.rc`): Slurm job 241570 on
  bh-glx-120-a07u02, CPU only, 30 min limit, submitted about 08:42 PST, 19 clips. At 08:54 PST it was still
  pending behind #790's scoring job 241567 on that node (started 08:41 PST, ends by 09:11 PST), so it ends by
  about 09:41 PST at the latest (`tt-project/exabox/JOBS.md`). The list is the 20 ex1 clips
  (logs in `vb/<tag>.log`) plus `chk_t2v_ex1_s0`, the base s0 clip again (log in `vb-exa-check/`), to compare an
  exabox score with blx04's. A rerun of the same command adopts the job and skips scored clips.
  after769c (run 3110) still scores on blx04; a clip scored twice is harmless (the last `VB ` line wins, and
  final769.py compares the two).
- Last step: `tt-project/t769/final769.sh` (root commit `2e58f05cc50`), the wait's on_pass_cmd. It runs
  `final769.py <vb> <vb-exa-check> <head>`: vbsum769's rule on balanced and lofi against base (4 dimensions, 5
  seeds), writes `vb/vbench_<arm>.txt`, and prints the whole `done` hand-off (tables, verdicts, both follow-up
  specs). rc 3: scores missing; 4: a dimension is "lower" (step 3 of "Final wake" below); 5: a clip scored on two
  machines differs by over 1e-4. On those a worker judges; the hand-off text lives in final769.py.
- Eyes: strips of all 5 seeds of balanced and of lofi looked at (`q/cmp/strip_<arm>_t2v_ex1_s<0-4>.png`): same
  scene and layout as base, sharp text, no seams or artifacts; small details differ the way seeds do.
- CPU on `920286a01ad8`, 08:47 PST: `test_minimax_h3_agmm_pins.py` and `test_minimax_h3_mm_fidelity.py`: 36 passed.
- `ttp checks` (run 3125) passed on `920286a01ad8`: 3 checks; 7 tests of `test_ltx_dit_trace_reload.py` fail the
  same way on the fork point.
- ltx-rt today is `db64696263a`, 13 commits past the fork point. A test merge of the branch conflicts in one place,
  `pipeline_minimax_h3.py`, and that is #774's `_step_cache` against ltx-rt's `_set_sol_attention`: not this
  task's commits. origin/main has `minimax_h3/agmm_config.py` already.
- Reconciled (8 x ms/step + rest of the denoise loop + outside the denoise = e2e s): 10 s today 16.92 + 0.11 +
  1.76 = 18.79, after both stages 15.54 + 0.09 + 1.77 = 17.40; 6 s today 9.62 + 0.12 + 1.21 = 10.95, after
  both stages 8.46 + 0.12 + 1.18 = 9.76.

## State 2026-11-27 07:50 PST (run 3125)

Head `920286a01ad8`. Code is in its likely final form; only the VBench verdict is open.
- `9fc5df0709c0`: stage 2 delivery. A pruned checkpoint on Blackhole runs FF up and to_qkv at LoFi by default
  (`transformer_block_minimax_h3.py`, `lofi_default`); `MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2` and
  `MINIMAX_H3_QKV_MM_FIDELITY=hifi2` restore HiFi2. The edge-block rail (`MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS`,
  `keep_hifi2`) is removed: it cost about 6 ms/step and its frame check was no closer to base than plain LoFi.
  To bring it back: `git revert` is not clean; re-apply `7c2275e0acbe` by hand.
- `920286a01ad8`: comments only (review nit, slop line).
- CPU on this head: `models/tt_dit/tests/unit/test_minimax_h3_agmm_pins.py`, `test_minimax_h3_mm_fidelity.py`,
  `test_minimax_h3_step_cache.py`: 53 passed. `test_minimax_h3_mm_fidelity.py` on the base's model code
  (`b6a4576a6e21`): 14 failed, 3 passed.
- Ponytail review (opus, run 3125, this task's diff without #774's hunks): no block findings. Nits: the pins'
  comment (fixed), `self.ff1_compute_kernel_config` could be a local (kept: `test_t769_batch.py:166` sets it),
  squash to one commit per stage at landing.
- `ttp slop --diff b6a4576a6e21..HEAD`: "models: magic +6 (longest function now 400 lines)" (the pin tuples).
- `ttp checks --target origin/ltx-rt --detach` started on `920286a01ad8` (run 3125): result with
  `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/3125`.
- Scoring: `clips.txt` cut to the 20 ex1 clips (seeds 0-4; base/balanced interleaved, lofi, rail) and
  `dynamic_degree` dropped (root commit `a46b2e8f6fff`): by #707's rule it decides nothing and it is half the time.
  Driver after769c (run 3110) still runs; rows in `readout/rows.txt` (2 + one per clip).
- Stills: `/home/smarton/fasth3/data/t769/q/still_balanced_ex1_s0.png`, `still_lofi_ex1_s0.png`; videos
  `/home/smarton/fasth3/data/t769/q/out_<arm>_f243/t2v_ex1_s0.mp4`. Strips looked at (balanced, lofi, ex1 s0): same
  scene and layout as base, sharp text, no seams or artifacts; small shifts in framing only.
- Second worktree `data/t769/t769b` removed.
- A rerun of `test_t769_batch.py` on this head: check that its `base` and `balanced` arms set both fidelity flags
  to hifi2 themselves (the model default is LoFi now).
- o144 (user msg #1143): changes nothing here (the gate is VBench plus eyes already; PSNR decides nothing).

### Speed A/B (exabox Blackhole Galaxy 4x8, same job and node per pair; `readout/readout.md`)

| clip | arm | ms/step | denoising s | e2e wall s | paired vs previous stage |
|---|---|---|---|---|---|
| 10 s | base (accurate pins, HiFi2) | 2115.2 | 17.03 | 18.79 | |
| 10 s | balanced (stage 1) | 2023.2 | 16.29 | 18.04 | -92.0 ms/step, wall -0.73 s (1 pair) |
| 10 s | balanced + FF up LoFi | 1954.7 | 15.74 | 17.49 | -68.9 ms/step, wall -0.55 s (1 pair) |
| 10 s | balanced + to_qkv LoFi | 1979.7 | 15.94 | 17.70 | -43.0 ms/step, wall -0.34 s (1 pair) |
| 10 s | balanced + both LoFi (stage 2) | 1942.3 | 15.63 | 17.40 | -98.6 ms/step, wall -0.78 s (1 pair) |
| 6 s | base | 1203.0 | 9.74 | 10.95 | |
| 6 s | balanced (stage 1) | 1132.5 | 9.14 | 10.33 | -69.4 ms/step (se 2.9), wall -0.55 s (2 pairs) |
| 6 s | balanced + both LoFi (stage 2) | 1057.1 | 8.58 | 9.76 | -71.1 ms/step (se 5.6), wall -0.57 s (3 pairs) |

Thin at 10 s: each of a run's 6 jobs reloaded the model and an arm's first clip per job is cold, so one warm pair
per comparison. Support: the unpaired means agree (lofi -80.9, ffup -68.5, qkv -43.5 against balanced), the 6 s
pairs have se 3-6, the op sweeps predicted about 75 ms/step for stage 1, blx04 job 744 showed about 100.
Both stages and both families pass the 38 ms/step rule.

Matmul time left per step after stage 2, 6 s clip, timers on (slower than a plain clip; no 10 s diag exists):
FF down 172.2, FF up 118.8 (base 173.8), to_qkv 96.8 (base 133.3), to_out 86.7, 8 small others 30.9; all 505.4
(base 594.6).

### Quality so far
Frame check (`q/cmp/table.txt`, 6 pairs): balanced, lofi and rail within the seed spread on motion and sharpness.
PSNR 16-17 dB for every arm (drift; decides nothing). VBench pending.

### Final wake (probe: rows.txt has more than 16 lines, or the driver ended)
1. `tail /home/smarton/fasth3/data/t769/readout/rows.txt`; summary as `after769.sh` line 101 does, for
   `base balanced lofi` on `/home/smarton/fasth3/data/t769/vb` (4 dimensions).
2. An arm passes when no dimension is "lower, outside spread". balanced and lofi pass: verdict keep for both stages;
   `ttp checks --result .../runs/3125` must be clean; write the `done` hand-off (it stops after769c; rail's scores
   are not needed): tables above, per-op table, verdicts with paths, test ids, job ids (have.txt), commits, the
   landing spec and the draft-PR follow-up (user #494), the notes on bucketed-only pins and the refiner's to_qkv
   (runs X and Y ran the older code where the refiner's to_qkv was LoFi too; the delivered code keeps it HiFi2),
   `ttp obligation receipt o93`.
3. lofi fails: wait for rail's 5 clips; rail passes: re-apply `7c2275e0acbe` with default "2,3". Both fail: make the
   two flags' default HiFi2 again (stage 2 shelved; take the flags out). balanced fails: the fp32-on fallback pins
   (same blockings, subblock (2, 2)); that needs its own speed check.
4. Landing takes only #769's commits (`6416a68287ed`, `5664d0bbdea5`, `b113066194dd` = stage 1; `4b78db4b90bf`,
   `7c2275e0acbe`, `833ca7edf4e3`, `9fc5df0709c0`, `920286a01ad8` = stage 2), squashed to one per stage; never
   #774's `fbdc36cd1a9f`.


## Where it stands (2026-11-27 01:55 PST)

Branch `ttp/t769-10eros-max-non-attention-matmuls-user-97`, base origin/ltx-rt `b6a4576a6e21` (also the build).
Code commits: `6416a68287ed` stage 1 pins (provisional) + tests, `4b78db4b90bf` stage 2 flags + test,
`5664d0bbdea5` pin override sixth field, `7c2275e0acbe` `MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS` (plan #775's rail),
`fbdc36cd1a9f` #774's step cache (host code + 17 tests), `b113066194dd` the swept BH BALANCED pins (stage 1's
delivery commit: pruned 10Eros on Blackhole already defaults to BALANCED, `MINIMAX_H3_AGMM_MODE=accurate` restores
today's table). All Python only. origin/ltx-rt has moved to `f5a3c0431f34` (compiled sources differ): the branch
stays on its base for the A/B (both arms on one tree); the landing step rebases and runs one e2e on the exact head.

The e2e A/B moved to exabox (00:55 PST 11-27 update, user: one load per job, every arm in the same job on the same
node, both nodes). The old one-arm blx04 chains A (`chain769a4`), B (`chain769b`) and the VBench watcher `vb769ab`
were stopped by pid group at about 01:40 PST; their finished units stand (sweeps 9216 and 6112, and `bal10`'s job
744). Chain C (`chain774c`, #774's) was left running; its submits go through `blx04-submit.sh`, so blx04's hold
gates it.

Batched runs (driver `tt-project/t769/test_t769_batch.py`, job script `tt-project/t769/exa769.sh`, root commit
`d108127bdff5`; the driver builds the pipeline once and switches the arm in the live blocks, `_apply_arm`, with a
start-up check that re-applying the built arm changes nothing). Arms: `base` (accurate, HiFi2 = today), `balanced`
(stage 1), `ffup` / `qkv` (balanced + one LoFi family, speed only), `lofi` (balanced + both), `rail` (lofi with
`MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS=2,3`). t2v only: exabox has no converted VAE encoder for fl2v, and a measurement
job may not convert weights.
- X = run `t769-x-1127T094159`, tree `t769`, node bh-glx-120-a07u08 (build job 240141 first): 10 s, case ex1,
  seeds 0-4, the four quality arms saved as mp4, `ffup` and `qkv` in the first 4 rounds, then a per-op diag clip
  for base, balanced and lofi.
- Y = run `t769-y-<stamp>` (the name is the `run=` line in `tt-project/state/runs/3024/submit-y2.log`, rc in
  `submit-y2.rc`; the submit was started detached at 01:50 PST and first waits for the `exabox` lock), tree `t769b`
  = a second git worktree of this branch's head at `/home/smarton/fasth3/data/t769/t769b` (a tree with a queued
  job of ours cannot be re-sent, and `submit.sh` resolves links, so a link to this worktree was refused: rc 5),
  node bh-glx-120-a07u02: 6 s, case ex1, seeds 0-3, four arms, no mp4, diag; then 10 s, case ex2, seeds 0-4, the
  four quality arms saved. Once Y has ended: `git worktree remove /home/smarton/fasth3/data/t769/t769b`.
Both `--time 10 --repeat 6 --wait-node 60`. Job count: 2 CPU-only build jobs, then about 4 device jobs per run
(the first mostly compiles kernels for the new tree) = about 8 jobs, 80 box-minutes, against about 18 one-arm jobs
(180 box-minutes, a model load each) left in the old plan. Dropped: the separate diag and 6 s units (now inside
the batch), fl2v clips, and a re-run of balanced 10 s on blx04.
Results per run after `tt-project/exabox/submit.sh fetch <run>`: `/home/smarton/fasth3/data/exabox/<run>/out/`
`gen_<arm>_t2v_<case>_s<seed>_f<frames>.json` (`cold` true = the arm's first clip of that job: a valid video, not
a timing sample; `job`, `round`), `diag_<arm>_f<frames>.json`, `arm_<arm>.json`, `load_<job>.json`, mp4s.

Finished measurements (never re-run):
- Sweep 6112 (job 741, `data/t769/sweep_b5664/sweep_6112.jsonl`): FF up table (6, 3, 16) 3.148 ms/call, best
  (8, 6, 16) subblock (4, 2) 2.494 ms = 32.7 ms/step; to_qkv table (4, 6, 16) 2.3105, best (8, 7, 12) subblock
  (4, 2) 1.8131 ms = 24.9 ms/step. The best blockings equal the 9216 ones: decision 3 below is settled, "short"
  = the long blocking, no code change; about 58 ms/step expected at 6 s t2v.
- Balanced 10 s on blx04 (job 744, t2v, 9 clips, `data/t769/out_balanced_f243/`): forwards 2-8 median 1778 ms,
  denoising 14.27-14.37 s, mean wall 16.76 s. Against #793's accurate runs on another commit (jobs 730/736,
  1873-1893 ms/step) that is about 100 ms/step lower, but it is not a same-job A/B: the paired answer is run X.

Sweep 9216 (job 725, 82 rows, `data/t769/sweep_b5664/sweep_9216.jsonl`), `pick769.py` (50 calls/step):
- FF up (5376, 7168): table (4, 3, 16) 4.476 ms/call; best (8, 6, 16) subblock (4, 2) fp32 off 3.814 ms =
  33 ms/step saved; with fp32 on, (8, 6, 16) subblock (2, 2) 3.868 ms = 30 ms/step.
- to_qkv (5376, 5376): table (4, 6, 16) 3.513 ms/call; best (8, 7, 12) subblock (4, 2) fp32 off 2.670 ms =
  42 ms/step saved; with fp32 on, (8, 7, 12) subblock (2, 2) 2.723 ms = 39.5 ms/step.
- So about 75 ms/step expected at 10 s; 70 of it comes from the blocking alone (M_block 8), about 6 from fp32 off
  (round-to-round spread is about 5%).

Decisions in `b113066194dd`:
1. BALANCED runs fp32 dest accumulation off, subblock (4, 2) on both layers (the spec's choice and the sweep's
   best; the spec's FF up subblock (2, 4) was slower). Fallback if quality fails: the same blockings with fp32 on,
   subblock (2, 2), which keep about 70 of the 75 ms/step.
2. The BH BALANCED pins are `bucketed=True`: they apply on the bucketed path only (the served one, the only one
   swept). Dynamic length keeps the ACCURATE pins.
3. "short" = the long blocking until the 6112 sweep lands. Only 6 s t2v (6112 rows) uses "short"; 6 s fl2v (6592)
   is "long". If the 6112 best beats the long blocking by more than about 2%, change "short", take a new snapshot
   and re-run only `bal6`.

Job 729 (sweep 6112, 23:41 PST) failed in 0.3 s on run769.sh's own identity guard: both sweeps share the folder
`sweep_<snap>` but the identity file held the row count. Fixed (an identity file per row count, root commit
`e08884f3fe66`); chain A's second try `s6112.2` runs the fixed script. Broker job ids repeat across epochs: read
`ls -t /var/log/tt-device-broker/*_<id>.log | head -1`.

Queue rules that cost time (both fixed in the root): chainlib retries a refused submit every 300 s by default
(`CHAIN_SUBMIT_WAIT=30` in chain769.sh, `375bc27e1396`); blx04-submit.sh's hold behind the attention chains now ends
after 20 s of a box free of FastH3 jobs (`571980ac08ae`). Every FastH3 submit script refuses while any FastH3 job is
running or queued, so chains race for the gap. After stopping a chain by pid, a last state line `<key> pending` makes
the relaunch return 14: append `<key><TAB>refused` first. `/home` is at 84%; the job guard stops at 85%.

## How 10Eros H3 is served on 4x8 (checked in sulphur's worker.py and the pipeline)

Bucketed (`MINIMAX_H3_DYNAMIC_LENGTH=0`), untraced, dense bucket ladder (a rung every 2048 rows), non-persistent CCL
buffers, 8 forwards (`num_inference_steps=9`). Rows per device: 10 s t2v 9216, 10 s fl2v 9728, 6 s t2v 6112, 6 s fl2v
6592. Length class "short" is up to 6144 rows per device, else "long": the 9216 sweep feeds "long", the 6112 sweep
"short"; 6 s fl2v is "long". 243 frames = 10 s, 158 frames = 6 s.

## Next steps, #769

1. `tt-project/exabox/submit.sh status <run>` for X and Y (exit 0 = ended), then `fetch <run>`. Read `run.rc`
   (`RUN_RC=0` passed) and `out/complete`. A run that ended without `complete` and without a failure: submit it
   again under a new `--name` with the plan cut to the clips that are missing (a new run folder starts empty).
2. Tables: `python3 tt-project/t769/sum769b.py /home/smarton/fasth3/data/exabox/<run X>/out <run Y>/out` (checked
   on made-up records only). Per arm and length: the median of forwards 2-8 over clips with `cold` false, denoising
   s and wall s; paired differences only between clips of the same round and the same `job`; the wall change split
   into steps, first forward, other sections and the rest; the per-op table from the diag clips. Stage 1 =
   balanced vs base, stage 2 = ffup, qkv, lofi, rail vs balanced. Keep rule: 38 ms/step or more at 10 s.
   Wait probe: `tt-project/t769/wait769x.sh <run>` (exit 0 = ended, or Y's submit failed).
3. Quality by #707's method on the saved mp4s (ex1/ex2 x seeds 0-4, t2v): link them into the layout `vb769.sh`
   expects (`data/t769/out_<arm>_f243/t2v_<case>_s<seed>.mp4`), then `tt-project/t769/vb769.sh base balanced lofi
   rail` detached (about 3 h for 40 clips; results in `data/t769/vb/`, `vbsum769.py` prints each arm against
   base). Stills: `ffmpeg -loglevel error -y -ss 3 -i <mp4> -frames:v 1 <png>`.
4. Delivery: stage 1 is `b113066194dd`; stage 2 needs one commit making the passing families the 10Eros default on
   Blackhole (the fidelity flags restore HiFi2), with CPU tests. Then the two tables, the landing spec and the
   draft-PR spec. Before `done`: new tests on the base, `ttp checks`, `ttp slop --diff b6a4576a6e21..HEAD`, the
   opus ponytail review, `tp-commit --check`.
5. blx04 is open again (order o128, user msg #1064, 01:51 PST): FastH3 shares it with users through the broker,
   jobs preemptable after `ttp occupancy blx04 --step test`, one model load and every arm that fits in 600 s per
   job; the bulk stays on exabox. Use it for what exabox cannot run (fl2v: blx04 has the converted VAE encoder);
   the batched driver needs a blx04 job script first (model: `run769.sh`). Never mix a blx04 number with an exabox
   number in one A/B.

Not mine: to_out and FF down (plan #775 task B). Sulphur owns the 8-thread cap and the LoFi SDPA A/B.

## State at 2026-11-27 06:35 PST (run 3093): a detached driver does steps 1-3 above

- Run X (`t769-x-1127T094159`, bh-glx-120-a07u08): device jobs 240166, 240215, 240455, 240623, 240684, 240781,
  all rc=75 (out of time, progress kept), the last ended 05:25:56 PST. All 6 repeats are used, so X may be
  incomplete. Run Y (`t769-y-1127T095608`, bh-glx-120-a07u02): jobs 240298, 240577, 240612, 240657, 240695 rc=75,
  the 6th (240788) started 05:23:33 PST. Builds 240141 (X) and 240180 (Y) rc=0. Nothing of either run is on blx04.
- The exabox login tunnel (ssh alias `exabox-login`, kept by the user's Mac) has returned no ssh banner since about
  06:00 PST. Coordinator's order: do not diagnose it or look for another route; every ssh under `timeout`; no
  rerun of the A/B on blx04 to fill the time.
- Driver `after769b` (pid 892212, `tt-project/t769/after769.sh`, launched with `ttp detach --resumable` from
  `data/t769`): waits for the tunnel (a probe every 5 minutes, up to 36 h), fetches X and Y, writes
  `data/t769/readout/have.txt` (what each run holds) and `readout.md` (`sum769b.py`), links the saved 10 s clips
  under `data/t769/q/out_<arm>_f243/`, runs the frame check (`cmp769.py`: `q/cmp/table.txt` and strips), then
  scores `q/clips.txt` in ONE VBench process (`vb769.sh`/`vb769.py`; the list is re-read after each clip, so lines
  may be removed or reordered while it runs) and writes `readout/vbench.txt`.
  Log and rc: `tt-project/state/runs/3093/after769b.log`, `.rc`. Each finished step appends a line to
  `data/t769/readout/rows.txt`: row 1 = read-out written, row 2 = frame check written, then one per scored clip,
  last "scoring ended". A line with FAILED names what broke.
  Wake probe: `ttp detach --check <the .rc> --rows /home/smarton/fasth3/data/t769/readout/rows.txt --after <N>`.
- Scoring cap (user msg #1108): at most 4 FastH3 scoring processes at once on blx04, a task's clips one after
  another. `harness/bin/fasth3-vbcap` pauses the excess: a paused scorer is not hung, never kill or continue it by
  hand. At 06:20 PST 20 scoring processes were queued, so the first score may be hours away.
- CPU checks on head `db2876ac267a`: `test_minimax_h3_agmm_pins.py`, `test_minimax_h3_mm_fidelity.py`,
  `test_minimax_h3_step_cache.py` (models/tt_dit/tests/unit): 49 passed. The first two against the base's model
  code (`b6a4576a6e21`): 26 failed, 6 passed. `ttp slop --diff b6a4576a6e21..HEAD`: "models: magic +7 (longest
  function now 400 lines)". Environment: `TT_METAL_HOME=$W LD_LIBRARY_PATH=$W/build_Release/lib
  PYTHONPATH=$W:$W/ttnn:$W/tools` with the root's `python_env`.

- Ponytail review (opus, run 3093, on this task's diff without #774's step cache commit): 3 block findings.
  (1) "The BH BALANCED pins are `bucketed`, the 4x8 preset defaults to dynamic length": answered, no change: sulphur
  serves 10Eros bucketed (`MINIMAX_H3_DYNAMIC_LENGTH=0`), and runs X and Y ran that path. Say in the hand-off: the
  pins were swept at 9216 and 6112 rows per device on 4x8 only; other bucketed Blackhole runs of a pruned checkpoint
  take them unswept; the dynamic-length path keeps ACCURATE.
  (2) "Stage 2 is opt-in": open until the verdict. If a family passes: in `transformer_block_minimax_h3.py` the
  flag's default becomes LoFi for `adaln_curve` on Blackhole (one expression per flag, like `sdpa_matmul_fidelity`
  a few lines below), plus the test. If stage 2 is shelved: take the two fidelity flags, `keep_hifi2` and
  `hifi2_edge_blocks` out of the delivery (commits `4b78db4b90bf`, `7c2275e0acbe`, `833ca7edf4e3`).
  (3) "The attention read the to_qkv flag, so the token refiner followed it": fixed in `833ca7edf4e3` (the block
  reads the flag and passes `qkv_matmul_fidelity`; 49 tests pass). Runs X and Y ran the older code: in their
  `qkv`, `lofi` and `rail` arms the refiner's to_qkv was LoFi too; the delivered code keeps it at HiFi2 (today's
  setting). Say so in the hand-off.
  Nits left: stage 1 is 3 commits and stage 2 is 3 (the landing step squashes to one per stage);
  `test_default_mode` and `test_block_agmm_mode_on_blackhole` overlap; a formatter reflow in
  `transformer_minimax_h3.py:682-686`.
  Commits of model code need `SKIP=check-models-do-not-import-tests` (the hook fails on ltx-rt's own
  `models/tt_dit/tools/diffvae_bench.py:756`, LTX code, not ours to touch).

Wake 1 (row 1 is there): read `have.txt` and `readout.md`; write the stage 1 and stage 2 tables (10 s and 6 s,
reconciled) and the per-op table; apply the 38 ms/step rule. Clips still missing: resubmit only those once through
`tt-project/exabox/submit.sh` (at most 30 minutes, never 20), a new `--name`. Drop the lines of shelved arms from
`q/clips.txt`. Stage 2 commit (default plus off switch plus tests) or leave the flags opt-in. After Y is fetched:
`git worktree remove /home/smarton/fasth3/data/t769/t769b`.
Last wake (scoring ended for the arms still in play): `readout/vbench.txt`, `q/cmp/table.txt`, look at the strips,
one video path and a still per kept arm; `ttp checks --target origin/ltx-rt`, the review, the hand-off.

## #774 (step cache, First Block Cache, for 50-step base H3)

- Served check passes: sulphur serves base `h3` at 50 steps (`ltx_server/h3.py` `FULL_STEPS = 50`, worker.py
  `H3_STEPS` default), bucketed, untraced, dense ladder, one transformer call per step. The cache is for that path.
- Host code `fbdc36cd1a9f`: `models/tt_dit/models/transformers/minimax_h3/step_cache.py` (`FirstBlockCache`,
  decisions by `utils/dbcache.py`'s `DBCacheContext`), wired in `transformer_minimax_h3.py` (`run_blocks`, untraced
  only) and `pipeline_minimax_h3.py` (`_step_cache`, per `_denoise`). `MINIMAX_H3_STEP_CACHE="<threshold>[,<warmup
  steps>[,<max reused in a row>]]"`, unset = off. Metric: sum|change - reference| / sum|reference| of block 0's
  change (output - input, padding masked), reference = the last computed step's.
  CPU: `models/tt_dit/tests/unit/test_minimax_h3_step_cache.py` 17 passed; with the scheduler, policy, pins, fidelity
  and dbcache test files 245 passed, 1 skipped.
- Device tooling `tt-project/t774/` (root commit `f217ec7ab0ee`): `run774.sh <snap> pick <frames>` |
  `<snap> arm <name> <frames> <quality|speed> <cache>`, `test_t774_drive.py`, `submit774.sh` (refuses while a t769
  chain is live or any FastH3 job shows during 90 s: #774 goes last), `chain774.sh`, `c.plan`. Data:
  `/home/smarton/fasth3/data/t774`. Converted weights: `data/t774/dit_cache/all/minimax-h3/<component>/<variant>`
  are links to sulphur's base transformer and vision tower and to t648's/t772's encoders and decoders (read only; a
  cache hit writes nothing; never set `TT_DIT_CACHE_VERIFY`). Unverified until the first job: that today's code hits
  sulphur's `transformer_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16` (a miss would try to convert in the job and fail).
- Chain C = `chain774c` (detached from run 2957; done marker `tt-project/t774/c.done`): `pick6` then the uncached
  baselines `off6` (6 s, ex1/ex2 x seeds 0-4, mp4) and `off10` (10 s, ex1 x seeds 0-1).
  The pick job writes in `data/t774/pick_f158/`: `l1.json` (the device L1 sum against torch), `check.json` (4-step
  clips: off twice, then a never-reusing cache: it must match off as closely as off matches itself; also the dense
  step time and the forwards per `num_inference_steps`), `gen_dump_ex1|ex2.json` (50-step clips at threshold 1e-9:
  block 0's step-to-step change, `report.residual_diffs`), `thresholds.json` (thresholds a simulation puts at 50, 60
  and 70% reuse; the simulation is a lower bound), `gen_trial_<i>_<case>.json` and `pick.json` (real reuse, wall,
  ms per computed and per reused step).
- Next: read `pick.json`; pick the threshold reusing 60-70% of steps; add to a new plan `arm fbc 158 quality <tau>`
  and `arm fbc 243 speed <tau>`; compare with `off`; PSNR of the trial mp4s against the dump mp4s; the quality gate
  (VBench + frame look over 5 seeds against `off`). Stop if no threshold passes quality at 1.5x or more.
  Speed model: 1 / ((1 - f) + 0.05 f) = 2.4x at f = 0.61, 2.75x at f = 0.67 (NVIDIA: 67.35% reused, 27.2 -> 6.9 s).

## #774 chain C, state of 2026-11-27 02:00 PST

Chain C (`c.plan`) has stopped: its two pick jobs, blx04 broker jobs 763 (01:40 PST) and 767 (01:44 PST), were
cancelled before they started (`tt-device-mcp status 767`: "[CANCELLED before it started] cancelled by smarton: it
never ran"; not by this task), and two jobs without progress end a chain. They were submitted while this task was
exabox-only (the 01:15 PST fix): leaving chain C alive was this task's miss; no device time was used. Order o128
(01:51 PST) reopened blx04, so the pick alone runs again as plan `c2.plan` (detached `chain774c2` of run 3024, done
marker `tt-project/t774/c2.done`, log `tt-project/t774/c2.log`). Next for #774: once the pick is in, one batched
job with the uncached baseline and the cached arm at 6 s, then at 10 s (not `c.plan`'s one-arm `off6` / `off10`).

## 06:50-07:05 PST 11-27: exabox only over the shared connection (message id 1120)

- The login node refused new ssh connections ("Exceeded MaxStartups"); the Mac tunnel was fine. From 06:42 PST
  every FastH3 exabox call goes through `tt-project/harness/bin/fasth3-exabox-conn` (one shared connection).
- after769b (direct `ssh exabox-login` probe every 5 min) is stopped. `tt-project/t769/after769.sh` now waits with
  `fasth3-exabox-conn up` (opens nothing, once a minute), fetches with rsync over the shared connection under
  `ttp lock exabox`, and reads run Y's state in one wrapper call (root commit 735010f4ce98).
- Restarted as after769c (run 3110, pid 769078, log state/runs/3110/after769c.log). Same outputs as before:
  /home/smarton/fasth3/data/t769/readout/{rows.txt,readout.md,have.txt,vbench.txt}, q/cmp/table.txt.
- Both runs ended on exabox at 05:26 and 05:30 PST, each RUN_RC=1 after 6 jobs (job 1 rc 0, five reruns rc 75):
  X t769-x-1127T094159 has 20 mp4s and 40 json rows, Y t769-y-1127T095608 has 7 mp4s and 36 json rows, neither
  has out/complete. The read-out uses what is there; missing clips are listed in have.txt.
- Left over from after769b: its `timeout 900 submit.sh fetch` (pid 125452, waiting on the exabox lock since
  06:50 PST) could not be stopped (the kill guard does not see it as this task's); it ends by itself by 07:05 PST.
- Next: at the first row in rows.txt, read readout.md and have.txt, fill the stage tables, decide whether the
  missing clips need one resubmit (wrapper, a07u02/a07u08, never a 1200 setting), then the quality verdict from
  q/cmp/table.txt and vbench.txt.
