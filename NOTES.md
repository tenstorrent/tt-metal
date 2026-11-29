# t1006 notes (Sol on the full-resolution step after the low-res steps; 10Eros-Max v1.0 Turbo 10 s text, 4 forwards)

- Code: ad35e1f20ba on this branch = opt-in `H3_SOL_COUNT_LOWRES=1` (the full-resolution forward counts the low-res
  forwards as Sol-Attn steps, so it runs sparse). This is the commit the A/B ran.
- Landing branch `ttp/t1006-sol-on-the-full-resolution-step-after-th-land` (from origin/ltx-rt 2a13c065d65): ONE
  code commit = the switch plus default-on for exactly `(EROS_MAX_V1_TURBO, 72, 48, 84, 4)`
  (`SOL_COUNT_LOWRES_DEFAULTS`; off switch `H3_SOL_COUNT_LOWRES=0`; the default applies only while
  `MINIMAX_H3_LOWRES_STEPS` is unset). Host tests on it: 320 passed; with origin/ltx-rt's pipeline file the two new
  tests fail (`assert 0 == 3`; `TypeError ... unexpected keyword argument 'sol_first_step'`). Its sha is in the
  last section below. It lands only if the verdict holds.
- Host test runner: `/tmp/t1006-host.sh <ids>` from the tree root (= tt-project/harness/checks/h3-host-tests.sh).

## Device A/B (step 3): done
- blx04 job 259 (19:25-19:27 PST 11-28) failed in 0.4 s on run1006.sh's own guard: I gave the chain an 11-character
  commit and the snapshot folder is named by 12. Fixed (run1006.sh finds the snapshot by prefix, root 08b4fa580f8).
- blx04 job 266 (submitted 19:32, ran about 19:35-19:39 PST, 235 s): exit 0. Output
  /home/smarton/fasth3/data/t1006/out/ad35e1f20ba5-ab/ (results.jsonl, <arm>_s<seed>.mp4 + .audio.npy).
- Warm clips, 5 seeds an arm (sum.txt, table.txt, reconcile.txt in /home/smarton/fasth3/data/t1006/):
  def 5.58 s (5.47-5.71), forwards [0.788, 0.579, 0.580, 1.958]; sol 5.00 s (4.95-5.02), forwards
  [0.779, 0.578, 0.576, 1.463]; full (low-res off) 8.36 s, forwards [1.964, 1.776, 1.777, 1.253].
  Saved: 0.58 s a clip, 0.50 s of it the 4th forward (the rest is the prompt encode, 0.26 against 0.20 s, which this
  change does not touch: a block effect). Gap of sol to 3.7 s: 1.30 s. No compile or capture on timed clips.

## Verdict (step 4): everything in but VBench (state at 20:00 PST 11-28)
- Detached `post1006` (run 3581) still scores: `fasth3-score --list /home/smarton/fasth3/data/t1006/vb.list`, logs in
  /home/smarton/fasth3/data/t1006/vb/ (30 rows: 15 fast, then 15 motion_smoothness; 3 done at 19:58 PST on blx04's
  4 shared places). When it ends it writes vbsum.txt (and its rc file in run 3581). By hand:
  `python3 tt-project/t1006/vbsum1006.py /home/smarton/fasth3/data/t1006` ("LOWER" = a mean gap under -0.01).
- Audio (audio.txt): holds. sol level with the default on 5 of 5 seeds after sulphur's export, no clipping; the raw
  near-silent flag is on the same seeds in def, sol and full (camera prompts without speech).
- Look (/home/smarton/fasth3/private/t1006-sol-fullres/index.html, rows def, sol, full): holds. No tile seams, no
  new kind of artifact; sol a little softer than def on fine sign lettering (seeds 0, 2, 4); both low-res rows
  softer than full, as #1001 accepted.
- Background (bgsum.txt; 4 of 5 pairs count, seed 1 has no static background): holds, inside on all three pairings.
  sol against def: ratio_own 1.19, 0.79, 1.00, 1.27 (mean 1.06; ratio of the means 1.01; def's seed-to-seed SD/mean
  0.57; static share kept 0.98). sol against full: mean 1.26 (largest 1.88). def against full: mean 1.30 (2.39).
- Still to do once VBench is in: read vbsum.txt (sol not LOWER than def), write tt-project/t1006/verdict.json
  ({"verdict": ..., "look": ...}), `python3 tt-project/t1006/sheet1006.py html`, tp-commit both.

## Landing head (step 5): 0d828f26e65bbf3370816e65649d112a000ca537 on the -land branch
- One code commit on origin/ltx-rt 2a13c065d65, 140 added lines. Default for exactly
  `(EROS_MAX_V1_TURBO, 72, 48, 84, 4)`; off switch `H3_SOL_COUNT_LOWRES=0`; applies only while
  `MINIMAX_H3_LOWRES_STEPS` is unset.
- Coordinator update 19:42 PST (sulphur's Mystic workers set H3_SOL_ATTN=1, tau 1.13, 3 dense steps; its v1t workers:
  not known). Behaviour, stated in the code comment and the commit and covered by
  `test_a_workers_sol_switches_still_say_whether_the_counted_forward_runs_sparse`: the count only says where the
  full-resolution stage starts; `policy.sol_schedule` still says which steps run sparse. H3_SOL_ATTN=1 (dense steps
  3 or fewer): the forward runs sparse as by default. Any other H3_SOL_ATTN value: every forward dense (cut off).
  H3_SOL_DENSE_STEPS 4 or more: the forward stays dense (cut off). Not judged: H3_SOL_ATTN=1 with another H3_SOL_TAU
  or H3_SOL_POOLED=0 (the A/B ran with every H3_SOL_* unset).
- Host tests on it: 334 passed (lowres_steps, trace_release, decode_order, sol_schedule, policy). On the base the two
  new tests fail (`assert 0 == 3`; `TypeError ... unexpected keyword argument 'sol_first_step'`).
- `ttp checks --target origin/ltx-rt` on 0d828f26e65b: 4 checks passed (run 3581; the rerun of the added tests is
  SKIPPED there because ltx-unit-tests.sh collects none of them: they ran in the host tests above).
- Ponytail lane on 0d828f26e65b: pass, one note (the request key is built twice, pipeline_minimax_h3.py:2829 and
  `_denoise_lowres`), in /home/smarton/fasth3/tt-metal/tt-project/state/runs/3581/ponytail.json. The run that pushes
  needs it in its own $TTP_RUN_DIR: copy it unedited while the head is unchanged, else rerun the lane.
- Device run of the default path: NOT run yet. sulphur holds blx04 for its p1 task 7048 (hold file
  /home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04.test-hold, set 19:38 PST, expires 01:38 PST 11-29 at
  the latest). Detached `chain1006land2` (run 3581) retries the submit every 2 min for up to 7 h 20 min:
  `env T1006_TRIES=220 T1006_WAIT=120 bash tt-project/t1006/chain1006.sh 0d828f26e65b land` from the project root.
  State tt-project/t1006/chain1006land.{state,log,results,done}; results in
  /home/smarton/fasth3/data/t1006/out/0d828f26e65b-land/ (arm sol = no switch set, cold first clip = the default
  path as served; arm def = H3_SOL_COUNT_LOWRES=0). The drive script fails the job unless the sol arm's steps are
  D, D, D, S and the def arm's full-resolution forward is dense. A failed job: quote its last 20 log lines and
  first error line. If the chain died without a job: relaunch the same command under a new detach name.

## Next steps, in order
1. `git checkout ttp/t1006-sol-on-the-full-resolution-step-after-th-land` (this worktree; NOTES.md is only on the
   task branch).
2. Verdict: vbsum.txt, then verdict.json + sheet (above).
3. Land run: `cat tt-project/t1006/chain1006land.results`, the job's log, results.jsonl.
4. All hold: copy ponytail.json, size check (`git diff --numstat origin/ltx-rt...HEAD`), `ttp push --detach`.
   If origin/ltx-rt moved in pipeline_minimax_h3.py, rebase, rerun host tests, checks and the lane first.
5. `ttp note "landed: <sha> ... <PST time>"`; `ttp note --to sulphur` (sha; 5.58 -> 5.00 s; the cut is on where
   H3_SOL_COUNT_LOWRES and MINIMAX_H3_LOWRES_STEPS are unset and H3_SOL_ATTN is unset or 1 with H3_SOL_DENSE_STEPS
   unset or 3 or fewer; off switch H3_SOL_COUNT_LOWRES=0; ask whether its v1t workers set H3_SOL_ATTN or
   H3_SOL_DENSE_STEPS; `[Authored by AI]`); `tt-project/harness/bin/fasth3-gap-row low-res 3.36 <sha> 1006`;
   `ttp obligation receipt o93 "<evidence>"`.
6. Verdict does not hold: land nothing (`no_push`), report the numbers and the sheet.
