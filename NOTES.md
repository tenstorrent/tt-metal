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

## Verdict (step 4): HOLDS against today's default (run 3630, 03:06 PST 11-29)
- VBench, 5 seeds (vbsum.txt): def subject 0.9076, background 0.9187, imaging 0.7542, motion 0.9699; sol 0.9043,
  0.9170, 0.7612, 0.9681; full 0.9021, 0.9079, 0.7840, 0.9727. sol against def: -0.0034, -0.0017, +0.0070, -0.0018
  (worst seed -0.0075, -0.0113, -0.0036, -0.0031): not LOWER on any mean. sol against full: imaging -0.0227 (LOWER),
  def against full: imaging -0.0297 (LOWER): the low-res stage #1001 accepted; sol is no worse than def there.
- Background (bgsum.txt; 4 of 5 pairs count, seed 1 has no static background): sol against def ratio_own 1.19,
  0.79, 1.00, 1.27 (mean 1.06; ratio of the means 1.01; def's seed SD/mean 0.57; static share kept 0.98): inside.
  sol against full mean 1.26 (largest 1.88); def against full mean 1.30 (largest 2.39).
- Audio (audio.txt): sol level with def on 5 of 5 seeds after sulphur's export (-0.2 to 0.0 LU), no clipping; no
  speech in the prompts, so speech and sync not measured.
- Look: no tile seams, no new artifact; sol like def with small differences on fine sign lettering.
- tt-project/t1006/verdict.json written and committed (root ba074b8cdc4); sheet regenerated 03:06 PST 11-29:
  /home/smarton/fasth3/private/t1006-sol-fullres/index.html.

## Land run (blx04 job 276, submitted 21:32, ended 21:47 PST 11-28, exit 0, head 0d828f26e65b, t2va)
- Default path (no switch set): steps D,D,D,S; timed clips 4.913, 5.106, 5.035, 4.999, 4.988 s (mean 5.01 s; the
  4th forward 1.40-1.48 s). Off switch H3_SOL_COUNT_LOWRES=0: D,D,D,D; 5.486, 5.649, 5.479, 5.490, 5.512 s (mean
  5.52 s; the 4th forward 1.96-2.03 s). 0 programs added on timed clips. Host load1 31-36 during the run.
- Output /home/smarton/fasth3/data/t1006/out/0d828f26e65b-land/.

## Landing head (step 5): 1bdbeebd963c45eb9bffd8501ad3988a790c0401 on the -land branch (run 3630)
- origin/ltx-rt moved 2a13c065d65 -> bc83f80b9d3c (7 commits of other tasks: LightX2V LoFi, Mystic defaults, Turbo
  reference jobs on ref2va; EROS_MAX_V1_TURBO moved to policy.py). Rebased clean. None of them touches the v1t 10 s
  text path on a t2va pipeline. The device run (job 276) was on the head before the rebase; the spec allows no third job.
- Two changes after the device run, neither on the default path: (1) the comment and commit now say the cell was
  judged on a t2va pipeline and that a ref2va pipeline runs a v1t text job dense while H3_SOL_ATTN is unset
  (policy.SOL_DEFAULT_ON_REF has no ("text", 4) entry for these weights; row ("v1t", {}, "text", 4, 243, False) of
  test_a_ref2va_pipeline_runs_sol_attn_by_default_only_for_its_listed_jobs holds it); (2) the lean-code lane blocked
  a `not self._warming` guard in `_sol_first_step` (unreachable by default: warm-up's trace requests have 1-2
  forwards and no low-res stage; the cell's own warm request runs after `_warming` is False): removed with its
  docstring sentence and two asserts.
- Host tests: 403 passed (7 files); the 3 new tests fail on origin/ltx-rt's pipeline file (`assert 0 == 3`, and
  the sol_first_step keyword) and passed 5 of 5 reruns. `ttp checks --target origin/ltx-rt` on 1bdbeebd963c: 4
  checks passed. Lean-code lane on 1bdbeebd963c: pass, 4 notes ($TTP_RUN_DIR of run 3630, ponytail.json). 138 added
  lines.
- LANDED on ltx-rt 03:11 PST 11-29: 1bdbeebd963c45eb9bffd8501ad3988a790c0401 (`ttp push --detach`, marker
  /home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1006-20261129-110802-2016746.json).

## After the landing: all done in run 3630
- `ttp note "landed: 1bdbeebd963 ..."` sent; note to sulphur filed as 6130a73a0425993b (asks whether its v1 Turbo
  workers set H3_SOL_ATTN or H3_SOL_DENSE_STEPS, and whether v1 Turbo text jobs run on a t2va or a ref2va worker).
- `fasth3-gap-row low-res 3.36 1bdbeebd963 1006` (8.36 s low-res off - 5.00 s; root commit 4533f029a78).
- `ttp obligation progress o93` recorded.
- Open: if sulphur serves v1 Turbo text jobs from a ref2va worker with H3_SOL_ATTN unset, the cut is off there; a
  ("text", 4) entry for these weights in policy.SOL_DEFAULT_ON_REF needs its own verdict on a ref2va pipeline.
- The task is finished: nothing left to resume.
