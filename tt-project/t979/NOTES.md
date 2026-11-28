# t979: Sol on Mystic and 10Eros-Max reference jobs (o176)

Head under test: c4776d4f357 (origin/ltx-rt at 09:20 PST 11-28). Build: worktrees/t889 (its ttnn and tt_metal equal the head).

## Device-job plan (written before the first job, 09:35 PST 11-28)

4 blx04 broker jobs in all, each one model load on a ref2va pipeline set up as sulphur's F3 worker (yuv420, eager
audio, no warm-up, MINIMAX_H3_DYNAMIC_LENGTH=0), dense (`H3_SOL_ATTN=0`) beside Sol (`H3_SOL_ATTN=1`), each arm a
block, one untimed clip per cell and arm, then 3 seeds (sulphur's bench cases ex2/ex3/ex6, seeds 4243/4244/4245):

| job | label | model | cells | limit | expected |
|---|---|---|---|---|---|
| 1 | m4 | Mystic v1tm | mystic-r2v-10s-4, -6s-4, -4s-4 (2 seeds); then mystic-t2v-10s-4, mystic-i2v-10s-4 | 900 s | about 540 s |
| 2 | m8 | Mystic v1tm | mystic-r2v-10s-8, -6s-8; then mystic-t2v-10s-8, mystic-i2v-10s-8 | 900 s | about 670 s |
| 3 | t4 | Turbo v1t | turbo-r2v-10s-4, turbo-r2v-6s-4; then the trace-counter proof | 600 s | about 300 s |
| 4 | land | landing head, Mystic | no switch set, each shape once warm; then the trace-counter proof | 600 s | about 450 s |

Box-minutes: at most 15 + 15 + 10 + 10 = 50, expected about 33.

Why 900 s for jobs 1 and 2: a 600 s job has about 530 s of use (it ends itself 40 s early, start-up 30 s). Job 1 needs
about 540 s (load 71, 28 exported clips 322, 11 untimed clips 145) and job 2 about 670 s (24 clips at 8 steps). Cut
into 600 s jobs the Mystic cells need 3 loads, and with the Turbo and landing jobs that is 5 jobs, over the cap of 4.
Each job ends as soon as its plan is done. 4-step and 8-step cells sit in separate jobs because their AdaLN rows
(48 + 96) pass the 128 the device holds.

A job a user's job preempts is resubmitted and resumes (clips kept). A job out of its own time is not resubmitted.

## Findings before the first job

- Converted weights (update c): the Mystic leaf (531 files, own cache_dict.json) and the Turbo leaf (531 files, through
  #828's links) are complete; no rebuild. The VAE-encoder leaf the code loads (`..._fp32_c438824acc5c7`, as #960's job
  log shows) resolves; the unsuffixed link beside it in #828's folder is dead since the 07:08 clean-up and is not read.
- Trace counter (update d): on a 4x8 mesh `trace_denoise` is off (the pipeline's (4, 32) preset), so the denoise
  captures no trace there at all and #960's count of 0 was true. The driver logs programs, captured tracers of any
  module and the transformer's denoise traces before and after every gen, and jobs 3 and 4 end by capturing one
  audio decode trace to show the counters move.

## Files

- prep979.sh (CPU: tree snapshot, cache links, kernel cache copy, fixtures), run979.sh (the broker job),
  drive_t979.py (the driver), blx04-submit.sh, chain979.sh. Data: /home/smarton/fasth3/data/t979.

## State at 10:00 PST 11-28 (end of run 3492) — read this first

Quality jobs (chain `chain979a`, state `chain979a.state`, log `chain979a.log`):
- m4 = blx04 job 147, completed exit 0 at 09:39 PST: the five 4-step Mystic cells (28 clips).
- m8 = blx04 job 149, completed exit 0 at 09:53 PST: the four 8-step Mystic cells (24 clips).
- t4 = blx04 job 151, submitted 09:54 PST: the two Turbo cells + the trace-counter proof. `chain979a.done` appears when the chain ends.
- 3 of the 4 allowed blx04 jobs are used. ONE is left: the landing job (`land`).

Post pipeline (detached `after979`, started 09:40 PST; all steps rc=0 on its first pass):
- scores: 3 streams through `fasth3-score --py vbbatch979.py`, queued FIFO behind other tasks on blx04's 4 places.
  At 09:58 PST: 9 cells whole, 88 score lines left, 0 of the first cells' 28 done.
- read-out: /home/smarton/fasth3/data/t979/post/final.txt (speed, reconcile, VBench, audio, first pass; last line = step rcs).
- sheet: /home/smarton/fasth3/private/sol-mystic-ref-sheet/index.html (png/ strips and crops, mp4/ served-export clips).
- markers: /home/smarton/fasth3/data/t979/postfirst.done (the three 4-step Mystic reference cells have every score),
  /home/smarton/fasth3/data/t979/post.done (`<rc> <score lines left> <cells whole>`: all done or streams ended).
- `prog979` (detached) reports scoring progress to o176 every 45 min while scores come in.

Code (worktree branch ttp/t979-sol-on-mystic-and-10eros-max-reference-j, NOT pushed, NO verdict yet):
7 commits on c4776d4f357, one per policy row of `policy.SOL_DEFAULT_ON_REF` (weights stem -> {(job kind, steps): longest clip}):
  3d1f85e8e27 Mystic reference 4 steps (cells mystic-r2v-4s-4, -6s-4, -10s-4; carries the mechanism)
  3ff95aea0ae Mystic text 4 steps (mystic-t2v-10s-4)
  53a7f87aec3 Mystic image 4 steps (mystic-i2v-10s-4)
  81605278695 Mystic reference 8 steps (mystic-r2v-10s-8, -6s-8)
  4262e3046ad Mystic text 8 steps (mystic-t2v-10s-8)
  9319bc40902 Mystic image 8 steps (mystic-i2v-10s-8)
  ddbf1d1b384 Turbo reference 4 steps (turbo-r2v-10s-4, -6s-4)
- A row lands ONLY if every cell it names passes. Rows are "up to 10 s": text and image rows were judged at 10 s only,
  the 8-step reference row at 6 s and 10 s. Say so in the hand-off.
- Mechanism: `_sol_ref_jobs()` (pipeline) reads the table for a ref2va pipeline's file; `_requested_sol_schedule` is
  default-on when it has an entry; `_is_sol_dense_step(..., job=(kind, steps))` runs a job with no entry dense.
  kind: "reference" when `_denoise` gets a `condition_spec`, else "image" with condition rows, else "text".
  steps = len(timesteps) = forwards (4 or 8).
- Host tests: `tt-project/t960/hosttest960.sh <tree> models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py`
  71 passed on ddbf1d1b384; with the new tests on c4776d4f357's sources: 6 failed, 61 passed (self_check).
- Commit hook `check-models-do-not-import-tests` fails on models/tt_dit/tools/diffvae_bench.py:756 (already on ltx-rt,
  not ours): commit with `SKIP=check-models-do-not-import-tests git commit ...` (the other hooks run).
- `ttp slop --diff c4776d4f357..HEAD`: no finding (its whole-tree duplicate scan timed out; rerun).

Next (the judging run):
1. Read post/final.txt (VBench, audio, speed sections) and look at the sheet's png strips/crops for the scored cells.
   Verdict per cell; write look979.json; rerun sheet979.py.
2. Landing branch from origin/ltx-rt with the passing rows' commits (cherry-pick oldest first; a skipped row conflicts
   only on the neighbouring table/test lines; if the first row fails, the mechanism moves to the first passing one).
   If #972 landed underneath (it edits `_requested_sol_schedule`), rebase by hand and rerun the host tests.
3. Named host tests, `ttp checks --target origin/ltx-rt`, the lean-code subagent (opus) -> $TTP_RUN_DIR/ponytail.json
   for the exact head, then the ONE landing job: `land.plan` + `prep979.sh <full sha>` + `blx04-submit.sh` (default arm,
   each landed cell runs Sol with no switch, an unlisted job such as 15 s stays dense, + the trace-counter proof).
   A Turbo row needs the Turbo file loaded too: second process in the same job only if it fits 600 s, else the Turbo
   row waits for a follow-up task.
4. plain `ttp push` (not --land); refused -> needs_review with the exact head. Then `ttp note --to sulphur` per commit,
   a progress line with commit + PST time, `ttp obligation receipt o176`.
5. Cells not scored by then: a `continue:` follow-up with its own landing job.

## Addendum 10:05 PST 11-28
- t4 = blx04 job 151 completed exit 0 at 10:00 PST; chain979a.done is there (fail=0). All 11 cells are exported (64 clips).
- Trace-counter proof (job 151, out/trace_proof_151.json): traces_live 0 -> 1 on an audio decode trace capture, programs
  855 -> 855, traces_denoise 0 (trace_denoise is false on a 4x8 mesh: no denoise trace is ever captured). So the counter
  moves on a capture, and 0 on every clip row means no trace was captured there. Programs per shape: post/final.txt.
- Scoring queue at 10:02 PST: the 4 places are held by other tasks, 2 tickets ahead of our 3 streams; 0 of 108 lines scored.
- Decision: the judging run wakes at postfirst.done, judges every cell scored by then and lands the passing rows with the
  ONE job left. Rows whose cells are unscored then go to a `continue:` follow-up task (it has its own landing job).
- Landing job: write land.plan as one line, arm `default` (no switch), 1 seed a cell, e.g. for the first row alone
  `default=mystic-r2v-10s-4/1,mystic-r2v-6s-4/1,mystic-r2v-4s-4/1,mystic-t2v-10s-4/1,mystic-i2v-10s-4/1,mystic-r2v-10s-8/1`
  (landed cells must read sparse_forwards 1 at 4 steps / 5 at 8; cells with no landed row must read 0), then
  `prep979.sh <full landing sha>` and
  `ttp detach chain979b --idle-ok "waits on the blx04 broker" -- bash tt-project/t979/chain979.sh b <full landing sha> land`
  (new chain name `b`; output /home/smarton/fasth3/data/t979/out-land-<sha12>/, proof on by itself).
  A Turbo row cannot be shown by this Mystic job: it goes to the follow-up.

## Addendum 11:40 PST 11-28 (run 3526) — the background-stability gate; read before any push
- User msg #1532 (11:15 PST update): no Sol default is pushed and no preset goes to sulphur until each cell has a
  background-stability row beside its speed (Sol against dense, same seeds), scored with the tool another task builds.
  Usage: /home/smarton/fasth3/private/background-stability/TOOL (not there at 11:36 PST); sheet
  /home/smarton/fasth3/private/background-stability/index.html. A cell whose Sol arm is outside dense's seed spread on
  that measure, or swims in the look, does not land: report it with numbers.
- Score first: mystic-i2v-10s-8, then mystic-i2v-10s-4 (the user's case is a Mystic 8-step Sol start-frame clip,
  sulphur's fixture 4). Say plainly what the background does. Our clips are fixtures ex2/ex3/ex6 (seeds 4243-4245),
  not fixture 4: say so.
- Clips for the tool: /home/smarton/fasth3/data/t979/out/<cell>/dense_s<seed>.mp4 and sol_s<seed>.mp4 (all 11 cells).
- At a landing step with no TOOL file: keep the head and hand back `waiting`,
  `retry_when: test -e /home/smarton/fasth3/private/background-stability/TOOL || exit 1`.
- origin/ltx-rt moved to 1422dcc51df (#972's LightX2V rows: `SOL_PRESET_TASK`, `SOL_ONE_DENSE_STEP_IMAGE`). Row 1
  (Mystic reference 4 steps) is rebuilt on it: branch ttp/t979-sol-on-mystic-and-10eros-max-reference-j-land, head
  176c08a246b8556bb7f48faf0a7a9ced72cc3c8b (3d1f85e8e27 cherry-picked; `_requested_sol_schedule` keeps the tip's
  preset-task rule and adds `or self._sol_ref_jobs() is not None`; +79 lines). Host tests there: 80 passed; the same
  tests on the tip's own pipeline and policy files: 6 failed, 74 passed. NOT pushed, no checks, no lean-code pass, no
  device job yet. git rerere holds the resolution; if the tip moves again, redo the cherry-pick on the new tip. The
  worktree is back on the task branch (ddbf1d1b384, the 7 rows on c4776d4f357); rows 2-7 cherry-pick onto the -land
  branch oldest first once their cells pass.
- Scores at 11:36 PST: 12 of 108 lines in, 16 left of the three first cells (expected about 12:45 PST), all about 16:15 PST.
- Order at the next wake: verdict of the scored cells (VBench, look, audio) -> background rows with the TOOL -> for
  the rows that pass both: -land head on the tip, host tests, `ttp checks --target origin/ltx-rt`, lean-code pass on
  the exact head, the ONE landing job, `ttp push --detach`, notes. The landing job runs only after the background rows.

## Addendum 14:30 PST 11-28 (run 3543) — read this first; nothing is pushed
- Gate (coordinator, 13:57 PST): no default lands before the final table of the background sheet
  (/home/smarton/fasth3/private/background-stability/index.html, task 990). Final =
  `grep -q 'all rows scored' /home/smarton/fasth3/data/t990/STATUS`. The 4-step Mystic reference cells need their own
  row on camera-motion pairs (own mask, static share beside it) before the push.
- Landing head: branch ttp/t979-sol-on-mystic-and-10eros-max-reference-j-land, 7ffbb15a356e41fe489431d844a1742003d8c5d0
  on origin/ltx-rt a55b182e028 (tip unchanged at 14:21 PST). Row 1 only: Mystic (v1tm) reference jobs at 4 steps up to
  243 frames run Sol by default on a ref2va pipeline. +79 lines. Host tests (t960/hosttest960.sh, the Sol schedule
  file): 80 passed; on the tip's own pipeline and policy files 6 fail (ids in the hand-off of run 3543).
  `ttp checks --target origin/ltx-rt`: 4 checks passed, rc 0. Lean-code lane: pass on this head
  (state/runs/3543/ponytail.json; rerun it if the head changes). Note of the lane: no test passes a job on a t2va
  Mystic pipeline; add one t2va row with the next row's commit.
- Landing device job = the 4th and last of this task: chain979b (run 3543, detached) -> broker job 205, submitted
  14:13 PST, queued behind other tenants. Plan t979/land.plan (default arm on six cells, dense + default on
  mystic-r2v-4s-4 with 3 seeds, export on). End marker t979/chain979b.done (0 = ok). Output
  /home/smarton/fasth3/data/t979/out-land-7ffbb15a356e/. A fifth job needs the coordinator.
- After the job: `bash tt-project/t979/onpass979.sh` (runs bgland979.sh 7ffbb15a356e once): proof file
  /home/smarton/fasth3/data/t979/land-proof-7ffbb15a356e.txt (expect default arm sparse_forwards 1 on mystic-r2v-10s-4,
  -6s-4, -4s-4 and 0 on mystic-t2v-10s-4, mystic-i2v-10s-4, mystic-r2v-10s-8) and the 4 s background rows
  /home/smarton/fasth3/data/t979/bg/mystic-r2v-4s-4.land.jsonl (seed 4245 is the moving-camera pair).
- Background rows (TOOL v2, judge by ratio_own): all 11 cells in /home/smarton/fasth3/data/t979/bg/<cell>.jsonl,
  printed by bg/rows.py. Every Mystic cell is inside on every counted pair. turbo-r2v-10s-4 seed 4245 is 1.57: outside.
- Look: done for all 11 cells, all seeds (t979/look979.json; no artifact or seam anywhere). Sheet rebuilt 14:19 PST.
- VBench: row-1 cells pass 4 of 4. The other cells' rows are still scoring (post.done, about 16:15 PST);
  /home/smarton/fasth3/data/t979/post/vbsum.txt.
- Wake probe: `bash tt-project/t979/wait979.sh`. At the wake: read the proof and the 4 s land rows; read 990's final
  table for 4-step Mystic reference; tip moved -> rebase, host tests, checks, lane (device rerun only if a function
  body this change edits was edited); `ttp push --detach` from the -land branch (refused -> needs_review with the
  head); `ttp note --to sulphur`; `ttp note "landed: <sha> ..."`; `bin/fasth3-gap-row`; `ttp obligation receipt o176`.
- Rows 2-7 (task branch, on c4776d4f357): 3ff95aea0ae text 4, 53a7f87aec3 image 4, 81605278695 reference 8,
  4262e3046ad text 8, 9319bc40902 image 8, ddbf1d1b384 Turbo reference 4. Each needs its VBench verdict, 990's final
  table, and a device job on its landing head (none left: ask the coordinator). 990's partial table at 13:21 PST flags
  sol-mystic-r2v-8 on 1 of 17 pairs.
- Update 14:24 PST (user msg #1552): Mystic's background wobble comes with the weights (Turbo + MysticXXX LoRA fused at
  0.75; a re-fuse at 0.45 is under test, the file may be replaced). Judge Sol against dense on the weights as they are;
  say the verdict is for the 0.75 fuse (done on the sheet and in the hand-off); no Mystic renders beyond job 205; a low
  static share in both arms is not a Sol fail. Our renders call the pipeline directly with the fixture prompts
  (/home/smarton/fasth3/data/t979/fixtures/cases.json): none carries serving's motion clause.

## Run 3555 (15:25-16:10 PST 11-28): row 1 landed

- LANDED: 82a371afa76b80ed6b2354f1987e560a71a46b45 on origin/ltx-rt at 15:42 PST 11-28 (was 7ffbb15a356e, rebased onto
  tip e97c7c730c4: that landing edits no function body this change edits, so no device rerun; host tests, `ttp checks
  --target origin/ltx-rt` rc 0, lean-code lane pass on the exact head, 79 added lines). Push marker
  tt-project/state/pushes/t979-20261128-234100-1616618.json.
- Proof (job 205, /home/smarton/fasth3/data/t979/land-proof-7ffbb15a356e.txt): default arm 1 sparse forward on
  mystic-r2v-10s-4, -6s-4, -4s-4; 0 on mystic-t2v-10s-4, mystic-i2v-10s-4, mystic-r2v-10s-8. md5: default clips equal
  the Sol arm's on the listed cells and dense's on the others. 4 s land rows: ratio_own 1.009, 1.043, 0.813.
- 990's final table (15:50 PST): no 4-step Mystic reference row of its own; sol-mystic-i2v-8 and sol-mystic-r2v-8 pass.
- Notes to sulphur: 77d87e1a1ef3e4f6 (the commit, what it turns on, the off switch), ffb84a4574e54f33 (the verdict
  used image references only; video and audio reference jobs at 4 steps also run Sol now). `ttp note "landed: ..."`,
  progress line and `ttp obligation receipt o176` done. No gap-table row belongs to this task (rows-owners.json): none run.
- Rows 2-3 ready for their device job: branch `ttp/t979-sol-mystic-rows23`, head 84678d5361b on 82a371afa76
  (b44f745ba50 text 4, 84678d5361b image 4; +6/-2 lines; host tests 254 passed, 82 in the schedule file). Both cells pass
  VBench 4 of 4, background, look and audio. Still to do on that head: `ttp checks --target origin/ltx-rt`, the lane,
  one device job (default arm: Sol on mystic-t2v-10s-4, mystic-i2v-10s-4 and the three reference cells; dense on the
  8-step cells and 15 s), then `ttp push`. All 4 device jobs of this task are used: the fifth needs the coordinator.
  The old task-branch commits 3ff95aea0ae and 53a7f87aec3 are superseded by these two.
- Host test command (the root's ttnn lacks ttnn.comparison; use the t889 build tree): B=tt-project/worktrees/t889;
  `TTP_NO_DEVICE=1 TT_METAL_HOME=$B LD_LIBRARY_PATH=$B/build_Release/lib PYTHONPATH=$PWD:$B/ttnn:$B/tools ttp clip --
  python_env/bin/python -m pytest -q -p no:cacheprovider models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py
  models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py`.
- 8-step Mystic cells and Turbo 6 s: VBench still scoring at 16:05 PST (57 lines left at 15:41; after979.sh, detached
  under run 3492, writes /home/smarton/fasth3/data/t979/post.done and post/final.txt when done). Background, look and
  audio are done for them: all inside except turbo-r2v-10s-4 (seed 4245 1.57: does not land).
- Lane notes to take with the next row: a test of the `job_kind` line in `_denoise`.
