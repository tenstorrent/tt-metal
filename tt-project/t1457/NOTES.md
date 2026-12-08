# task 1457: re-review of the Flash land head (state, 2026-12-07 22:40 PST)

Head reviewed: ddc859a8060ce242068819d82414155ab47a401f (branch t1463-land; clean checkout in
tt-project/worktrees/t1456-land, branch ttp/t1456-flash-land). 879 added lines, 5 commits on origin/ltx-rt 9ef37adb150f.

Done
- Lean lane on the exact head: pass, two notes (tt-project/state/runs/5489/ponytail.json).
- Whole diff read (state/runs/5489/pony/change.diff). The five findings of review 1455 are addressed; no blocking
  correctness problem found.
- 5335e68f5e7e..ddc859a8060c touches only release() (+4) and the CPU test file (+35): W2 of blx04 job 767 stands by state.
- Swap rows on the exact head: blx04 job 984 (task 1463's hand-off, state/runs/5482/result.json).

Open
- `ttp checks --detach --target origin/ltx-rt` of run 5489 (pid in state/runs/5489/checks.pid) waits on the host load guard.
- Device test case test_flash_end_to_end[blackhole-4x8-fl2va-6fwd-10s]: task 1484, blx04 job 992 (out
  /home/smarton/fasth3/data/t1463/out/e2e4e/e2e.json), at most one more job (e2e5e). A second cut while compiling is told
  with the push; the swap clips on the exact head then stand as its device test.
- Do tests that set pipeline.transformer_config by hand (test_lowres_steps 129, 355, 865; test_decode_order 137, 184)
  still pass with the config re-read in _build_transformer? Focused CPU run on build /home/smarton/fasth3/data/builds/1544d8031e07.
- GitHub ssh was down at 22:30 PST (publickey); ttp push needs it.

Next
1. Settle the transformer_config question. 2. Read checks and the device row. 3. Pass: `ttp push --detach` in
tt-project/worktrees/t1456-land, then the landed note and one note to sulphur. Else hand off waiting.

Follow-ups to list: (a) Flash still builds and uploads an unused device time_embedder (transformer_minimax_h3.py ~379),
own device run; (b) cuts: share _TIME_EMBEDDER_KEYS and the prefixes with Turbo, drop the ref2va dead code and the
single-valued parametrizes of the device test, the stub in the release test, state left by a failed second adopt;
(c) a narrower warm-up for the device case; (d) W2 on the exact head only if wanted.

## WAKE (written 22:58 PST 12-07; the coordinator's 22:39 PST update is the rule)

Wait probe: `tt-project/t1457/ready.sh` (exit 0 = something to read). GitHub ssh alone: `tt-project/t1457/gh-ssh.sh`.
I submitted no device job and run no second checks beside the parked one.

1. Read the gates:
   - checks: `cat tt-project/state/runs/5489/checks.rc` (0 = pass, 143 = stopped) and
     `ttp checks --result tt-project/state/runs/5489`; the head must be ddc859a8060c.
   - device test (task 1484, blx04 job 992, chain c1484a): `tt-project/t1463/c1484a.done`, verdict
     `python3 -c 'import json;print(json.load(open("/home/smarton/fasth3/data/t1463/out/e2e4e/e2e.json"))["verdict"])'`,
     log `/home/smarton/fasth3/data/t1463/out/e2e4e/run.last.log`
     (`grep -nE -m5 'error|Error|FAILED|Traceback' <log>`; `tail -20 <log>`).
2. Decide:
   - checks rc 0 and verdict `passed`: push.
   - checks rc 0 and verdict `not ended in N s` (cut by the time limit while compiling) with no failure line in the
     log: push; the swap clips of blx04 job 984 on the exact head are its device test; say the cut with the push and
     in the note to sulphur. A later job of task 1484 does not hold the push.
   - a failure line in the device log: no push. Hand off `failed`, `review_failure` substantive, with the first error
     line and the last 20 log lines, one follow-up for it.
   - no verdict and `c1484a.done` reads 16 (preempted or killed): the job did not run its course; wait on task 1484's
     second chain (`tt-project/t1463/c1484b.done`; the probe already does).
   - parked checks ended without a pass (rc 143, or no verdict): `ttp push --detach` runs the same checks itself; that
     is not a second run beside it. A test of the change failing in checks.log (not excused on the base): `failed`,
     with that line.
3. Push (only from the change's worktree, only `ttp push`):
   `cp tt-project/state/runs/5489/ponytail.json $TTP_RUN_DIR/` (unedited; the size rule needs the lane pass on the
   exact head in this run's folder), then in `tt-project/worktrees/t1456-land`: `ttp push --detach`, wait on
   `ttp push --result <marker>` (hand off `waiting` on it if it takes over 20 min). Never commit in that worktree.
   origin/ltx-rt was 9ef37adb150f when the head was built; if the tip moved and the push refuses, hand off with that.
4. After the landing: `ttp note "landed: <sha> HyperFlow Flash as a model option of its own (MiniMaxH3FlashPipeline, adopt/release)"`,
   then ONE note to sulphur (draft below, under 4,000 characters), then `result.json` done with ONE follow-up:
   the time_embedder cut (Flash still builds and uploads a device time_embedder it never uses,
   `models/tt_dit/models/transformers/transformer_minimax_h3.py` about line 379; the cut changes the converted cache
   and needs its own device run). The lane's two notes (the time-embedder key names repeated from the Turbo pipeline;
   ref2va dead code and single-valued parametrizes in the device test) and my two (a stub in the release test, state
   left by a failed second adopt) go in the summary only.

GitHub ssh from blx04 has refused since the 21:36 PST reboot ("Permission denied (publickey)"); it goes through the
access bridge from the user's workstation, so nothing on blx04 repairs it. User step notified from this run
(`ttp notify --step sign-in`, check `tt-project/t1457/gh-ssh.sh`). Never create, copy or load a key for it.

## State at 23:08 PST 12-07 (run 5495; the coordinator's 22:52 PST update is the rule now)

- `ttp config FastH3 checks.test_run_max` reads 2. The parked checks run (run 5489, pid 4188739, head ddc859a8060c)
  was left in place: its own log (`tt-project/state/runs/5489/checks.out` line 19) already counts 2 workers, so the
  update's premise (a parked run keeps the old count) does not hold here and a restart would only lose its place.
  Noted to the coordinator.
- Device-test gate: SETTLED. blx04 job 992 (task 1484, chain c1484a) on ddc859a8060c: `not ended in 565 s`, pytest
  rc 124, cut while compiling kernels cold (log tail only `BuildKernels | compiled` lines), no failure line. The one
  error-level line (`Op | mesh_partition of tensor dim 3 along mesh axis 0 ...`, log line 152) is once in every job
  log of the rig, the passing swap jobs and trees without Flash included (`/home/smarton/fasth3/data/t1429/out/hffe1`,
  `/home/smarton/fasth3/data/t1419/out/hfo`). By the 22:36 PST rule it does not hold the push. In the sulphur note use
  the "did not finish" variant and name both cuts (jobs 777 and 992).
- Open gates: (i) the parked checks of run 5489 (held by host load, 51 on 32 cores at 23:06 PST; no checks.rc yet);
  (iii) GitHub ssh from blx04 (`git@github.com: Permission denied (publickey)` through the access bridge's agent
  socket; user step sent by run 5489).
- The push needs a model run: an `on_pass_cmd` has no `TTP_RUN_DIR`, and the size rule reads
  `$TTP_RUN_DIR/ponytail.json`. On the wake: `cp tt-project/state/runs/5489/ponytail.json $TTP_RUN_DIR/` first.
- Follow-ups after the landing, once (22:52 PST update point 4): (a) the two after-landing cuts of the lean review
  (share `_TIME_EMBEDDER_KEYS` and the key prefixes with the Turbo pipeline; drop the ref2va dead code and the
  single-valued parametrizes of the device test); (b) the unused device time_embedder
  (`models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py` about line 379; changes the converted
  cache; needs its own device run). My two notes (stub in the release test; state left by a failed second adopt) stay
  in the summary.

### Draft of the note to sulphur (fill <SHA> and the device-case sentence)

FastH3 landed HyperFlow Flash on ltx-rt as a model option of its own: tenstorrent/tt-metal commit <SHA>
(https://github.com/tenstorrent/tt-metal/commit/<SHA>).
How to select it: build the pipeline as `MiniMaxH3FlashPipeline`
(models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py), or call `MiniMaxH3FlashPipeline.adopt(pipeline)` on
a built pipeline; `MiniMaxH3FlashPipeline.release(pipeline)` is the way back. After either, the caller swaps the
transformer as for any weights switch; there is no other step. Weights folder: `MINIMAX_H3_FLASH_PATH` or the Hugging
Face cache; 6 forwards by default.
Tested on blx04: the switch to Flash and back (W1) on this exact head, job 984 (state restored, the clip after the way
back bit-identical to the one before, the second Flash clip bit-identical to the first). The switch from a pipeline
with the HyperFlow adapter (W2) passed by state on the head before the last fix (job 767); that fix touches only
release() and a CPU test.
Gaps, told with the landing: latent PCC 0.98867 against the line 0.99; hitch 1.67 / 1.79 / 1.60 against the line 1.61;
the S-against-O picture rows miss; W2 by state only.
Device test case test_flash_end_to_end[blackhole-4x8-fl2va-6fwd-10s]: <passed on this head, blx04 job N | did not
finish inside one 600 s job on this head (cut while compiling kernels cold, no failure line); the swap clips of job 984
stand as its device test>.
Flash is handed over dense: the author's sparse setting and our Sol attention both miss the picture lines on the
stream request (task 1474's rows).
[Authored by AI]

## State at 23:06 PST 12-07 (light wake, run 5501): the wait is over, the checks FAILED

- Parked checks run 5489 on ddc859a8060c: `checks.rc` = 1. `h3-host-tests.sh` failed; two tests are new on this head
  (failed again on the rerun, pass on base 9ef37adb150f), blocking:
  `models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py::test_pipeline_allocates_once_and_writes_only_a_new_schedule`
  and `::test_pipeline_routes_a_slot_subset_onto_the_full_roles`.
  First error line: `AttributeError: 'types.SimpleNamespace' object has no attribute '_timestep_rows'. Did you mean:
  '_timestep_inputs'?` at `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py:3946`.
  Full output: `tt-project/state/runs/5489/checks.log`, tail in `checks.out`.
- Device test (task 1484, blx04 job 992): verdict `not ended in 565 s` (cut while compiling, no failure line): by the
  22:36 PST rule it does not hold the push.
- Nothing pushed. No device job of mine.
- Next (standard tier): read the base pipeline around :3946 on ddc859a8060c and the two tests' stubs; decide whether
  the head's `_timestep_rows` hook (finding 1 of review 1455 asked to delete it) breaks the stub tests, i.e. a
  substantive failure. If so: hand off `failed`, `review_failure` substantive, `metrics.reviewed_head`
  ddc859a8060ce242068819d82414155ab47a401f, one fix follow-up (either the hook goes, or the two stub tests get the
  attribute through a real method; the fix must rerun `ttp checks --target origin/ltx-rt`). No push while the checks fail.

## State at 23:27 PST 12-07 (run 5507; the coordinator's 23:20 PST update is the rule now)

- No `failed` hand-off for the two failing tests: fix task 1456 puts one small test-side commit on top of the land
  head and reruns the CPU tests, `ttp checks` and the swap job on it; its note `ROWS flash land-head fix` names the
  new sha. My 22:40 PST verdict on the diff of ddc859a8060c stands.
- My read of `pipeline_minimax_h3.py:3946` (noted 23:19 PST): the hook is right. `MiniMaxH3Pipeline._timestep_rows`
  (line 3101) exists on every real pipeline object and returns for the base what `_timestep_inputs` returned before
  (`timestep.reshape(1,1,-1,1)`, endpoint the same). Only the `SimpleNamespace` stand-in of
  `models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py` (`_fake_pipeline`, line 291) lacks it; it already
  binds `_timestep_inputs` from the class, so the fix is one more bound line there. Only these 2 tests fail in run
  5489 (748 passed, 3 skipped).
- Never push ddc859a8060c (its checks fail), even if GitHub ssh answers first.
- Wait: `tt-project/t1457/newhead.sh` (branch `ttp/t1456-flash-land` moved off ddc859a8060c and the rows note is in a
  run's progress file). The coordinator also wakes this task with the new sha.

### On the wake with the new head NEW (standard tier)

1. `git -C tt-project/worktrees/t1456-land log --oneline ddc859a8060c..HEAD` and `git diff ddc859a8060c..HEAD --stat`:
   expected one commit, a few test lines in test_minimax_h3_adaln_precompute.py. Review only that delta. A change to
   pipeline code is allowed only if a real pipeline object could reach line 3946 without the hook (it cannot).
2. Checks on the exact NEW: in `tt-project/worktrees/t1456-land` run `ttp checks --target origin/ltx-rt` (it reuses
   task 1456's recorded pass and runs nothing; if it starts a run instead, there is no pass: `--detach` and wait).
3. Task 1456's rows note: state check ok, H1 bit-identical to H0, F2 bit-identical to F1, no failure line in the
   swap job. A failure line or a failing check: no push, hand off changes needed with the line.
4. Lean lane on the exact NEW (the size rule reads `$TTP_RUN_DIR/ponytail.json` with that head and verdict pass):
   one fresh opus subagent with the spec and `git diff origin/ltx-rt...NEW`; run 5489's verdict on ddc859a8060c was
   pass with two notes (`tt-project/state/runs/5489/ponytail.json`).
5. `bash tt-project/t1457/gh-ssh.sh`: answers: `ttp push --detach` in `tt-project/worktrees/t1456-land`, wait on its
   marker. Refused: hand off `waiting` on gh-ssh.sh, wake tier light, next step: copy this run's ponytail.json to the
   new run dir, `ttp push --detach` there.
6. After the landing: the `landed:` note, the note to sulphur (draft above; add: the device test case was cut twice
   while compiling cold, blx04 jobs 777 and 992, no failure line; the land head carries one test-side commit made
   after the diff verdict), then `done` with the follow-ups named above, once.

## State at 23:56 PST 12-07 (run 5514): the review is done, verdict pass; only the push is left

New land head: 297e7379abb5fa9e4d31004895664834fcf8151a (branch `ttp/t1456-flash-land`, worktree
`tt-project/worktrees/t1456-land`, clean; 880 added lines on origin/ltx-rt 9ef37adb150f).
- Delta ddc859a8060c..297e7379abb5: one line in `models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py`
  (`_fake_pipeline` binds the base `_timestep_rows`). Test-side only, correct. My 22:40 PST verdict on the diff stands.
- Checks on the exact head: pass, recorded in run 5506 (`checks.rc` 0, 4 commands; `ttp checks --passed --target
  origin/ltx-rt` in the land worktree reports the recorded pass and runs nothing).
- Task 1456's rows on the exact head (run 5506 progress, `/home/smarton/fasth3/data/t1456/postw/pairs.json`): swap
  blx04 job 004, 1 passed in 244.83 s; state check after H1 ok; H1 bit-identical to H0, F2 bit-identical to F1 (same
  mp4 sha as job 984). No failure line.
- Lean lane on the exact head (fresh opus subagent): pass, 3 notes (unused device time_embedder; dead ref2va branches
  in the device test; two overlapping adopt/release tests). Verdict, unedited: `ponytail-297e7379abb5.json` here
  (sha256 7b0a369d9bff...; the same file is run 5514's `ponytail.json`). The queued after-push task holds all three.
- GitHub ssh from blx04 still refuses (probed three times in this run, last at 23:56 PST), so nothing is pushed. I submitted no device job.

### The wake once `gh-ssh.sh` passes (light tier, two commands)

1. `bash tt-project/t1457/push.sh` (it copies the lane verdict into this run's folder, checks the land worktree is
   clean and on 297e7379abb5, runs `ttp push --detach` there and saves the marker in
   `/home/smarton/fasth3/data/t1457/push.marker`; safe to run twice).
   - Exit 0: `cp tt-project/t1457/waiting-on-push.json "$TTP_RUN_DIR/result.json"` and stop. That hand-off waits on
     `push-probe.sh`; when the push lands, `after-push.sh` posts the landed note and the note to sulphur
     (`sulphur-note.txt`, 2,289 characters with the sha filled in) and records done with no follow-up.
   - Exit 75: GitHub ssh refuses again: hand off `waiting` on `bash tt-project/t1457/gh-ssh.sh`, light, as before.
   - Exit 2 (the land worktree moved or is not clean): no push; ask for wake tier standard with `retry_after_s` 0.
   - Exit 5 (`ttp push` refused): quote its lines; ask for wake tier standard with `retry_after_s` 0.
2. Never `git push`, never edit the change, never push ddc859a8060c. No follow-up for the lean cuts, the unused
   time_embedder or the device case that does not fit one 600 s job (one queued task holds all four).

## Run 5634, 2026-12-08 09:35 EST: the push of 08:25 EST died, the restart is folded into the wait

- The push (marker `tt-project/state/pushes/t1457-20261208-132548-2542373.json`) ended exit 1 at 09:10 EST:
  `ttp push: TypeError: for_command() takes 2 positional arguments but 3 were given`. The harness library
  (`~/.tt-project/lib/current`) moved to 0.2.2065 at 09:01 EST under the running push. It had the lock, had rebased
  the land branch and had waited 1801 s at the host load gate. No check ran. A harness fault, not a finding.
- It left `ttp/t1456-flash-land` at 71319025351c on 15bb9b9ec960: the same six patches as the reviewed
  297e7379abb5 (`git range-diff 9ef37adb150f..297e7379abb5 15bb9b9ec960..71319025351c`: all `=`). 15bb9b9ec960
  (ErosMax colour hold) touches other hunks of `pipeline_minimax_h3.py` and no Flash path. The verdict stands: pass.
- Coordinator update of 09:15 EST: start the push again only once task 1476's proof file
  `/home/smarton/fasth3/data/t1476/spill-proved` exists (push checks then run on yyz2-d26u02). It did not appear in
  15 minutes, so nothing was changed.
- The wait: `spill-probe.sh` (proof file, or the deadline 11:32 EST), then `restart-push.sh` (puts the clean land
  branch back on 297e7379abb5 if it is still on 71319025351c, then `push.sh` with run 5634's folder, where the
  lane file lies unedited), then `push-probe.sh`, then run 5602's `after-push.sh` (the notes and the done hand-off).
- A wake means one of these failed: read `restart-push.sh`'s exit (7 no proof by the deadline, 2 land worktree moved,
  5 or 75 from `push.sh`) or the new push's log, and judge. Never `git push`, never edit the change.

## Run 5644, 2026-12-08 09:45 EST: the push runs again

Woken by the coordinator's updates of 06:30 and 06:42 PST 12-08: the proof file gates no push any more (task #1476's
finding: the TypeError came from a harness update under the waiting push; a fresh push is not affected); start the
push now, queue for the ltx-rt lock behind task #1487's push, wait on it with light wakes.

- The dead push of 08:25 EST had left the land branch on its rebased twin 71319025351c (range-diff: six patches, all
  `=`). Put back on the reviewed head 297e7379abb5 (clean worktree), then `push.sh`.
- Push started 09:46 EST: pid 1502985, marker `tt-project/state/pushes/t1457-20261208-144620-1500349.json` (also in
  `/home/smarton/fasth3/data/t1457/push.marker`), log beside it. It waits for the ltx-rt push lock, held by task
  #1487's push since 09:10 EST, which sits at blx04's host load gate (load 42-85 on 32 cores at 09:49 EST).
  The lock wait is 900 s once first in line: if task #1487's push still holds the lock at about 10:01 EST, mine
  ends with exit 75. That is no failure of the change.
- `push-probe.sh` (the `retry_when`) now covers that: it stays "not yet" with one fixed line while the push runs
  and, after a give-up on the lock, while another push holds the lock. It passes when the push landed, when the push
  gave up and the lock is free, or when the push ended any other way.
- `after-push.sh` (the `on_pass_cmd`): landed, it posts the `landed:` note and the note to sulphur and writes the
  done hand-off. Not landed, it exits 3 and a light run is woken:
  - log ends with the lock give-up (exit 75): the lock is free; if the land worktree is on a rebased twin of the
    reviewed head (check with `git range-diff`, all `=`) and clean, reset it to 297e7379abb5; run
    `bash tt-project/t1457/push.sh` once (it needs the run's `$TTP_RUN_DIR`); hand off waiting on `push-probe.sh`
    with `after-push.sh` again. Never restart a push that waits at the load gate or runs its checks.
  - a check failed (exit 4): change no code, note the failing test ids, `ttp notify` at normal, hand off `failed`.
  - a traceback like the TypeError again: no loop; `ttp notify` at normal starting `PUSH BROKEN:` with the last
    frames; keep the head.
  - rebase conflict (3) or the branch kept moving (5): a standard run judges.
- `sulphur-note.txt` and the summary in `after-push.sh` now carry the final-head rows (coordinator, 00:12 and 00:15
  PST 12-08): tracking-shot hitch 1.75 / 2.05 / 1.60 (mean 1.80) against the line 1.61, served 8-step mean 1.38,
  background kept 0.235 / 0.118 / 0.221; text requests, background ratio with speed defaults on over off 1.337 /
  1.039 / 0.893 at seeds 42 / 43 / 44 (line 1.10), mean 1.09. Tables: `/home/smarton/fasth3/data/t1465/post/PAN.txt`,
  `BG-SvO.txt`.
- `restart-push.sh` and `spill-probe.sh` are obsolete (they waited on the proof file).

## Run 5659, 2026-12-08 10:12 EST: landed

- The push of 09:46 EST did not land: its spill route to yyz2-d26u02 dropped (ssh exit 255), the H3 host tests fell back
  to blx04 and parked at the host's load gate (82.9 on 32 cores) holding the ltx-rt push lock for 19 min; the coordinator
  cancelled it at 10:06 EST. No check failed.
- 10:09 EST: the land worktree was back on 297e7379abb5 (clean), `timeout 14 ssh -o BatchMode=yes -o ConnectTimeout=8
  yyz2-d26u02 true` answered (rc 0), and `push.sh` started the same push again: marker
  `tt-project/state/pushes/t1457-20261208-150922-3690208.json`.
- 10:11 EST: it landed. `ttp push` rebased the six commits onto ltx-rt e1004b93bcb6 (task 1487's two ErosMax
  colour commits, 15bb9b9ec960 and e1004b93bcb6, landed beneath; they touch the chroma trim of the base pipeline, which
  Flash's name is not listed for). All three checks ran on yyz2-d26u02 on the rebased head: ltx-unit-tests 182 passed,
  2 skipped; ltx-ref-tests 126 passed; h3-host-tests 752 passed, 3 skipped.
- Landed head: 74111facfc6fabe745c9a08fafa7d949bfcb45e7 (origin/ltx-rt tip at 10:12 EST). `git range-diff
  9ef37adb150f..297e7379abb5 e1004b93bcb6..74111facfc6f`: all six patches `=` (4edcce3a91f9, 0da9e083b936,
  d8d5d23fbda9, bb07506c3145, 9c118918ca61, 74111facfc6f).
- `after-push.sh` posted the `landed:` note and the note to sulphur (its inbox id 42db3e88d7349e76).
- Nothing is left for this task.
