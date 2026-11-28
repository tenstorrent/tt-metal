# t871 notes (worker hand-off state), rewritten 19:05 PST 11-27 (run 3289)

## Commits

- Task branch `ttp/t871-land-main-s-66705-faster-pooled-entry-bi`, head **b3470869ad5** = main's #66705
  (cherry-pick of 72f1222b6c4) on origin/ltx-rt d7b4928b5ca. Review #889 lands it (express, user msg #1254).
- Row-max cut **5911b3c5ec6** on side ref `ttp/t871-rowmax-cut` (parent b3470869ad5): only
  `kernels/compute/sparse_ring_streaming.hpp` and `test_sparse_ring_sdpa.py` (`test_row_max_growth[pooled|kept_only]`
  + a CI_SUBSET entry). Not on the task branch until its device proof below passes.
- Local CPU build of worktree t871: clean, 16:39 PST 11-27 (`build871.sh`, `build871.done` = 0). `COMMIT.t871` names
  ee405fbbaf91, the pre-rebase head that build was made of; its host C++ equals b3470869ad5's (the rebase and the
  row-max cut changed no host C++), so the build serves arms c1 and c2. Worktree t764 (dd353bb06b04) has ltx-rt
  tip's host libs (`git diff --stat dd353bb06b04 d7b4928b5ca -- ttnn tt_metal` is empty): arm rt.

## Route (split)

### blx04 broker: the row-max cut's device proof and the op rows (chain871)

- `prep871.sh` (run, rc 0) made `/home/smarton/fasth3/data/t871/{masks,src,snap/<rt|c1|c2>}`: runtime roots with
  each arm's kernels (`pack/<arm>/sdpa`) and tests.
- `ab871.sh` = one broker job (570 s of its own, 600 s limit, preemptable). Units in order: `growth.c2 growth.c1
  tim.rt tim.c1 tim.c2 ids`; a unit that does not fit waits for the next job; markers
  `/home/smarton/fasth3/data/t871/ab/{done,try,fail}.<unit>`; log `ab/ab871.log`; ends `T871_AB_EXIT=75|1|0`.
- `chain871.sh` submits it up to 4 times (`chain_job`, state `chain871.state`, results `chain871.results`, end marker
  `chain871.done`: 0 = every unit done, 1 = failed or jobs used up, 99 = device fault after a job, see
  `chain871.safety_stop`). After each job it posts `sum871.py`'s line as a note and as o93 progress.
- Launched 18:57 PST 11-27: `ttp detach chain871 --idle-ok "waits on the blx04 broker" -- bash
  tt-project/t871/chain871.sh` (pid in `chain871.pid`, log `state/runs/3289/chain871.log`). First job: **944**, queued
  19:00 PST behind 928, 929 and six sulphur jobs. Relaunch the same command after a reboot (it adopts the job).
- Results: `ab/growth/growth.jsonl` (rows arm, id, md5, pcc_ref, result), `ab/out_<arm>/results.jsonl`
  (`op_ms` of `9600/sparse:sol:s5l24` and `9600/dense`), `ab/ids/status.txt`. One-line summary: `python3 sum871.py`.

### Exabox: the 10 s clip before/after (and the same op rows and growth test on a06u08)

- Run **`t871-all-1128T024400`** (name in `wait871.run`), build job 242370, node `auto`, submitted 18:44 PST 11-27
  with tree t871 synced at 5911b3c5ec6. Pending: bh-glx-120-a06u08 is inside another user's job 242352 (limit ends
  22:50 PST); a07u02 is unfit (8 of 33 chips read 0xffffffff at 17:57 PST); a07u08 is on the keep-off list.
  Never preempt. Latest results about 00:30 PST 11-28.
- Earlier runs: `t871-all-1128T010637`: build 242267 was cancelled (CANCELLED 0:0), the driver took that as built
  and device job 242341 ran 18:35:28-18:35:33 PST on a06u08 and failed rc 31 ("tree t871 is not built for its synced
  state: run a build job first"). `exabox/remote/fh-run.sh` now re-checks `needs_build` after the build loop.
  `t871-all-1128T023603` (build 242366, pinned to a06u08): cancelled by us 18:44 PST, never started.
- A resubmit needs worktree t871 at `git checkout --detach 5911b3c5ec6` during the sync, then `git switch` back, and
  no untracked files in it.
- Fallback if exabox has not run the clip: blx04 jobs after `tt-project/t893/{run893.sh,test_t893_drive.py,spec-s243.txt}`
  (about 4 jobs with a cold compile, A/B rule #866: arms as blocks, first clip dropped).

## Probe

`wait871.sh`: mode file `wait871.mode`: `both` (default) = 0 once chain871 ended and the exabox run in
`wait871.run` is over too, or 45 min after the chain ended; `blx04` = the chain alone; `exabox` = the run alone
(255 while the connection is down). Deadline in `wait871.deadline` (default 23:45 PST 11-27).

State at 19:02 PST 11-27: exabox build job 242370 RUNNING on a06u08 (the other user's job ended early); blx04 job
944 second in the queue behind 929.

## Next step (the wake judges)

1. `python3 tt-project/t871/sum871.py`; read `chain871.results`, `ab/ab871.log` tail.
2. Growth: both ids `passed` on c2 and c1, md5 equal c1 = c2 per id (the cut changes no output bit), `pcc_ref` over
   the test's floor. The 15 ids in `ids871.txt` passed on c2.
3. Op rows beside #840's 13.21 / 11.78 / 11.61 ms (a06u08) and #873's 11.645 (a06u08) / 11.612 (blx04 job 897):
   `fasth3-reconcile bucket "pooled-entry bias (#66705)" <rt - c1> 48 <clip change ms a step>`.
4. Proven: `git -C worktrees/t871 merge --ff-only 5911b3c5ec6` (or name the pick for the review), hand it to review;
   after the landing the review records `ttp task FastH3 superseded 840 <landed sha>`.
5. Clip: `submit.sh status t871-all-1128T024400`; when over, `submit.sh fetch` it; `timed.j<job>/<before|after|
   before2>/batch-rows.jsonl` (median ms_per_step, wall_s), mp4 md5 before vs after; reconcile (rt - c2 ms a call)
   x 48 x steady steps against the clip change; gap to 1217 ms a step and to 3.7 s.
6. End of task: ponytail lane, `ttp checks --target origin/ltx-rt`, `tp-commit --check`, the table as `message`,
   `ttp obligation receipt o93`.
