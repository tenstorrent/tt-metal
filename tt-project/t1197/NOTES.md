# Task #1197 notes (ErosMax full + Mystic 0.25 on LightX2V 4 and HyperFlow 8; then the note to sulphur)

Times are PST. This task continues task #1123's sequence in place: scripts in `tt-project/t1123/`, data in
`/home/smarton/fasth3/data/t1123/`, results in `/home/smarton/fasth3/private/lightx2v-10eros/` (ledger entries #6924,
#6925, #6951 on blx04 cover these folders; no new live change was made).

## 12-03: both weight leaves were removed by task #1209 (disk room for the urgent LightX2V jobs)

Read this before the resume steps: lines below that say a leaf "is on disk" are no longer true.
- 01:11 PST 12-03: the HyperFlow leaf `transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0`
  (62.1 G) and 03:05 PST 12-03: the LightX2V leaf
  `transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0` (62.1 G), both under
  `/home/smarton/fasth3/data/t1123/dit_cache-v1nm025/minimax-h3/`, were deleted under the emergency rule of
  task #1209's spec (/home under 372 G free with task #1205 open). Log: `tt-project/t1147/deleted.log`;
  why and checks: `tt-project/t1209/NOTES.md`.
- Kept: `h3-layout/v1nm025` (base, 61.7 G), the small folders in `dit_cache-v1nm025/minimax-h3/`, clips, results.
  The base may still go the same way before 06:00 PST 12-03: check that it exists (R2) before a submit.
- Each row therefore needs 2 blx04 jobs again (the first writes the leaf and ends exit 7), as R2 says for a
  leaf that is gone. A new leaf needs 62 G: check /home's free room first.

## RUN 4380 (21:12-21:30 PST 12-02): started, hand-off `waiting`

Done:
- Step 0: `tp-commit --check` listed nothing.
- Read: t1123/NOTES.md, the driver scripts. RULE.txt sha256
  75f31cd75a33591d85031ae39900be99e73cbe75d9d680b6f786796b12fd3cba (never rewritten). TABLE.txt before this task:
  sha256 e14923dab1da447bfff04882dc2eb9ce707d9d3ff420deaa47d7a3a21a22425a, 386 lines (ARM v1nlx at line 237, ARM
  v1nhf at line 302: the model for the two new rows' text; NOT yet read in full, read them at the wake).
- Edits (commit 35e693359e02): CAP 14 -> 19 in seq1123s.sh and chain1123s.sh (13 jobs ran in task #1123; 6 new at
  most); switches TASKNO (notes say task #1197), OBS (orders the 90-tick report writes to), CLIPNOTIFY=0 (no notify a
  clip: this task sends one a row once it is read); lookfollow1123.sh runs the look of the row's own stack
  (`${row%??}`: v1nm025 for v1nm025lx / v1nm025hf).
- Pre-checks at 21:15-21:20: MemAvailable 242-281 G (limit 120); `seq1123s.sh --gate`: room for 63, 126 and 164 G
  (537-544 G free on /home); `fasth3-box-health blx04`: broker up, device not held; `ttp occupancy blx04 --step test`:
  free; the broker's line had 6 jobs waiting (341-346), ours go behind them.
- Launched at 21:17 (all detached from run 4380, files in `tt-project/state/runs/4380/`):
  - `seq1197` (pid 1905444): `env TASKNO=1197 OBS="o408 o423" CLIPNOTIFY=0 bash tt-project/t1123/seq1123s.sh v1nm025`.
    It builds the base folder v1nm025 first (CPU, about 15 min for v1n; chains/hybrid-v1nm025.log/.rc/.pid, build pid
    1925777), then row v1nm025lx (2 jobs), then row v1nm025hf (2 jobs), removes each leaf after its export and the
    base after both. Log: `tt-project/t1123/chains/seq.log`; a row: `chains/<row>.ran|.results|.done|.log|.post.log`.
  - `look1197` (pid 1935862): `lookfollow1123.sh <seq1197.rc> v1nm025lx v1nm025hf`: after each row's chain ends 0 it
    runs `look1123a.py v1nm025` and writes `chains/look-<row>.rc` and `.log`.
  - `wait1197lx` (pid 1936586): `waitjob1123.sh <01:17 PST 12-03> v1nm025lx <seq1197.rc> <look1197.rc>`: ends when
    the look of row v1nm025lx is made or skipped, the follower ended, seq.log is silent for 30 min, or at 01:17.
- No device job submitted by a model; the sequence submits them (0 of 6 so far at the hand-off).

## RUN 4389 (22:00-22:20 PST 12-02): job 351's exit code fixed, row v1nm025lx started again, hand-off `waiting`

- The wake found `chains/look-v1nm025lx.rc` = "skipped: row v1nm025lx ended with chain code 1": blx04 job 351
  (row v1nm025lx's first job, 21:47-21:57 PST) ended "failed, exit 6", 0 clips, and the chain stopped (no retry on 6).
- Cause, from `/home/smarton/fasth3/data/t1123/out/v1nm025lx.d/run.last.log`: the job converted the stack (214.4 s),
  wrote the leaf (`"cache": "written", "load_s": 524.0`) and was then ended by the test's own clock,
  first error line `E       Failed: Timeout (>555.0s) from pytest-timeout.`; pytest closed in 558.03 s with rc 1, 2 s
  before the outer `timeout` (565 s) would have ended it with 124. run1123s.sh counted only 124/130/143 as the
  resumable end (exit 7), so it returned 6. The four first jobs of task #1123 (242, 257, 299, 320) hit the same
  pytest-timeout and ended 7. The device closed cleanly, no preempt, no model error. It is the expected leaf-writing
  job with a wrong exit code: one failure of the row's first job, not two for the same reason.
- Fix: `t1123/run1123s.sh` now returns 7 when run.last.log has the pytest-timeout line and no `E ...Error|Exception`
  line (commit 2018adf92623), in place before job 357 (row v1nm025hf's first job) starts.
- Row v1nm025lx again, for its render job (the leaf is on disk:
  `/home/smarton/fasth3/data/t1123/dit_cache-v1nm025/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0`):
  `chains/look-v1nm025lx.rc` renamed `look-v1nm025lx.rc.skipped-job351`; detached from run 4389
  (`tt-project/state/runs/4389/`):
  - `chain1197lx` (pid 3730453): `env TASKNO=1197 OBS="o408 o423" CLIPNOTIFY=0 bash t1123/chain1123s.sh v1nm025lx
    v1nm025lx.d alley-10-f4-d-s6,ex4s-10-f4-d-s44 - 3` (3 = one retry after a preempt; the row has used 1 job). Its
    submit of `v1nm025lx.2` is refused while job 357 waits ("at most one of its jobs waits at a time") and is retried
    every 60 s, up to 1000 times (chain1123s.sh line 19): it goes in once 357 runs.
  - `look1197lx` (pid 3756346): `lookfollow1123.sh <runs/4389/chain1197lx.rc> v1nm025lx` (the look when the row ends 0).
  - Still alive from run 4380: `seq1197` (pgid 1905444; it drives row v1nm025hf, job 357) and `look1197` (pgid
    1935862; it makes the look when row v1nm025hf ends 0; that look shows both arms if lx's clips are there).
- Deviation from step 5 (one leaf at a time), caused by job 351's exit code: when job 357 writes the HyperFlow leaf,
  two leaves (126 G) and the base are on disk until the sequence removes them. /home had 452 G free at 22:05 PST;
  about 389 G after, above the 300 G line. The alternative (delete lx's leaf, write it again) costs 2 more jobs.
  `seq1123s.sh --gate` at 22:05 PST: no room for a further 63 G write, so nothing else that writes a leaf starts.
- Removal at the end: the sequence removes `h3-layout/v1nm025` and `dit_cache-v1nm025` when row v1nm025hf ends
  clean and row v1nm025lx's `.done` is 0 with its clips exported. If lx ends after hf, they stay: remove them then
  with literal paths (item 7 below), after both rows' clips are exported.
- Jobs: 14 of 19 counted at 22:05 PST (351 the last ended; 357 queued). Left: lx 1 (2 with a preempt), hf 2.
- `tp-commit --check` lists `tt-project/t1196/rows1196.py`: task #1196's file, not mine, not touched.
- Wait: `bash tt-project/t1197/wait1197.sh 1796285291` (retry_when; exit 0 when both looks are there, one is 40
  minutes old without the other, every detached job ended, or at 00:08 PST 12-03).

## RUN 4411 (23:15-23:25 PST 12-02): PAUSED by the user's order of 22:41 PST (message id 2698), hand-off `waiting`

User's words (verbatim, message id 2698): "Jump your own line for this; pause the forward-1, Sulphur 3 and adapter
research jobs until it is answered."

- 23:16:10-23:16:13 PST: stopped with `ttp detach --stop` (only this task's): `seq1197` (group 1905444, it held row
  v1nm025hf's chain pid 3346802), `chain1197lx` (group 3730453), `look1197` (group 1935862), `look1197lx` (group
  3756346). `ttp detach --list`: all four ended (137); no process of those groups is left.
- 23:16:23 PST: withdrew blx04 job 363 (row v1nm025lx's render job `v1nm025lx.2`, queued since 22:51 PST, never
  started) with `tt-device-mcp kill 363` after checking it was still queued: "Job 363 cancelled". No other job of
  this task was queued or running (job 357 had already run 22:50-23:00 PST; `v1nm025hf.2` was never accepted).
- State kept, nothing deleted:
  - Row v1nm025lx: job 351 wrote the LightX2V leaf (see RUN 4389); 0 clips; needs 1 render job.
  - Row v1nm025hf: job 357 (22:50-23:00 PST) ended `failed exit 7` at the test's own clock after writing the
    HyperFlow leaf (run.last.log line 140: `"cache": "written", "read_s": 208.9, "load_s": 511.2`): the expected
    leaf-writing job, not a failure; 0 clips; needs 1 render job.
  - On disk under `/home/smarton/fasth3/data/t1123`: `h3-layout/v1nm025` (base) and in
    `dit_cache-v1nm025/minimax-h3/` the leaves `transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0`
    and `transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0`. /home 386 G free at 23:17 PST.
  - Jobs: 15 of 19 counted (`cat chains/*.ran | sort -u | wc -l`); 363 was cancelled in the queue, so it is no try.
    No `.done` file of either row exists; `chains/look-v1nm025lx.rc.skipped-job351` is the old skipped look.
- Wait: `test -e /home/smarton/fasth3/private/urgent-2698-answered || exit 1` (the coordinator writes that file).

## RUN 4415 (23:25-23:32 PST 12-02): empty wake, still paused, hand-off `waiting` again

- 23:25 PST: `/home/smarton/fasth3/private/urgent-2698-answered` does not exist; no new update from `ttp steer`.
- 23:27 PST, read-only: `tt-device-mcp status` shows job 362 (another project's) running and 365 (sulphur's) queued;
  no job of `t1123/run1123s.sh` queued or running; 363 is `killed` (withdrawn in the queue), 357 `failed 7` (the
  leaf-writing job). `ttp detach --list`: all five of this task's jobs ended. /home 383 G free; the base folder and
  both leaves are there (the three paths of R2). Nothing submitted, built or deleted in this run.
- Same wait and the same resume steps R1-R4 below. The next wake carries no `next_step` (it needs judgment).

### Resume (the wake after `urgent-2698-answered` exists), before the 'Next step' list

R1. `ttp steer`; `tp-commit --check`; `tt-device-mcp status` (no job of t1123/run1123s.sh may be in it);
    `fasth3-box-health blx04`; `ttp occupancy blx04 --step test`.
R2. Disk pass: the coordinator may have removed the rebuildable weight folders while /home was under 330 G. Check
    `ls -d /home/smarton/fasth3/data/t1123/h3-layout/v1nm025 /home/smarton/fasth3/data/t1123/dit_cache-v1nm025/minimax-h3/transformer_resident_*`.
    All three there: each row needs 1 job (2 in all, 2 spare). A leaf gone: that row needs 2 jobs again (the first
    writes the leaf and ends exit 7); both gone: 4 jobs, exactly the 19. Base gone: the sequence builds it again
    (CPU, about 10 min; MemAvailable at least 120 G first; `seq1123s.sh --gate` first and obey it).
R3. Relaunch as in run 4380, detached with `--idle-ok "waits on the blx04 broker"`:
    `env TASKNO=1197 OBS="o408 o423" CLIPNOTIFY=0 bash tt-project/t1123/seq1123s.sh v1nm025` (name `seq1197c`). Both
    rows are `todo` for it (no `.done`, their pids dead); with both leaves written it starts both chains, the broker
    takes one waiting job of the task at a time, the other submit is retried every 60 s. A relaunched chain numbers
    its next job from its state file (`v1nm025lx.3`, `v1nm025hf.3`); nothing adopts job 363. Row limit in ROWS is 2
    jobs a row: a row whose render job is preempted stops at its limit; then start it by hand as RUN 4389 did
    (`chain1123s.sh <row> <row>.d <plan> - 3`).
    Then `lookfollow1123.sh <runs/<this run>/seq1197c.rc> v1nm025lx v1nm025hf` (name `look1197c`), and wait on
    `wait1197.sh <deadline epoch>` or the plain `ttp detach --check` of both rcs, wake tier light until the looks exist.
R4. Then the 'Next step' list below (step 0 first).

## RUN 4477 (04:38-04:55 PST 12-03): pause over, sequence relaunched, it waits for disk room, hand-off `waiting`

- The pause of message id 2698 ended at 04:37 PST 12-03 (`/home/smarton/fasth3/private/urgent-2698-answered`). R1-R3
  done: `tp-commit --check` clean, broker up and not held, occupancy free, MemAvailable 346 G, no job of
  `t1123/run1123s.sh` in line. Base folder `h3-layout/v1nm025` is there (63 G); both leaves are gone (task #1209
  removed them), so each row needs 2 blx04 jobs: 4 in all, 15 + 4 = the cap of 19, no spare for a preempted job.
- ROWS in `t1123/seq1123s.sh`: both rows may now take 3 jobs (commit ae461559f4b4), since their chains number the next
  job `.3` (351 and 357 ran; 363 was withdrawn in the queue and is no try). `device-lint.sh` rc 0 for both rows' specs.
- Detached from run 4477, both running at 04:50 PST:
  `seq1197c` pid 3530695 (`env TASKNO=1197 OBS="o408 o423 o379" CLIPNOTIFY=0 bash tt-project/t1123/seq1123s.sh v1nm025`,
  rc `tt-project/state/runs/4477/seq1197c.rc`) and `look1197c` pid 3555429 (`lookfollow1123.sh <that rc> v1nm025lx
  v1nm025hf`, rc `tt-project/state/runs/4477/look1197c.rc`). `wait1197.sh` now tests these two rcs.
- No job submitted: the sequence's disk gate refuses a new 63 G leaf. /home has 388 G free and the gate wants 393 G
  (63 G leaf + 30 G for other tasks' jobs + the 300 G of `fasth3-blx04-disk`). It is obeyed, not changed. The sequence
  asks again every 60 s and starts row v1nm025lx by itself when the room is there, then row v1nm025hf; it writes a
  `ttp note` and the obligations' progress every 90 min and stops after 48 h.
- Nothing of this task can make the room: on /home (btrfs) the old kernel cache
  `/home/smarton/fasth3/data/t1123/jit/tt-metal-cache721253017192913126` shares all its 2.1 G with other files
  (0 B exclusive), the old tree `tree-2c54fa19e0ee` has 0.2 G exclusive. Nothing was deleted. The 5 G must come from
  other finished tasks' caches under `/home/smarton/fasth3/data` (the coordinator's disk pass).
- Next wake: if `chains/look-v1nm025{lx,hf}.rc` exist, the 'Next step' list. If the sequence ended without them
  (`seq1197c.rc` exists), read `seq1197c.log` and `chains/seq.log`, and relaunch with the same two commands when the
  cause is gone. A wake at the deadline with the rows still waiting for disk is an empty wake: hand it back.

## RUN 4496 (05:56-06:10 PST 12-03): HOLD for the LCM order (message id 2779), hand-off `waiting`

- Spec update: yield blx04 to the LCM order of 05:12 PST 12-03 (message id 2779, device task #1230) until
  `/home/smarton/fasth3/private/urgent-2779-rows-out` exists: no new blx04 job, queued jobs of ours withdrawn.
- Checked at 05:58 PST: no job of `tt-project/t1123/` runs or waits on blx04 (`tt-device-mcp status`: 425 of t1214
  running; 426, 428, 429 queued, none ours). Nothing to cancel. Jobs of this task so far: 351 and 357 (15 of 19).
- The hold is one line in `tt-project/t1123/blx04-submit.sh` (as tasks #1200 and #1214 did): exit 75 while the file is
  absent. Tested: `TTP_NO_DEVICE=1 tt-project/t1123/blx04-submit.sh tt-project/t1123/chains/spec-v1nm025lx.txt`
  prints the hold line, rc 75. The chains call that script afresh for every submit and retry a refusal every 60 s
  (1000 tries), so the running sequence (`seq1197c`, run 4477, pid 3530695) and its look follower (`look1197c`, pid
  3555429) were left running: they cannot submit during the hold and go on by themselves when the file is there.
- Disk: 350 G free on /home at 05:58 PST. The sequence's own gate still wants 393 G before a 63 G leaf (stricter than
  the update's 372 G), one leaf at a time. Base `h3-layout/v1nm025` is there; both leaves are gone.
- So two things must both be true before row v1nm025lx's first job goes in: the file above, and 393 G free.
  Resubmit needs nothing from me: rows v1nm025lx (alley-10-f4-d-s6, ex4s-10-f4-d-s44) then v1nm025hf
  (alley-10-f8-d-s6, ex4s-10-f8-d-s44), specs `chains/spec-v1nm025{lx,hf}.txt`. If the sequence has ended at a wake
  (`runs/4477/seq1197c.rc` exists): relaunch as RUN 4477 says and point `wait1197.sh` at the new rcs.
- When the hold is lifted by a spec line instead of the file: remove the hold line from `blx04-submit.sh` (temp file,
  `mv` over it) and commit with tp-commit.

## RUN 4512 (06:55-07:20 PST 12-03): hold lifted, gate set to the coordinator's 372 G line, sequence relaunched, job 440

- Spec update (urgent, message id 2802, 06:28 PST): the LCM hold is lifted; the coordinator made
  `/home/smarton/fasth3/private/urgent-2779-rows-out` at 06:46 PST, so the hold line in `t1123/blx04-submit.sh` passes
  (left in place, harmless). "Go on now with the two weight rebuilds (a leaf only with 372 G free on /home before it;
  the 300 G floor stays)".
- The sequence's own gate wanted 393 G (300 + 63 + margin 30) and /home had 376 G: the rows would never have started.
  Three coordinator updates (01:14, 05:34, 07:02 PST) name 372 G, and a newer order beats the older spec step ("never
  loosen it"), so `MARGIN_G` in `t1123/seq1123s.sh` went 30 -> 9 (372 = 300 + 63 + 9), commit 0cfb365735b9. This is a
  deviation from the spec's step 4 as first written: say so in the hand-off. `seq1123s.sh --gate` after it: "376 G
  free on /home, 1031 G in data, margin 9 G; 63 G more: room; 126 G more: no room" (so one leaf at a time holds).
- To make the running sequence read the new margin I stopped my own two detached jobs with `ttp detach --stop`
  (`look1197c`, then `seq1197c`, both of run 4477, both rc 137; no broker job of ours was in line, none ended) and
  relaunched at 07:05 PST from run 4512:
  `ttp detach seq1197d --idle-ok "waits on the blx04 broker" -- env TASKNO=1197 OBS="o408 o423 o379" CLIPNOTIFY=0 bash tt-project/t1123/seq1123s.sh v1nm025`
  `ttp detach look1197d --idle-ok "waits on the rows' sequence, which waits on the blx04 broker" -- bash tt-project/t1123/lookfollow1123.sh /home/smarton/fasth3/tt-metal/tt-project/state/runs/4512/seq1197d.rc v1nm025lx v1nm025hf`
  `wait1197.sh` now tests `runs/4512/seq1197d.rc` and `runs/4512/look1197d.rc`.
- Checked before the relaunch: `fasth3-box-health blx04` rc 0, `ttp occupancy blx04` free, no t1123 job in line, base
  `h3-layout/v1nm025` there, both leaves gone, MemAvailable 242 GB, device-lint rc 0 on both specs, killscan clean.
- The lx chain first adopted old job 363 (cancelled in the queue on 12-02, no try), then submitted **blx04 job 440**
  at 07:07 PST (row v1nm025lx's leaf-writing job; place 5, then 4, behind 436, 438, 439). Row v1nm025hf waits for it
  (one leaf at a time).
- Job count, no spare: 15 ran (351 and 357 are this task's). lx: 351 + 440 (leaf, ends exit 7 by design) + render = 3
  = its row cap. hf: 357 + leaf job + render = 3 = its row cap. Task: 15 + 4 = 19 = CAP. A preempt of any of the four
  ends that row at its cap (chain exit 16) or the task at 19 (exit 17): then report the row not rendered; the caps
  stay as they are (update: "your caps unchanged").
- Disk: 374 G free at 07:09 PST; after the lx leaf about 311 G. Under 300 G every FastH3 submit is refused by
  device-lint until room is back (the coordinator's disk pass, task #1229): the row would wait, not break. The hf
  leaf needs 372 G again: it starts only after lx's leaf is removed (the sequence does that when lx's clips are kept).
- Next wake: the 'Next step' list below when `chains/look-v1nm025{lx,hf}.rc` exist. If `runs/4512/seq1197d.rc` exists
  without them: read `runs/4512/seq1197d.log` and `chains/seq.log`'s tail, and `chains/v1nm025{lx,hf}.done`.

## Next step (the wake after `wait1197.sh` passes; written for `wait1197lx` by run 4380, still the list)

0. Read `chains/v1nm025lx.results`, `chains/v1nm025hf.results`, `chains/look-v1nm025{lx,hf}.rc` and `chains/seq.log`'s
   tail first. A row whose job failed: quote the last 20 lines and the first error line of
   `/home/smarton/fasth3/data/t1123/out/<row>.d/run.last.log`. A row whose first job failed twice for the same reason
   gets no third try (report it not runnable). If lx's look was made before hf's clips existed, the hf look (made
   later by `look1197`) covers both arms: use the newest sheets.


1. `tail -20 tt-project/t1123/chains/seq.log`; `cat chains/v1nm025lx.ran chains/v1nm025lx.results
   chains/look-v1nm025lx.rc`. A first job that ends `failed exit 7` at its time limit after writing the leaf is the
   expected leaf-writing job (jobs 299 and 320 of task #1123), not a failure. Stop condition: a row whose first job
   fails twice for the same reason gets no third try: report it as not runnable with the last 20 log lines and the
   first error line. Jobs so far: count `cat chains/*.ran | sort -u | wc -l` minus 13.
2. If the build failed (chains/hybrid-v1nm025.rc not 0): read chains/hybrid-v1nm025.log, fix, start `seq1197b` the
   same way. If the look was skipped or the sequence went silent: find why in seq.log and the row's log.
3. Row read (step 8 of the spec), for row v1nm025lx when its look is there:
   - Start noise: `clips/index.jsonl` rows `v1nm025lx-ex4s-10-f4-d-s44` and `v1nm025lx-alley-10-f4-d-s6`: their
     `noise_sha256` must equal those of `v1nlx-ex4s-10-f4-d-s44` / `v1nlx-alley-10-f4-d-s6` (hf rows: against v1nhf;
     v1nhf hedgehog video 3cf73970d8b8d41b, audio 2661cf4b2d127018).
   - Look at the sheets myself (Read tool): `crops/adapters/v1nm025-{ex4s,alley}-{A,B,frames}.png`,
     `v1nm025-alley-own.png`; numbers in `numbers-adapters-v1nm025.json` (crop numbers, scene detector, the method's
     lines: frames 0, 8, 24, 120 against the start picture, crops sign text 1150,300,192 and leaves 0,270,192; check
     they are there, else run `/home/smarton/chat-run/method.py` with `python -I`, read only). Pairs in `pairs/`,
     difference videos in `diff/`. Beside: the two ends, the same stack at full steps
     (`/home/smarton/fasth3/private/full-steps/clips/v1nm025-ex4s-10-f49-d-s44.mp4`, `v1nm025-alley-10-f49-d-s6.mp4`;
     copies in `clips/beside/`), and arms v1nlx / v1nhf (their sheets `crops/adapters/v1n-*.png`).
   - Verdict by RULE.txt: clean, not clean (cells named) or unclear. Numbers pick no verdict. Say what I saw and what
     is not checked (nobody watched the clips in motion).
4. TABLE.txt: copy it first (`TABLE.txt.before-1197` in tt-project/t1197/ or the scratch), add `ARM v1nm025lx` (later
   `ARM v1nm025hf`) after ARM v1nhf, modelled on lines 237-386. Carry the build limits of the ErosMax folder (t1123
   NOTES 'base build notes': within about 8e-4 of the file on its own timesteps; with HyperFlow the answer outside the
   8 AdaLN directions is base H3's). Seconds a forward: only what the job logs print (`step_s` in index.jsonl).
5. Page: page1123.py needs the two arms added (dict of jobs and dates at line 30, verdict texts lines 36-37, SHEETS
   line 39, the cards in main() near lines 120-130; pairs: same stack at full steps left, arm right). Rebuild:
   `cd <scratch dir> && tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I
   /home/smarton/fasth3/tt-metal/tt-project/t1123/page1123.py`. Page: `pages/index.html`.
6. One `ttp notify --severity normal` for the row, with the clip paths, the verdict and the pair paths.
7. If row v1nm025hf is not read yet: start `wait1197hf` the same way (`waitjob1123.sh <deadline> v1nm025hf
   <runs/4380/seq1197.rc> <runs/4380/look1197.rc>`, detached with --idle-ok) and hand off `waiting` on its rc.
8. After both rows: check `ls /home/smarton/fasth3/data/t1123/h3-layout /home/smarton/fasth3/data/t1123/dit_cache-v1nm025`
   are gone (the sequence removes them; else remove with literal absolute paths, nothing else); the one note to
   sulphur (`ttp note --to sulphur`, own words, under 4000 characters, ends `[Authored by AI]`): six adapter rows
   (s3m025lx, s3m025hf, v1nlx, v1nhf, v1nm025lx, v1nm025hf) with files, settings, verdicts, which are ready to serve
   (none unless clean), asks nothing of serving during their demo freeze, never asks them to probe or change a box;
   for serving ErosMax with LightX2V the exact route is merging the adapter's 312 targets into the pruned file and
   keeping its table (not built). t1123/FINAL-DRAFT.md has task #1123's wording of the four rows.
9. result.json: `message` (the answer for the chat, no AI tag), table path, page path, the note's id, cells
   erosmax-mystic-8-ex4, erosmax-mystic-4-ex4, erosmax-mystic-8-text, erosmax-mystic-4-text, both-on-s3,
   sulphur-note, `no_push`, and `tp-commit --check` clean.

## RUN 4538 (08:10 PST 12-03): woken for the spec's updates of 07:28 and 07:45 PST; still waiting on the lx render

- State read: `seq1197d` (pid 2106703) and `look1197d` (pid 2107663) of run 4512 both run (`ttp detach --check` 1).
  blx04 job 440 (lx, converts the stack and writes the leaf) ran 07:45-07:55 PST and ended `failed 7` as designed;
  the leaf is on disk (63 G). The broker then held the device 07:55-07:58 PST for its own health gate (not ours).
  blx04 job 450 (lx, the render of both clips) was submitted 07:58:58 PST and is place 3 in line behind jobs
  443 (task 1227) and 444, 445 (task 1236). 16 of 19 jobs ran; 450 is the 17th, hf needs the last two.
- Probe hardened as the 07:28 PST update asked: `wait1197.sh <deadline> [lx|hf ...]` now wakes when the look of
  the rows named is made or skipped, when neither detached job runs any more by `ttp detach --check` (ended,
  failed or gone: a dead driver no longer reads as running until the deadline), or at the deadline.
- Room: /home 299 G free at 08:06 PST with the lx leaf on disk (the 372 G line foresaw about 309; other tasks
  wrote about 10 G since). The floor refuses new submits under 300 G; job 450 was already in line. After the
  sequence removes the lx leaf (about 362 G) the hf rebuild waits for 372 G: a wait, not a failure. The line and
  the floor are not lowered. Nothing of this task is deletable now: the leaf and `jit` are read by job 450, the
  base folder `h3-layout/v1nm025` by the hf rebuild.
- 07:45 PST update (own first leaf may be deleted once its row is rendered, measured and exported): the sequence
  does this itself after lx's clips are exported; nothing to do by hand unless it stops before that.
- Next wake: `retry_when` is `bash tt-project/t1197/wait1197.sh <deadline> lx`; then 'Next step' 3-6 above for row
  v1nm025lx (noise check, sheets, numbers, verdict, TABLE.txt, page, one notify), and hand off again with rows `hf`.

## RUN 4543 (08:22-08:40 PST 12-03): row v1nm025lx read: not clean (hedgehog: blur); row v1nm025hf still waits for room

- Woken by `wait1197.sh ... lx` (look lx: 0). Row v1nm025lx: blx04 job 440 (leaf, `failed exit=7` by design, 07:56
  PST) and job 450 (both clips, `completed exit=0`, 08:17 PST), tree b6a097564b9a. 17 of 19 jobs ran.
- Noise check: both clips' start noise sha256 match ARM v1nlx's records in `clips/index.jsonl` (alley
  4e80fa05c9671667 / fa2e445e20600562, hedgehog 3cf73970d8b8d41b / 2661cf4b2d127018).
- Read by RULE.txt (sha256 75f31cd75a33..., unchanged) from the sheets in `crops/adapters/v1nm025-*`, the strips,
  the pairs against the full-steps reference and the difference videos. **Verdict: not clean (hedgehog cell: blur).**
  Shimmer: none seen on the hedgehog's still sign, unclear on the alley (the camera moves; A's difference panels show
  short straight lines over the patchwork wall and shutters). Flicker: none seen in the crop frames. Outside the
  rule's words: the hedgehog clip darkens -11.3 grey levels by f120 (v1nlx -6.0, reference -2.4); the alley's walls
  are a pale patchwork with pink streaks and the blue door has drawn panel lines the reference lacks.
  Numbers: `numbers-adapters-v1nm025.json`. An AI read stills; nobody watched the clips in motion.
- Written: `TABLE.txt` got `ARM v1nm025lx` (after ARM v1nhf) and a new closing block `NOT RENDERED YET (08:32 PST
  12-03)` naming only row v1nm025hf; 467 lines, sha256 555b6a362c45... (before this run: e14923da..., copy at
  `/home/smarton/fasth3/data/t1123/TABLE.before-run4543.txt`). `t1123/page1123.py`: `VERDICT["v1nm025lx"]` set,
  `VERDICT["v1nm025hf"] = "not read yet"`; page rebuilt: 36 cards, 0 missing files. Draft of the entry:
  `/home/smarton/fasth3/data/t1123/tmp/run4543/arm-lx.txt`.
- Told: one `ttp note`, one `ttp notify` (normal, with the clip paths; it goes out when the run ends), obligation
  progress for o408, o423 and o379 (08:33 PST; the next is due by about 10:30 PST while waiting).
- Two slips of mine, both in the note and the notify of 08:33 PST: they say the row was "read at 08:40 PST" (it was
  08:32 PST), and the note carries a GitHub link for the task that I made up and that may not open. Later notes
  name the task plainly as `task #1197`.
- Row v1nm025hf: `seq1197d` and `look1197d` of run 4512 both run (`ttp detach --check` 1 at 08:33 PST). The
  sequence holds the row for room: 365 G free on /home at 08:33 PST, it wants 372 G (the lx leaf is removed; other
  tasks' jobs wrote about 4 G since 08:20 PST). A wait, not a failure; the line and the floor are not lowered.
  It needs jobs 18 and 19 of 19 (leaf job ending exit 7 by design, then the render).
- Next wake (`bash tt-project/t1197/wait1197.sh <deadline> hf` passes): if `chains/look-v1nm025hf.rc` is 0, read
  the row by 'Next step' 3-6 above: noise check against ARM v1nhf's records, sheets, numbers, verdict; `ARM
  v1nm025hf` in TABLE.txt after the lx entry's last line (the "Who looked" line), with HyperFlow's build limit named
  (outside the 8 directions the time embedding's answer is base H3's), and the `NOT RENDERED YET` block removed;
  `VERDICT["v1nm025hf"]` in `t1123/page1123.py`; page rebuilt; one notify. Then check the sequence removed
  `/home/smarton/fasth3/data/t1123/dit_cache-v1nm025` and `h3-layout/v1nm025`, send the one note to sulphur (six
  rows, under 4,000 characters, `[Authored by AI]`), record its id, file the receipts for o408, o423, o379, and
  hand off `done` with `message`, the cells and the margin deviation (30 -> 9 G, commit 0cfb365735b9).
  If the probe passed without the look (deadline, or both detached jobs gone): read `runs/4512/seq1197d.log`,
  `chains/seq.log`'s tail and `chains/v1nm025hf.results`; a row still held for room is handed back `waiting` with a
  new deadline and a `ttp note`; a row that ended at its cap is reported not rendered, and the note to sulphur
  still goes with five rows read and that one named as not rendered.
- Room, 08:36 PST: removed `/home/smarton/fasth3/data/t1123/jit/tt-metal-cache721253017192913126` (an older
  build's kernel cache, under 3 G, 17,180 files, no file read or written since 11-30 15:11 PST by atime on a
  relatime mount: none of this task's jobs used it). The cache the jobs use, `jit/tt-metal-cache13535927564808533182`
  (5 G, written by job 450 at 08:16 PST), stays. /home after it: 364.3 G free (373,078 M), 365 G as the gate
  counts. Nothing else of this task can go: `h3-layout/v1nm025` (62 G) is the hf rebuild's input, the rest is
  under 1 G each. The row needs about 8 G more room from other tasks (the coordinator's disk pass).
- The sequence script itself posts the 2-hourly `ttp note` and the obligation progress for o408, o423, o379 every
  90 ticks (last 08:35 PST), so a wait needs no model wake for them while `seq1197d` runs.
- Handed off `waiting` at 08:40 PST with `retry_when` `bash tt-project/t1197/wait1197.sh 1796330000 hf`
  (deadline 12:33 PST 12-03).

## RUN 4548 (08:50-09:05 PST 12-03): the urgent update on the lx leaf; row v1nm025hf still waits for room

Woken by the 08:41 PST update (delete row v1nm025lx's weight leaf if it still exists; else say so and name what
else of mine can go; commit `tt-project/t1123/page1123.py` if its change is mine).
- The leaf is already gone: the sequence removed it at 08:19 PST (63 G, `chains/seq.log`), after the clips were
  exported. `/home/smarton/fasth3/data/t1123/dit_cache-v1nm025/minimax-h3/` holds only small folders.
- Nothing else of mine can go. `/home/smarton/fasth3/data/t1123` (du, 08:55 PST): `h3-layout/v1nm025` 63 G (the
  input of row v1nm025hf's build), `jit` 5 G (read by the two jobs left), two trees 0.2 G each, `out` 0.1 G (the
  lossless frame dumps of ended jobs are already removed), the rest under 1 M. The private folder
  (`/home/smarton/fasth3/private/lightx2v-10eros`: diff 1.1 G, clips 0.3 G, crops, pairs) is deliverables.
- Room: 357 G free on /home at 08:59 PST against the 372 G line (369 at 08:20, 365 at 08:35, 360 at 08:51: it is
  falling, `/home/smarton/fasth3/data` grew from 1033 G to 1041 G between 08:35 and 08:56 PST; newest writers t1185,
  t1227, t1243). About 15 G must come from other tasks' data: task #1229's disk pass. Line and floor unchanged.
- `seq1197d` and `look1197d` (run 4512) both run (`ttp detach --check`); they go on by themselves once the gate
  passes. No blx04 job of this task is in line; 17 of 19 jobs ran.
- `tt-project/t1123/page1123.py` was already committed (5f3bf41aea06); `tp-commit --check` lists nothing.
- Note posted at 08:58 PST (`update: task #1197 ...`), in `state/runs/4548/progress.md`. The lx row's notice was
  not resent.
- New file: `tt-project/t1197/SULPHUR-NOTE-DRAFT.md`, the note to sulphur with rows 1-5 written and `ROW6` to fill
  (3,070 characters; not sent). The 312-target route and the HyperFlow build limit in it are from
  `tt-project/t1123/NOTES.md` lines 534-538.
- Hand-off: `waiting` on `bash tt-project/t1197/wait1197.sh 1796330000 hf` (deadline 12:33 PST 12-03).

**Next step at the wake:** unchanged from RUN 4543's list above (read row v1nm025hf, TABLE.txt, page, one notify,
cleanup check, the note to sulphur from the draft, receipts for o408, o423, o379, hand off `done`). If the deadline
passed with the row still held for room: `ttp note` it, hand back `waiting` with a later deadline; if task #1229's
pass ended without freeing the room, say so in the hand-off and name the room still missing.

## RUN 4564 (10:17-10:25 PST 12-03): woken for the 09:28 PST update (message id 2848); job 470 in line

Woken by the spec's update: submit no new blx04 job of this task until
`/home/smarton/fasth3/private/urgent-2848-submitted` exists or 11:45 PST 12-03 passes; a job already in line stays.
- Row v1nm025hf got its room at 09:26 PST (429 G free at 09:36 PST). Job 464 wrote the weight leaf (09:40-09:50 PST,
  563.6 s, `failed exit=7` by design; `dit_cache-v1nm025/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_
  8step_v1.0_9297f4505bfd_x1.0` is there). Job 470 (both clips) was submitted at 09:52 PST, before the update reached
  the task; at 10:18 PST it is place 4 in blx04's line behind jobs 467 (t1243), 468 (t1200), 469 (t1239). It stays.
- No script change was needed for the hold: job 470 is job 19 of CAP=19 (`chains/*.ran` holds 18 ids; the chain adds
  470 when it ends), and `chain1123s.sh` line 78 refuses a submit once the count reaches the cap, also after a
  preempt or a kill. So no further job of this task can be submitted, before or after 11:45 PST.
- If job 470 is preempted, killed or fails, the row is not rendered inside the cap: report it not rendered with the
  job's last 20 log lines and first error line, send the note to sulphur with five rows read and this one named as
  not rendered, and put the re-render in `followups` (it needs a cap raise: the coordinator's decision).
- `seq1197d` and `look1197d` (run 4512) both run. `tp-commit --check` lists only other tasks' files (t1200, t1239).
- Acked with a `ttp note` at 10:20 PST. Hand-off: `waiting` on `bash tt-project/t1197/wait1197.sh 1796330000 hf`
  (deadline 12:33 PST 12-03), wake tier standard.

**Next step at the wake:** RUN 4543's list above, unchanged.

## RUN 4570 (10:36-10:52 PST 12-03): row v1nm025hf read, the note to sulphur sent, task finished

FINISHED STATE: nothing is left to render or read. Tasks #1123 and #1197 ran 19 of the 19 device jobs they may
submit. `seq1197d` and `look1197d` ended rc 0; no blx04 job of this task is in line.
- Job 470 rendered both clips of row v1nm025hf (ErosMax full + Mystic 0.25 + HyperFlow v1.0, 8 forwards; device
  files: job 464; tree b6a097564b9a). Clips exported at 10:34 PST; the sequence then removed the row's weight leaf
  (63 G), the rebuilt model folder `h3-layout/v1nm025` (62 G) and its cache folder (`chains/seq.log`).
- Read at 10:45 PST by RULE.txt (sha256 75f31cd75a33..., unchanged): not clean (hedgehog cell: blur, the fur is as
  soft as the same stack at full steps, so the adapter does not add it). Shimmer: none seen on the hedgehog's still
  sign, unclear on the alley (the camera moves in every frame). Flicker: none seen in the crop frames. Outside the
  rule's words: the hedgehog clip darkens 4.2 grey levels by frame 120 (reference 2.4; the LightX2V row 11.3), the
  alley looks like its full-steps clip but the blue door has two flower decorations the reference lacks. An AI
  read stills and crop sheets; nobody watched the clips in motion.
- `/home/smarton/fasth3/private/lightx2v-10eros/TABLE.txt`: `ARM v1nm025hf` replaces the `NOT RENDERED YET` block,
  and a closing block `ALL ADAPTER ROWS RENDERED AND READ (10:46 PST 12-03)` says all six rows are not clean.
  sha256 5c4f32d2b1f86b4f635984d6fd360d42b5843a7d36dce188d139001a8e0c17a3; the file as it was before this run:
  `/home/smarton/fasth3/data/t1123/TABLE.before-run4570.txt`.
- Page rebuilt (`tt-project/t1123/page1123.py` carries the row's verdict): 38 cards, 0 missing files,
  `/home/smarton/fasth3/private/lightx2v-10eros/pages/index.html`.
- One notice to the user for row v1nm025hf (`ttp notify --severity normal`, queued; it goes out when the run ends).
  The lx row's notice went out in run 4543 and was not resent.
- The note to sulphur went out once, at 10:46 PST: note 6bdb2e5b8736f84d (3,285 characters, sha256 318d5ee9c9dc),
  `ttp note --status` at 10:48 PST: delivered. Its text: `tt-project/t1197/SULPHUR-NOTE-DRAFT.md`. It asks nothing
  of serving. Do not send it again.
- Obligations o408, o423, o379: progress at 10:47 PST and a milestone receipt at 10:49 PST (its evidence text says 10:50)
  (`ttp obligation --milestone t1197-two-rows-and-sulphur-note receipt <id> ...`), which leaves each order open:
  this task's part is delivered, but no stack is clean, so no option is ready to serve.
- Not built: the serving route for ErosMax + LightX2V (merge the adapter's 312 targets into the pruned file and
  keep the table), see `tt-project/t1123/NOTES.md`, `Limits of this build`.
- Scratch of this run: `/home/smarton/fasth3/data/t1123/tmp/run4570/` (the entry draft, the splice script, the
  note body as sent).
