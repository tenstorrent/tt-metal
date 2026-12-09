# Exabox as FastH3's second device box (H3 speed work)

Set up by task #778 on 2026-11-26 (user msg #993: "you can use exabox if really needed!"). Exabox is a shared
Slurm cluster; blx04 stays the first box. Use exabox when blx04's queue is the bottleneck.

## Working recipe (read this first)

<!-- t778-recipe-status-start -->
**First clip in at 01:15 PST 11-27:** bh-glx-120-a07u08 (bh_wan_machines), Slurm job 240095, run `smoke6s-1127T083132`: 1138 and 1149 ms/step, whole clip 10.43 and 10.48 s (blx04: 1042 and 1049 ms/step, 9.66 and 9.70 s). The cold fill took the first 4 device job(s) of 10 min each; the job that made the clip started with 105 G of caches and ran 407 s from start to end.
<!-- t778-recipe-status-end -->

State at 06:10 PST 11-27 (task #800): three nodes take jobs: bh-glx-120-a07u08, bh-glx-120-a07u02 and, since
05:27 PST 11-27, bh-glx-120-a06u08 (bh-glx-120-a09u02 and bh-glx-120-a09u08 failed their checks: "Nodes").
**Size the job to the batch:** start-up, load and first generation about
4-6 min once, then the measured work, 2 min free; one model load per batch. A device job is 10 min unless
`--time` asks for more, at most 30 and never 20 (coordinator decision 04:55 PST 11-27, charter Resources; no
value of 1200 anywhere: the wrapper refuses 20). A repeat after exit 75 gets 30 min while
`/data/smarton/fasth3/long-repeat.on` exists on exabox: on since 05:27 PST 11-27 (see "A job that keeps exiting 75").

<!-- t800-batch-start -->
**First batched job (task #800): job 240600 on bh-glx-120-a07u02, rc 0 after 311 s (03:42-03:48 PST 11-27).**
Run `t800-batch-1127T112650`, tree t764tip, dense 6 s, seeds 0-2 x 2 reps in one model load. Weights reused
(load 29.7 s, `4 HIT / 0 MISS`), kernel cache reused (3206 M, nothing compiled, 0 program cache misses), first
generation 160.6 s (text encode 24.3, denoise 83.3, decode and audio 53.0), then the 6 timed clips in 70 s:

| Seed, rep | Whole clip | Text encode | Denoise | Decode and audio | Step |
|---|---|---|---|---|---|
| 0, 0 | 10.569 s | 0.242 s | 9.356 s | 0.971 s | 1157 ms |
| 0, 1 | 10.661 s | 0.241 s | 9.444 s | 0.976 s | 1170 ms |
| 1, 0 | 10.727 s | 0.241 s | 9.520 s | 0.967 s | 1178 ms |
| 1, 1 | 10.764 s | 0.232 s | 9.573 s | 0.959 s | 1186 ms |
| 2, 0 | 10.829 s | 0.242 s | 9.632 s | 0.955 s | 1194 ms |
| 2, 1 | 10.847 s | 0.226 s | 9.663 s | 0.958 s | 1200 ms |

Median 1182 ms/step and 10.75 s per clip (blx04: 1046 ms/step, 9.64 s). Each row adds up: denoise = preamble
0.1 + first step 1.1-1.2 + 7 x the step time, residue under 0.07 s; the VAE is 0.88-0.89 s of the tail. The
seed 0 clip's md5 is a38d0b828c08289b1323836d82cedb4c, equal to blx04's. The step time rose 3.7% from the first
clip to the sixth while the chip clocks fell under load (see "Exabox against blx04"): in an A/B, compare clips
at the same position in the job or alternate the arms. Rows and clips:
`/home/smarton/fasth3/data/exabox/t800-batch-1127T112650/`.

<!-- t800-run2 -->**Build by copy and the kernel cache per build key (run `t800-share-1127T114049`, new tree t800a):**
the build by copy worked (48 s on the login node, no build job). Job 240620 on bh-glx-120-a07u02 compiled the
kernels into the new cache `jit/key-bb82109aee38.bh-glx-120-a07u02` (0 M -> 2459 M) and exited 75 after 538 s,
as planned. **Passed:** its repeat, job 240666 (04:41-04:46 PST), started with that cache (2459 M) and ended
rc 0 after 294 s: load 26.1 s (4 HIT / 0 MISS), first generation 201.3 s (it compiled what job 240620 had not
reached), 2 cells at 10.575 s / 1158 ms and 10.628 s / 1164 ms per step, seed 0 clip md5
a38d0b828c08289b1323836d82cedb4c (the reference). Both options stay opt-in until a second tree has reused such
a cache.
<!-- t800-batch-end -->

### What is warm

- **Weights (every node):** the four 10Eros-Max models are complete in
  `/data/smarton/fasth3/dit_cache/eros/minimax-h3` (transformer 39 G, text encoder 47 G, VAE decoder 9 G, audio
  decoder 0.5 G; shared file system, filled once by jobs 240036-240084). A job loads them in 27-62 s
  (`4 HIT / 0 MISS`) on bh-glx-120-a07u08, bh-glx-120-a07u02 and (since 05:27 PST 11-27) bh-glx-120-a06u08, which have read them before. A node's first
  job reads them from the file server (231 s for the transformer in job 240145). Nobody converts them again.
  Another checkpoint, mesh or dtype is not cached: see "Cold job".
- **Kernels:** per tree in `/data/smarton/fasth3/jit/<tree>`, shared by the nodes. A new tree name starts at 0 M
  and compiles about 1200 kernels, even at a code head another tree has compiled. With
  `--env FH_SHARE_KERNELS=1` the cache is `/data/smarton/fasth3/jit/key-<build key>.<node>`: one per build key
  and node, meant for every tree with the same built sources (new, under test in the second run above: do not
  rely on it until the block above says it passed). In that mode each node compiles once more: a repeat that
  lands on another node starts at 0 M.
- **Builds:** one per tree; with `--share-build` one per build key (see "Builds").

**A node's first job reads the weights from the file server.** On a node that never ran our jobs the page cache
is cold: job 240694 on bh-glx-120-a09u02 read the transformer's weights in 262 s and was still reading the text
encoder's after 200 s more (about 30 s for all four models on a warm node). `jobs/warm-node.sh` (no device
use) reads the converted weights (108 G) and every tree's kernel cache into the node's page cache first: 210 s
in job 240759. `tt-project/t800/stage.sh` runs it before a new node's stage job.

### Where a 10 min device job goes (read from the logs)

| Job (task) | Node | Kernel cache at start | Start-up | Weight load | First generation of the arm | Timed clips | End |
|---|---|---|---|---|---|---|---|
| 240095 (t778) | a07u08 | warm (job 240084 compiled it) | about 40 s | 40 s | 303 s | 2 x 10.5 s (6 s dense) | rc 0 after 407 s |
| 240214 (t794) | a07u02 | 221 kernels missing (the decode) | 45 s | 27 s | 274 s (encode 19, denoise 67, decode 157: the compile) | 5 x 15 s (10 s clips) | stopped itself 55 s before the limit: exit 75, 6 of 15 cells kept |
| 240196 (t789) | a07u08 | empty (new tree) | 42 s | 58 s | not finished after 443 s: 1239 kernels compiled without a break | 0 | exit 75 at the test's 494 s timeout |
| 240202 (t789) | a07u02 | empty (new tree t789b, same code head as t789) | 39 s | 62 s | not finished after 434 s: 1198 kernels | 0 | exit 75, same |
| 240207 (t793) | a07u08 | empty (0 M -> 2332 M) | 45 s | 58 s | not finished after 451 s: 1216 kernels | 0 of 5 cells | exit 75, same |
| 240600 (t800) | a07u02 | complete (3206 M, nothing compiled) | about 45 s | 30 s | 161 s (encode 24, denoise 83, decode and audio 53) | 6 x 10.7 s (6 s dense) | rc 0 after 311 s |
| 240620 (t800) | a07u02 | empty (`FH_SHARE_KERNELS=1`: new cache per build key and node, 0 M -> 2459 M) | about 45 s | 48 s | not finished: kernels compiled without a break | 0 of 2 cells | exit 75 after 538 s |

Job 240206 (t791, rc 6 after 393 s) is no full-model job and was not out of time: its driver ends with 6 when
one work item was given up on ("Statically allocated circular buffers in program 560 clash with L1 buffers").

**Minutes of device work in a 10 min job, after load and compile:**

- Fixed: start-up about 45 s (node checks, chip count, test start, mesh open), weight load 27-62 s, and the last
  2 min are kept free (`FH_DEADLINE` is 45 s before the limit; the batch driver starts no generation that would
  end later than 80 s before it: clip files, stills, device close).
- **Warm** (weights and every kernel cached): about 6.5 min, from 1.5 min to 8 min after the start. The first
  generation of each arm traces the model and builds its programs: 161 s with a complete kernel cache (job
  240600); the 274 s and 303 s of jobs 240214 and 240095 still held the compile of the decode's kernels. One arm
  then has about 4 min of timed clips: job 240600 had its 6 six-second clips (10.7 s each plus 1 s to write)
  5 min after its start, with room for about 12 more. Two arms in one job leave about 75 s after their two
  first generations: 3 six-second clips per arm.
- **Cold** (new kernel cache): none. The compile of about 1200 kernels takes the whole first job (over 7.5 min
  after the load, no clip). The second job still compiles the rest of the decode (about 220 kernels, 157 s) and
  has room for about 5 clips. From the third job on it is warm.

### Sizing a batch so it ends rc 0

- **Job length:** `--time M` with M = 4-6 min (start-up, load and the first generation, once; each further arm
  with its own graph adds its first generation) + the measured work (about 13 s per six-second cell, job
  240600) + 2 min free. Default 10, at most 30, never 20. The job's own deadline (`FH_DEADLINE`, which the
  batch test reads to decide "no room for another cell") and the lint timeout follow M. One model load per
  batch: put the arms and seeds into one job instead of one job each.
- Cells = arms x seeds x reps. Each arm with its own graph (dense, sol, another frame count or resolution)
  pays its own first generation (161 s for dense 6 s with a complete kernel cache; an arm whose kernels are new
  compiles first, see "Cold"). Seeds and reps of one arm reuse the trace: they are the cheap axis.
- **Per job with the kernels cached: one arm with up to 15 six-second cells, or the two arms of an A/B with 3
  six-second cells each** (job 240600: 6 cells done 5 min into its 10). Ten-second cells: 4 per job as measured
  in job 240214 with a partly cold cache; not measured with a complete one. More cells: give `--repeat N`,
  N = ceil(cells / cells per job), plus 2 when the kernel cache is new. A repeat pays start-up, load and the
  first generations again (about 4 min for one arm).
- **Keep rows per cell.** A rerun pays start-up, load and the first generation again (about 6 min), so a driver
  that keeps nothing never finishes. `jobs/test_fh_batch.py` appends one row per cell to
  `$FH_OUT/batch-rows.jsonl` when the cell ends, skips the cells already there, skips an arm that has no open
  cell, and stops by itself before a generation that would not end in time (exit 75, rows kept; exit 0 only
  when the plan is done).
- **An A/B is one job on one node:** give both arms to one batched job (`--env FH_BATCH_ARMS=dense,sol`).
  `auto` sends the job to whichever of our nodes is free, and a repeat after exit 75 goes back to the node its
  run started on. Arms that cannot share a job name the same node with `--node`. Never compare rows from two
  nodes: a07u02 ran 1157-1200 ms/step (job 240600) where a07u08 ran 1138-1149 (job 240095).

### A job that keeps exiting 75

**A repeat can be longer than its first job.** When a run's last job exited 75 and
`/data/smarton/fasth3/long-repeat.on` exists on exabox (or the run brought a file `long-repeat.on` with
`--with`), the wrapper gives the repeat 30 min instead of the run's `--time` (`remote/fh-submit.sh`; `alloc.log`
then shows `min=30` in the submit line). Running chains gain at their next repeat without a resubmit. Off for
everyone: `tt-project/harness/bin/fasth3-exabox-conn ssh rm /data/smarton/fasth3/long-repeat.on`. **On since 05:27 PST 11-27:** task #800's
stage driver created the switch after job 240873 ran as the 30 min repeat of job 240838 (exit 75; `min=30` in
`alloc.log`) and the 15 min stage job 240881 ended rc 0 on bh-glx-120-a06u08.

**The batched job stops a repeat that makes no progress** (`jobs/h3-batch.sh`): it exits 75 only when the job
finished at least one cell, or ran out of time while the kernel cache grew by more than 50 M (size read before
and after the job). Otherwise it exits with pytest's rc and prints `nothing finished in this job`, so
`--repeat` does not loop to its cap.

Exit 75 means "out of time, progress kept"; `--repeat N` queues the job again. What its 10 min went to:

| The log shows | The 10 min went to | Fix |
|---|---|---|
| `kernel cache 0 M -> 2000+ M`, about 1200 "compile" lines, no timed clip | Kernel compile. The tree's name is new, so its kernel cache is empty, even when another tree at the same code head has compiled it all (t789b, t769b, t772b were second trees made only to run on the second node) | One tree for both nodes: the tree, its build and its kernel cache are on the shared file system, and since 03:30 PST 11-27 a submit leaves an unchanged tree alone while a job uses it. For a tree that is new anyway: `--env FH_SHARE_KERNELS=1` once it has passed |
| a first generation of 4.5-5 min, a few clips, `plan open: n of m` | The plan has more cells or arms than one job holds | Size it as above; the rows are kept and the next job goes on |
| the same cells again after a rerun | The driver keeps no rows: each rerun reloads and starts over | Rows per cell, as above |
| `MISS` in the weight load, a convert, a long write | A checkpoint, mesh or dtype the weight cache does not have | "Cold job" below |
| a build job of 4-16 min before the device job | The tree's built sources differ from every built tree, or `--share-build` was not given | "Builds" below |

### Builds

There is no place to build off the device nodes inside our rules. Slurm shows every exabox node as one whole
galaxy (1 CPU and 1 MB of memory to the scheduler), so no partition is CPU-only and two jobs never share a
node; the login node is shared and limits us to 512 processes (build 239880 failed on that limit). A build is a
build job on one of our nodes (3.6-16 min measured, limit 40 min) and takes device time from the queue
behind it. On 11-27 between 01:35 and 03:16 PST six trees were built with the build key t764tip already had
(jobs 240124, 240144, 240152, 240160, 240290, 240294: 65 min of node time). What keeps builds rare:

- **One build per build key** (the key is a hash of the tree's built sources: C++, kernels, CMake; not Python).
  With `--share-build`, when another tree with the same key is built, the login node copies that build into
  the new tree (`remote/fh-share-build.sh`: libraries, `_ttnn.so`, `runtime/`, generated files; about a minute,
  no Slurm job) and the run goes straight to its device job. When another run's build job of the same key is
  queued or running, the run waits for it and then copies: never two builds of one key. Opt-in until the
  second run above has passed.
- **A Python-only change needs no build and no new tree:** submit the same worktree again.
- **No second tree for the second node:** `--node` picks the node.

### Commands

- **Batched job (one model load, many seeds and reps):**
  ```
  tt-project/exabox/submit.sh <your worktree> tt-project/exabox/jobs/h3-batch.sh \
    --with tt-project/exabox/jobs/test_fh_batch.py \
    --env FH_BATCH_ARMS=dense --env FH_BATCH_SEEDS=0,1,2 --env FH_BATCH_REPS=2 --env FH_BATCH_FRAMES=158 \
    --node bh-glx-120-a07u08 --time 10 --repeat 2 --name t<N>-<what> --purpose "t<N> <what>"
  ```
  Arms: `dense` (tested), `sol` and `sol@<tau>` (the switches of t764's driver; not run here yet). Also
  `FH_BATCH_STEPS` (9), `FH_BATCH_PROMPT`, `FH_BATCH_CLIPS=1` (writes `mp4/<arm>_f<frames>_s<seed>.mp4` on the
  last rep). A row holds arm, seed, rep, whole clip, text encode, denoise, tail, preamble, first step, ms/step,
  VAE time, program cache misses, job and node. A driver of your own: `--with <file>` and
  `--env FH_BATCH_DRIVER=<file name>`; it must define `test_fh_batch` and keep its rows the same way.
- **One unit of t764's driver:**
  ```
  tt-project/exabox/submit.sh <your worktree> tt-project/exabox/jobs/h3-764.sh \
    --with tt-project/t764/test_t764_drive.py --env T764_FRAMES=158 --env T764_ARMS=dense \
    --node auto --time 10 --repeat 2 --name t<N>-<what> --purpose "t<N> <what>"
  ```
- A submit prints `run=<RUN>`, the `retry_when` (`submit.sh status <RUN>`: exit 0 once the run ended) and the
  fetch command (`submit.sh fetch <RUN>`: results in `/home/smarton/fasth3/data/exabox/<RUN>`, JOBS.md
  rewritten). Submit detached (`ttp detach <name> -- tt-project/exabox/submit.sh ...`): the first sync of a new
  tree takes over 5 min on the login node. A job script of your own gets `FH_OUT`, `FH_BIN`, `FH_TREE_DIR` and
  `FH_DEADLINE` and sets its environment with `fh_h3_env` (see `jobs/h3-batch.sh`).
- **Node choice:** leave `--node` out (`auto`): the job goes to whichever of our nodes is free, an idle one
  first, else the one with the fewest jobs queued. Our nodes, at most 4 for all FastH3 tasks at a time
  (coordinator, 04:15 PST 11-27): bh-glx-120-a07u08, bh-glx-120-a07u02, then staged nodes (bh-glx-120-a06u08
  first), each in use once its pre-check and stage job have cleared it (see "Rules" and "Nodes"). The wrapper
  counts the nodes for the whole account and queues a further job on one already in use. One job runs on one
  node; a repeat after exit 75 goes back to its run's node.
- **Cold job** (a checkpoint, mesh or dtype the weight cache does not have): `--time 10 --repeat 6 --prewarm`.
  Each 10 min job converts and publishes what fits and exits 75; a model's converted weights are published
  only when that model is complete, so one model's convert, its write (39-47 G at about 130 MB/s) and nothing
  else go into one job. The 10Eros-Max fill took 4 such jobs (240036, 240045, 240062, 240084).
- <!-- t778-repair -->**bh-glx-110-a06u08** (bh_sc36_6) stays out (02:30 PST 11-27): no repair job could be submitted (task #800 left the reset attempt out: bh-glx-120-a07u08 and a07u02 are FastH3's two nodes and the 2-node limit allows no third). It needs the cluster's admins. Fault: our job 239948 hung there in the weight upload (16 of 32 chips had missed the profiler's sync at its start) and was killed by its time limit; job 239960 then failed with 'Device 18 init: failed to initialize FW! Try resetting the board'. Logs: /home/smarton/fasth3/data/exabox/smoke6s-1127T072228 (quote: tt-project/t778/failed-239960.txt).

## Rules (the wrapper enforces the ones it can)

**Only `bh_wan_machines` (task 1516, the coordinator's decision of 06:18 PST 2026-12-08).** FastH3 submits exabox
jobs only to partition `bh_wan_machines`, on its eight nodes `bh-glx-120-b0{2,3,4,5}u{02,08}` (`FH_OURS` in
`remote/fh-lib.sh`), and only while `sinfo -p bh_wan_machines -N` lists the node. `fh_guard` in `remote/fh-lib.sh`
checks it; `submit.sh`, `remote/fh-submit.sh` (the only `sbatch` caller) and `remote/fh-move.sh` end with one
`[fh-guard] refused: ...` line and exit 75 for any other partition or node, before any `sbatch` or `scontrol`.
`fh-submit.sh --guard [--node N]` runs the check alone; `test_guard_part.sh` proves it against stubs. The lane on
bh-glx-110-a09u20 (`bh_110a_sc16`, jobs 263449 and 263726 of task 1451) is withdrawn and no row from it counts.
The a-hosts `bh-glx-120-a0{6,7,8,9}u{02,08}` are in `bh_rev_c_sp4_A2A9` since 12-08 and are not ours until the
coordinator adds them to `FH_OURS`. Where older text below names `FH_FALLBACK`, `FH_STAGED_PART`, a fallback node
or another partition, this rule wins.

Never preempt (task #1516, 12-08; the charter's exabox rule). `bh_wan_machines` has `PriorityTier=2` and
`PreemptMode=CANCEL`; its eight nodes are also in `bh_sc5_B2B9_D12` (tier 1), so a plain submit of ours can cancel
a job that runs there from that partition (on 12-08 `sbatch --test-only` answered `Preempts: 263967`). So:
- `fh_no_preempt` in `remote/fh-lib.sh` asks Slurm with `sbatch --test-only` for the same request, directly before
  the real `sbatch` in `remote/fh-submit.sh` and before `scontrol update ... ReqNodeList` in `remote/fh-move.sh`.
  An answer that names a job it preempts, or names no start time, ends the call with one `[fh-guard] refused: ...`
  line (with the job ids) and exit 75. No option or variable overrides it. `test_no_preempt.sh` tests the answer
  parser (`fh_preempts`) with canned answers.
- `fh-move.sh` takes a pending job only to a node whose `sinfo` state is exactly `idle` (`sinfo -t idle` lists
  drained nodes too); the state is read for the candidate list and again right before the move.
- On this cluster (`select/graph`) Slurm names a start time only when the job can start now. For a node that is
  drained, or busy with a job ours cannot preempt, it answers "Requested node configuration is not available",
  which is refused. So a submit passes only on a node that can take the job now, and our jobs no longer wait in
  Slurm's queue (not behind our own running job either). A driver that gets exit 75 waits on our side with an
  idle-node probe (`tt-project/t1516/probe-idle.sh` is one) and submits again. This wins over the "queued as soon
  as it is ready" text below wherever the two differ.
- Left open: the seconds between Slurm's answer and the job's start.

- Only through `tt-project/exabox/submit.sh`: every job is one self-ending `sbatch` job on one whole node.
  No `salloc`, no interactive `srun`, nothing device-related on the login node.
- Every job is queued with plain `sbatch` as soon as it is ready, and Slurm decides when it starts. There is
  no idle-time condition (user msg #1027, 23:04 PST 11-26: "don't ever wait. queue tests right away"; the
  earlier "idle 2 h" rule is gone). We never preempt: no qos or priority option, and since 12-08 the
  `sbatch --test-only` check above, which refuses a submit on a node that cannot take the job now. An idle
  candidate is taken first, then the candidate with the fewest jobs on it.
- Order among our own jobs (task #849, 11-27): device and build jobs first, scoring (`--mode cpu`) in the gaps.
  The cluster's priority weights are all 0, so `--nice` does nothing and jobs that ask for one node start in id
  order. So a pending scoring job gets a Slurm dependency (`afterany`) on our pending device and build jobs that
  ask for the same node: `fh_yield` in `remote/fh-lib.sh`, run at every submit and move; it changes only our own
  pending scoring jobs. Scoring jobs use at most `FH_SCORE_NODES` (2) nodes, and one while a device or build job
  of ours is pending; a device job's node choice does not count pending scoring jobs. A running scoring job
  still holds its node until it ends (at most 30 min). `alloc.log` has a `yield` line for each change. Clear one
  by hand: `scontrol update JobId=<our scoring job> Dependency=`.
- Scoring on a node that takes no device job of ours (task #849, coordinator 10:05 PST 11-27): `FH_CPU_ONLY` in
  `remote/fh-lib.sh` lists keep-off nodes whose host is fine (bh-glx-120-a07u08: 8 of 32 chips read 0xffffffff,
  which a job that opens no device does not see; job 241787 loaded the scoring environment there). A `--mode cpu`
  job with `--node auto` takes such a node first while it is idle or runs a job of ours, with no dependency on
  device jobs, even when scoring already uses its `FH_SCORE_NODES` nodes; it never queues there behind another
  user's job, and the node counts in the 4-node limit. Device and build jobs stay off it (`FH_KEEP_OFF`).
  `submit.sh move` takes pending scoring jobs there too. Off again: empty `FH_CPU_ONLY`, sync (any submit, or
  `submit.sh move`), then `submit.sh move <ids>` for what still pends there.
- Re-pointing a pending job by hand: the cluster's submit filter gives every job an exclude list (`ExcNodeList`:
  the bh_wan_machines nodes it did not ask for). `scontrol update JobId=<id> ReqNodeList=<node>` alone leaves the
  job pending with reason `BadConstraints` when the new node is on that list (job 241787, 10:34 PST 11-27); take
  the node off first (`scontrol update JobId=<id> ExcNodeList=<the list without it>`). `fh-move.sh` does both
  (`fh_unexclude` in `remote/fh-lib.sh`).
- At most 4 nodes for all of FastH3 at any time (2 until 04:15 PST 11-27), counted for the whole account and
  across all callers (submits are serialised by a lock on the cluster): bh-glx-120-a07u08 and a07u02, then the
  staged ones (`FH_STAGED` in `remote/fh-lib.sh`: bh-glx-120-a09u08, bh-glx-120-a06u08, bh-glx-120-a09u02, and
  since task #849 bh-glx-120-b05u08, bh-glx-120-b04u08, bh-glx-110-a08u14 and bh-glx-110-c04u02; `FH_STAGED_PART`
  names the partition of a staged node outside bh_wan_machines; `FH_RECHECK` lists keep-off nodes that the
  pre-check alone may run on; `tt-project/t849/stage.sh <node|check:node>...` runs both steps for a node),
  added one at a time. A staged node is cleared in two steps (charter Resources, 05:04 PST 11-27): (1) a
  seconds-long pre-check without device use, `jobs/node-check.sh` as a job named `stage-check-<node>`
  (`--time 2`): it prints hugepages, memory and load and writes `/data/smarton/fasth3/nodes/<node>.fit` when
  at least 1024 MiB of hugepages are free and the job start found 64 G of memory available (else a `.bad`
  line: the node is left out until a later pre-check passes); (2) task #800's stage job
  (`tt-project/t800/stage.sh`, a job named `stage-*`, refused without `.fit`), which writes `nodes/<node>.ok`
  after it ended rc 0 there with the node still healthy in Slurm; from then the node is part of `auto`. Any
  other job on a staged node without `.ok` is refused. A fifth node is never asked for; the other
  partitions' fallback nodes are taken only as our first or second node. **If a staged node drains or a job
  hangs on it:** `rm /data/smarton/fasth3/nodes/<node>.ok` on the login node takes it out of `auto` (a drained
  node is refused anyway); go back to the nodes that work and say so in your hand-off.
- `auto` sends each job to whichever of these nodes is free. Both arms of an A/B go into one job, so they run
  on one node; a repeat after exit 75 goes back to the node its run started on while that node takes jobs.
- Before sbatch the wrapper refuses a node that is on the keep-off list (`FH_KEEP_OFF` in `remote/fh-lib.sh`)
  or held for others (`FH_HELD`), that showed under 32 chips on the bus or bound in the cluster's last fabric
  health log, that has under 64 G of free host memory while idle and before our first job on it
  (`FH_MIN_FREE_G`; Slurm counts page cache as used), or that one of our own jobs found unfit
  in the last 12 h (`/data/smarton/fasth3/nodes/<node>.bad`). Each job also checks chips and memory itself
  (exit 30: under 32 chips, a chip whose clock does not read as a positive number (`fh_reads`, since 12-09: on
  bh-glx-120-b05u08 every read came back empty and the old check passed), or a chip whose clock, id or firmware version reads 0xffffffff, `fh_allones` in
  `remote/fh-lib.sh`, checked by `test_allones.sh`; exit 32: too little memory) and the run then moves to the
  next candidate (at most 2 more nodes per run).
- Never a node that is drained, down, reserved, in maintenance or held for others; never `scontrol update`,
  a reservation flag or another user's job. Only partition `bh_wan_machines`, only its eight nodes
  (`FH_OURS`); no fallback node in another partition (task 1516, 2026-12-08). A node whose last CI health job
  (`fabric-health-<node>`, user `ci-provisioner`) did not pass is skipped.
- The cluster runs a health check when a job starts on a node (Slurm prolog). If it fails, the cluster drains
  the node and requeues the job. The run's driver then cancels our pending job, logs the node in
  `/data/smarton/fasth3/bad-nodes.log` and tries the next candidate. It does the same when the node of a
  pending job of ours becomes drained, down or reserved while the job waits. We never resume a drained node:
  only the cluster's admins do.
- A device job gets 10 min by default and at most 30 with `--time` (coordinator decision 04:55 PST 11-27), a
  build job (no device use) at most 45 min; never 20 min for any job (user msg #945: no 1200 s setting).
  Size it to the batch ("Sizing a batch so it ends rc 0"); a run that needs more than 30 min is split into
  jobs (one arm or one length per job).
- A run that is no longer wanted is taken out with `submit.sh cancel <run>` (its driver and its own jobs
  only), so that nothing of ours stays queued.
- A device job must close the device before its time ends: a job killed mid-run can leave chips hung, and the
  next job's health check then drains the node. `jobs/h3-764.sh` shows the margins (pytest's own timeout fires
  60 s before `FH_DEADLINE`, the hard stop 25 s before).
- Our files live only under `/data/smarton/fasth3/` (NFS, shared by the login node and the nodes). Everything
  else on exabox is read-only for us. Keep our folder under 300 G.
- Code moves by `git bundle` and patch inside the wrapper, never by push. Tokens are never printed or copied.
- **Both arms of any A/B run on the same node in the same job** (`--tree2` gives the job a second tree; one
  arm per process). Nodes differ (chip clock as found, memory, neighbours), and exabox against blx04 differs
  too: never compare an exabox number with a blx04 number as an A/B.
- The project's lock (`ttp lock exabox`): the wrapper takes it itself, for one remote call (ssh or rsync) at a
  time, when `TTP_RUN_DIR` or `TTP_PROJECT` is set; `nodes` and `status` take none. Never wrap a whole call in
  it. A lock that stays busy ends the call with exit 75: before a submit's driver starts, nothing is submitted;
  after it, only the JOBS.md refresh is skipped.

## How to call it

```
# 6 s dense smoke on the staged branch (the run this task did; --prewarm only for a first run on cold caches):
tt-project/exabox/submit.sh tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-764.sh \
    --with tt-project/t764/test_t764_drive.py --env T764_FRAMES=158 --env T764_ARMS=dense \
    --repeat 6 --purpose "t778 smoke"
# it prints:  run=<name>   remote=exabox-login:/data/smarton/fasth3/runs/<name>   retry_when: .../submit.sh status <name>
tt-project/exabox/submit.sh status <name>     # exit 0 ended, 1 queued or running, 255 alias down: use it as retry_when
tt-project/exabox/submit.sh cancel <name>     # stops the run's driver and cancels its own queued or running jobs
tt-project/exabox/submit.sh fetch <name>      # copies the run folder to /home/smarton/fasth3/data/exabox/<name>
tt-project/exabox/submit.sh nodes             # read-only: which candidates take a job now (idle, or busy: it queues)
tt-project/exabox/submit.sh jobs              # rewrites JOBS.md from the cluster's records
```

`submit.sh <local worktree> <job script> [--time MIN] [--node N] [--tree2 <worktree>] [--with FILE]...
[--env K=V]... [--name S] [--purpose TEXT] [--build-time MIN] [--prewarm] [--wait-node MIN] [--repeat N]`

- `--node N[,N]`: candidates in order; default `auto` = `FH_NODES`, the cleared `FH_STAGED` nodes, `FH_SPARE`, then
  `FH_FALLBACK`, in `remote/fh-lib.sh`.
  Leave it at `auto`: trees, builds, weights and run folders are all under /data/smarton/fasth3/, which every node
  mounts, so any healthy node will do. Name a node only when a number is compared with an earlier job on that
  node. Job 241681 (t840-prof) waited for bh-glx-120-a06u08 alone because its submit passed `--node`, not
  because of node-local files. `auto` also fixes one node at submit time (`sbatch -w`): a pending job is moved
  to another node only by `remote/fh-move.sh`.
- `--wait-node MIN` (default 0, at most 600): only for the case that nothing can be queued at all (no candidate
  takes jobs, or `--node` names a fifth node while our jobs use four others): the run's driver tries again every
  2 min for up to MIN minutes. Without it the run ends at once with `RUN_RC=11` (refused).
- `--repeat N` (default 1, at most 12): run the device job again while the job script exits 75, which means
  "out of time, progress kept". Use it for the first runs of a new tree or clip length: they fill the
  converted-weight cache and the kernel cache, which does not fit one 10 min job.

What it does:
1. Sends the worktree's `HEAD` (a `git bundle` of only the commits exabox lacks) and its uncommitted and
   untracked files (a patch) to `/data/smarton/fasth3/trees/<worktree folder name>`. One folder per worktree
   name: it keeps its build, so later runs build incrementally. A tree in use by a queued or running job of
   ours is not changed (the call fails: use another worktree name or wait).
2. If the tree's compiled sources changed since its last build, it first runs a CPU-only build job on the node
   (up to `--build-time` min, default 40, shared ccache), then the device job on the same node. Python-only
   changes need no build job.
3. The device job runs your job script on the node as `bash job.sh` in the run folder, with these variables:
   `FH_OUT` (the run folder, write results here), `FH_TREE_DIR`, `FH_TREE2_DIR`, `FH_DEADLINE` (epoch second
   by which the script must have ended), `FH_BIN`. `. $FH_BIN/fh-h3-env.sh; fh_h3_env $FH_TREE_DIR` sets the
   same environment as blx04's `run764.sh` (10Eros-Max, comfy_pruned, traced, LoFi, converted-weight cache).
   `--with` files and `--env` settings land in the run folder (`job.env` is sourced before the script).
   Exit codes of a job script: 0 passed, 75 out of time with progress kept (see `--repeat`), anything else
   failed (30 and 32 are the toolkit's own: under 32 chips or a chip reading 0xffffffff, too little host memory). It must end by `FH_DEADLINE`.
4. The run's driver lives on the login node (`fh-run.sh`): the alias may drop, the run still ends by itself.
   `status` and `fetch` work whenever the alias is back. If the login node lost the driver: `submit.sh resume`.
   The run ends with `run.rc`: `RUN_RC=0` passed, 1 a job failed, 11 submit refused (nothing could be queued),
   143 cancelled.

In the run folder afterwards: `run.log` (driver), `slurm-<job>.out`, `job-<job>.out` (your script's output),
`job-<job>.rc`, `node-<node>.txt` (node facts and the chip clock as found), `aiclk-<job>.txt` (chip clock every
20 s), `stamp-<tree>` (commit, patch md5, build key, md5 of the built library), `build-<tree>.log`.

`--build-only [--prewarm]` syncs and builds without a device job; `--prewarm` also reads the weights and the
converted caches into that node's page cache, which helps the next device job on the same node.

**Added 05:00 PST 11-27:**

- **More than 10 min:** `--time 15` (1 to 30, never 20); the lint and the job's own deadline follow it.
- **Auto-move (schedule `exabox-automove`, every 5 min):** `tt-project/exabox/submit.sh automove [--dry]` runs
  `remote/fh-move.sh --auto`: each pending job of ours that was submitted for node `auto` (the `asked=` field of
  its `submit` line in `alloc.log`, else `NODE=` in its `run.env`; a scoring job with
  neither counts as `auto`, as fasth3-score names no node) goes to a node of ours that `fh-submit.sh
  --check` calls `usable now` (idle, no job of any user running or queued there), in the job's own partition.
  Never a held, keep-off or uncleared node; a device or build job only to our device nodes, a scoring job also
  to an idle `FH_CPU_ONLY` node; a job pinned with `--node <name>` and a job that is next on an idle node stay.
  It prints one JSON line per move, and nothing while the shared connection is down or the lock is busy.
  Every remote call of it has a time limit and the run 200 s (`FH_AUTOMOVE_S`), under the schedule's 240 s: a
  connection that reports up but does not answer ends the run with exit 0, and the 3rd such run in a row prints
  one line (key `exabox-automove-stalled`). The moves write to `automove.out` on the login node, under
  `automove.lock` and with 150 s of their own, so a call that is cut here stops no move half-way, and the next
  run that gets through brings its lines; `FH_AUTOMOVE_V=1` says on stderr that the move call was answered (task 1374; test: `test_automove_time.sh`, CPU-only).
- **Move a pending job to a freer node of ours:** `tt-project/exabox/submit.sh move [--dry] [--by WHO]
  <jobid>...` (`scontrol update JobId=<id> ReqNodeList=<node>`; only to a cleared node of ours with fewer of our
  jobs than are ahead of it; each move is logged in `alloc.log` and shown in JOBS.md). Leave a job where it is
  when its numbers are compared with an earlier job on that node.
  **A move never sends a job to a node its own job script would refuse:** job 240877 (task 767) was moved to
  bh-glx-120-a06u08 at 05:27 PST 11-27, started at once and ended rc=5 after 8 s, because its job script stops
  when `/` is over 88% and that node's `/` is at 91% (tree, run folder, weights and kernel cache are on `/data`,
  the same on every node: nothing was missing). `fh_root_unfit` (`remote/fh-lib.sh`) now keeps such a job off
  such a node in `move` and in `auto`; each job records the node's `root_pct=` in `nodes/<node>.txt`.
- **No `df` or `du` check of `/` in your job script:** the wrapper checks disk (`/data` in `fh-job.sbatch`). A
  script that carries `df --output=pcent / ... -le NN ... exit` runs only on nodes at or under NN%.
- **One shared connection to `exabox-login`** (user msg #1120, FastH3 #818): every ssh, scp and rsync from blx04
  to exabox goes over the one master that schedule `exabox-conn` keeps (`fasth3-exabox-conn keep`, every 2 min;
  after a refusal it waits 1, 2, 4, 8, then 15 min between attempts). Use only `tt-project/exabox/submit.sh`
  (it does), `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn ssh '<remote commands>'`, or for rsync and scp
  `-e "ssh $(/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn opts)"` and `scp $(... opts)`. Never `ssh exabox-login` by itself, never a ControlMaster or
  ControlPath of your own, never two calls in parallel (no `&`, no `xargs -P`). One call per step, carrying all
  of the step's remote commands (`... ssh 'a; b; c'`): about 10 sessions fit on the connection. A poll through
  the wrapper runs at most once a minute. A device-lint on exabox goes over it too (`templates/device-lint.sh`).
- **`exabox-login` does not answer** (from about 06:00 PST 11-27 the login node refused new ssh connections,
  "Exceeded MaxStartups": exabox infra, not the tunnel, user msg #1120): every call ends with rc 255 at once
  while the shared connection is down. rc 255 means not yet: never retry it in a loop and never by another
  route (a direct ssh, another alias, another box). Wait with
  `retry_when: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn up` (exit 0 once
  FastH3's one shared connection is live; it opens no connection, and neither does the 10-min health check
  `fasth3-health-exabox`; only schedule `exabox-conn` opens one, so never probe with an ssh of your own); put
  it only on the exabox step, never on a task's blx04 or CPU-only steps. Jobs already queued keep running and
  end by themselves.
  **Before a note, hand-off or message names a cause** (the tunnel, the user's Mac, the login node), run
  `timeout 60 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn diagnose` and quote its `verdict:` and
  `evidence:` lines. `tunnel down` only when the tunnel port on blx04 refuses the connection or nothing listens
  on it; `login node refusing` when TCP opens but the far end closes, resets or sends no banner (exabox infra:
  it asks nothing of the user's Mac); `authentication fails`; `up`. Its `load:` line counts our own ssh to the
  alias: check that first.
- **Pre-check and stage a new node:** `tt-project/t800/stage.sh` (pre-check `jobs/node-check.sh`, cold-start
  `jobs/warm-node.sh`, then one batched job); only task #800 or its follow-up runs it.

## What is staged on exabox (`/data/smarton/fasth3/`)

| What | Where |
|---|---|
| Weights (111 G, sha256 equal to blx04's) | `models/minimax-h3`, `models/10eros-max` |
| Base tree, `t764-sol-10eros-tip` at f5a3c0431f34 | `trees/t764tip` (git worktree of `t48`) |
| Python env (uv, python 3.10, blx04's package list) | `python_env` |
| Converted-weight cache for 10Eros-Max | `dit_cache/eros` |
| Kernel (JIT) cache per tree | `jit/<tree>` |
| Toolkit (copied from `tt-project/exabox/remote/` at each submit) | `bin/` |
| Run folders | `runs/<run>` |
| Every submit, start and end | `alloc.log` (source of `tt-project/exabox/JOBS.md`) |
| VBench env for scoring (uv, python 3.10, blx04's `t707/vbench_env` package list with CPU torch and headless OpenCV; `.fh-ok` holds the list's hash) | `vbench_env` |
| VBench model weights (908 M, file sizes equal to blx04's `t707/vbench_cache`; CLIP under `home/.cache/clip`) | `vbench_cache` |
| Scoring batches (list, logs, job output; the clips are removed once the logs are fetched) and `env.log` | `score/<run>/b<k>` |

## Scoring on the nodes' CPUs (task #819, user msg 1108)

blx04 serves users and scores at most 4 clips at once; the rest runs here. `harness/bin/fasth3-score --list FILE`
sends a list with more than 4 clips left to exabox by itself (`--exabox` forces it, `--local` keeps it on blx04);
`harness/bin/fasth3-score-exabox` is the driver. It copies the clips to `score/<run>/b<k>/clips/`, submits one
job per batch with `fh-submit.sh --mode cpu` (at most 2 at a time, so device jobs keep room under the 4-node
limit; the job goes to bh-glx-120-a07u08 first, a node that takes no device job of ours: `FH_CPU_ONLY` under Rules), polls once a minute over the shared connection, fetches the logs into the list's log files and
refreshes `JOBS.md`. On the node `remote/fh-score-run.py` runs the same `fasth3-score-clip.py` blx04 runs, 2
threads per process, up to 24 processes at once (2 CPUs and 9 G each), the fast dimensions of a clip in one
process and `motion_smoothness` and `dynamic_degree` each in their own. A batch that runs out of time exits 75
and gets one more 30 min job that keeps the finished parts.

- **A cpu job asks Slurm for a whole node and nothing else**: `-N 1 --exclusive --time=<min>`. The nodes are
  configured `CPUTot=1 RealMemory=1`, so `--cpus-per-task=48` or `--mem=64G` is refused ("Requested node
  configuration is not available"). The job sees all 56 CPUs and limits itself.
- A cpu job takes no device and no hugepages, needs no tree, and is never 20 minutes (8 to 30, 21 for 20).
- Staging (once, and again when blx04's environment changes): `tt-project/exabox/score-stage.sh req` writes
  `remote/score-requirements.txt` from blx04's environment, `cache` copies the weights, `env` builds the
  environment on the login node (`remote/fh-score-env.sh`, about 10 min, log `score/env.log`), `status` exits 0
  once both are ready. The driver refuses to submit (exit 75, the list then runs on blx04) until they are.
- The login node has no `libGL.so.1`: the environment uses `opencv-python-headless` of blx04's OpenCV version.

## Nodes (partition `bh_wan_machines`, read 22:47 PST 2026-11-26)

`tt-project/exabox/submit.sh nodes [N,N]` prints, read-only, whether each candidate could be taken now and why
not. All 16 nodes are Blackhole galaxies (32 chips). "CI health" is the cluster's own fabric health job of
22:22-22:30 PST 11-26 (log `/data/ci-provisioner/workflows/hc_dispatch/<node>-slurm-<job>.log`, read-only).
"Quad's records" are another project's notes on its 32-chip H3 jobs of 11-05 to 11-26: history, not today's state.

| Node | Slurm | CI health 22:22-22:30 PST | Free memory | Quad's records | Use |
|---|---|---|---|---|---|
| bh-glx-120-a07u08 | idle | 32 chips on the bus, 32 bound; tests and triage PASS | 317 G | none | candidate 1 |
| bh-glx-120-a06u02 | idle | 32/32; tests and triage PASS | 214 G | 0/32 chips since 11-12 (repaired since: 32/32 now) | **no: held for others** (lent to another person for reboot tests; project Quad's note, 11-26) |
| bh-glx-120-a07u02 | idle | 32/32; tests PASS; triage WARN (PCIe bridge AER) | 321 G | under 32/32 chips, 52 refusals | candidate 2 |
| bh-glx-120-a06u08 | idle | 32/32; tests and triage PASS | 239 G | 2 passes, 58 hangs | **node 3: in use since 05:27 PST 11-27** (`nodes/bh-glx-120-a06u08.ok`). Pre-check job 240835 (5648 MiB of hugepages free), cold-start jobs 240838 (cut on purpose, exit 75) and 240873 (its 30 min repeat: 108 G read in 214 s), stage job 240881 under a 15 min limit: rc 0 after 364 s, 2 cells 10.573 s / 1150 ms and 10.548 s / 1151 ms per step, md5 = reference, node idle afterwards. Its `/` is at 91% (84 G free): a job script with its own root-disk limit under that does not run here |
| bh-glx-120-a09u02 | idle | 32/32; tests PASS; triage WARN (PCIe bridge AER) | 103 G | tray 4 lost | **out: no free hugepages** (HugePages_Free 0 of 1412 at 04:59 PST 11-27; stage job 240694 ended exit 124 in the weight load, 240766 was cancelled; cold-start job 240759 rc 0 in 210 s). Ledger #6409. Back only after a pre-check passes; we change nothing on the node |
| bh-glx-120-a09u08 | idle | 32/32; tests PASS; triage WARN | 8.6 G | about 6 G free memory | **out: no memory** (pre-check job 240834, 05:13 PST 11-27: 4 G of 566 G available with the node idle, HugePages_Free 0 of 1412; the job ended exit 32 before any device use). Back only after a pre-check passes; we change nothing on the node |
| bh-glx-120-a08u02 | drained by the cluster when our build job 239740 was about to start, 22:19 PST (`Reason=prolog:hc:239740:smi_snapshot`): the health check every job's prolog runs could not read all chips, because tray 4 (8 of the 32 chips) has had no power since 05:22 PST 11-26 (data centre ticket DIIM-909) | failed at 07:02 PST (no device answer on one PCIe id) | - | tray 4 powered off since 05:22 PST 11-26 (DIIM-909) | **keep off** |
| bh-glx-120-b02u02 | drained (`dev_count_check`) | - | - | tray power fault (DIIM-913) | **keep off** |
| bh-glx-120-b02u08 | down | - | - | tray power fault (DIIM-963) | **keep off** |
| bh-glx-120-b03u02 | drained (`dev_count_check`) | - | - | tray power fault (DIIM-912) | **keep off** |
| bh-glx-120-a08u08 | drained ("erisc tests") | - | - | - | **no: held for others** (another user's hold; project Quad's note, 11-26) |
| bh-glx-120-b03u08 | drained (held by a person) | - | - | - | no |
| bh-glx-120-b04u08, b05u02 | down | - | - | - | no |
| bh-glx-120-b04u02, b05u08 | allocated to other users | - | - | - | no |

Pre-checks of 09:44-09:56 PST 11-27 (task #849; `tt-project/t849/stage-<node>.verdict`). None passed, so no
staging batch ran and the nodes that take our device jobs stay bh-glx-120-a07u02 and bh-glx-120-a06u08. Each
idle node tested has the cluster's standard hugepage setup, HugePages_Total 1412 with 0 free (bh-glx-120-a06u08
is the exception: 4236 with 2824 free); only root can change it.

| Node | Partition | Pre-check job | Result |
|---|---|---|---|
| bh-glx-120-b05u08 | bh_wan_machines | 241723 | out: 0 MiB of hugepages free (1412 pages, 0 free); 510 G memory free |
| bh-glx-120-b04u08 | bh_wan_machines | 241727 | out: 0 MiB of hugepages free |
| bh-glx-120-a07u08 | bh_wan_machines | 241724 | stays on the keep-off list: 8 of 32 chips still read 0xffffffff; takes our scoring (CPU-only) jobs since 10:35 PST 11-27 (`FH_CPU_ONLY`, check job 241787: environment loads, 56 CPUs, 322 G memory available) |
| bh-glx-120-a09u08 | bh_wan_machines | 241735 | out: 5 G of memory available, 64 G needed |
| bh-glx-110-a08u14 | bh_110a_sc16 | 241746 | out: 0 MiB of hugepages free |
| bh-glx-110-c04u02 | bh_sc36_5 | 241747 | out: 0 MiB of hugepages free |
| bh-glx-120-a09u02 | bh_wan_machines | none | not checked: allocated to another user's job 241657 |

<!-- t778-handover-start -->
**State at hand-over (02:30 PST 11-27).** bh-glx-120-a07u08 (bh_wan_machines) ran the 6 s dense 10Eros-Max clip (Slurm job 240095, run `smoke6s-1127T083132`, device job 5 of the run; host memory 377 G total, 323 G available; chip clocks as found: 32x1350 MHz before the job, 32x1350 MHz while it ran). The other candidates have not run H3 for us yet. `submit.sh nodes` said:

```
[fh-submit] our jobs now: 240215/PENDING/bh-glx-120-a07u08 240214/PENDING/bh-glx-120-a07u02 240207/PENDING/bh-glx-120-a07u08 240206/PENDING/bh-glx-120-a07u02 240202/PENDING/bh-glx-120-a07u02 240196/PE
bh-glx-120-a07u08: usable (busy: our job would queue behind 4 job(s))
bh-glx-120-a07u02: usable (busy: our job would queue behind 4 job(s))
bh-glx-120-a06u08: usable now
bh-glx-120-a09u02: usable now
bh-glx-110-a10u02: usable (busy: our job would queue behind 1 job(s))
bh-glx-110-a10u08: usable (busy: our job would queue behind 1 job(s))
bh-glx-110-a10u14: usable (busy: our job would queue behind 1 job(s))
bh-glx-110-a10u20: usable (busy: our job would queue behind 1 job(s))
bh-glx-110-a09u08: usable (busy: our job would queue behind 1 job(s))
bh-glx-110-a09u20: usable (busy: our job would queue behind 1 job(s))
```

<!-- t778-handover-end -->
The four candidates pass every check and take jobs at once (no idle-time condition since 00:20 PST 11-27).
Which of them really loads H3 is known only after a device job: the run folder's `node-<node>.txt` and
`/data/smarton/fasth3/nodes/<node>.txt` hold what each job found (see "What ran" below).
A drained node is never resumed by us; a keep-off node leaves `FH_KEEP_OFF` only when the data centre has
repaired it and the cluster's own health check passes again.

### Fallback nodes in other partitions (read 23:07 PST 2026-11-26)

**Withdrawn on 2026-12-08 (task 1516): no FastH3 job goes to another partition. `FH_FALLBACK` is empty and
`fh_guard` refuses every node below with exit 75. The text and table of this section are history.**

`--node auto` (the default) goes through the four candidates above first, then the fallback nodes below in this
order. It takes the first idle one that passes every check (state, health record, memory); when none is idle
the job queues on the candidate with the fewest jobs. The list is `FH_FALLBACK` in `remote/fh-lib.sh`
("node:partition"); `bh_sc36_2` and its sub-partitions are refused in `remote/fh-submit.sh`. At 00:20 PST 11-27
all six fallback nodes ran other users' jobs with 5-6 h left.

| Node | Partition | Slurm | Health record | Free memory | Last use by others | Use |
|---|---|---|---|---|---|---|
| bh-glx-110-a10u02, a10u08, a10u14, a10u20 | `bh_110a_quad9` | idle | last cluster health check 11-07/11-08: 32/32, PASS | 253-295 G (a10u20 not read) | a 6 h job on all four, ended 21:11 PST 11-26 | fallback 1-4 |
| bh-glx-110-a09u08 | `bh_110a_sc16` | idle | CI health 22:30 PST 11-26: 32/32, PASS | 231 G | CI health job, ended 22:30 PST | fallback 5 |
| bh-glx-110-a09u20 | `bh_110a_sc16` | idle | CI health 22:30 PST 11-26: 32/32, PASS | 157 G | a user's job to 22:17 PST, CI health to 22:30 PST | fallback 6 |
| bh-glx-110-a06u08 | `bh_sc36_6` | idle | none (no health log of it) | 229 G | a user's job, ended 17:58 PST 11-26 | **no: needs a board reset by the cluster's admins** (change #6381). Was fallback 7: our build job 239880 started on it at 23:10 PST and the prolog health check passed. As found: 64 cores, 566 G memory (489 G available), 32 chips at 1350 MHz, firmware 19.16.0.0, root disk 98% full (we write to /data). Job 239880 failed after 3.5 min on the process limit below, not on the node; build job 239902 built the tree (23:27-23:32 PST). Device job 239948 then hung in the weight upload (tensor 1 of 530 done, no second one in 7 min; 16 of the 32 chips had already missed the profiler's sync at start, which blx04 never shows) and was killed by its time limit; in the next job (239960) chip 18 did not start ("Device 18 init: failed to initialize FW! Try resetting the board"). Out of `FH_FALLBACK` since 23:42 PST 11-26 |
| bh-glx-110-a01u14 | `bh_sc36_6` | idle | none | 210 G | another user's bring-up jobs every few hours (last 22:33 PST) | no |

A fallback node without a fresh health record is checked by the job itself in its first seconds (32 chips,
memory: exit 30 or 32, the node is then skipped for 12 h) and by the cluster's prolog check.

## Process limits in a job

Slurm here hands the submit shell's soft limits to the job (`PropagateResourceLimits=ALL`), and the login node
allows 512 processes per user. A 64-core build, and likely a 32-chip run, needs more: build job 239880 died with
`ccache: error: Failed to fork: Resource temporarily unavailable` and `cannot execute '.../cc1plus':
posix_spawn: Operation not permitted`. `remote/fh-job.sbatch` now raises its soft limits to the node's hard
limits at its start (2,318,132 processes and 131,072 open files on bh-glx-110-a06u08) and writes them into
`node-<node>.txt` (`ulimit_u=`, `ulimit_n=`). `sbatch --propagate=NONE` is not a way out: this cluster answers
it with `Batch job submission failed: Unspecified error`. A job script must not lower the limits again.

## Exabox against blx04 (dense, 10Eros-Max, 1344x768, 9 steps = 8 forwards, seed 0, LoFi)

| Clip | blx04 (broker job 688) | exabox |
|---|---|---|
| 6 s (158 frames) | 1042 and 1049 ms/step; gen wall 9.66 and 9.70 s; clip md5 a38d0b828c08289b1323836d82cedb4c | 1138 and 1149 ms/step (+9.4% against blx04); gen wall 10.43 and 10.48 s; clip md5 a38d0b828c08289b1323836d82cedb4c; node bh-glx-120-a07u08 (bh_wan_machines), Slurm job 240095, 01:15 PST 11-27; chip clocks: 32x1350 MHz before the job and while it loaded and traced, 1068-1312 MHz in the one sample taken during a timed clip. Node bh-glx-120-a07u02, job 240600, 03:47 PST 11-27: 1157-1200 ms/step, median 1182 (+13%); gen wall 10.57-10.85 s; same md5 |
| 10 s (243 frames) | 1877 and 1889 ms/step | not measured |

Use these only to place a node, never as an A/B: both arms of an A/B run on the same node in the same job.

**The chip clocks fall under load on exabox.** The 20 s samples of `tt_aiclk` (`aiclk-<job>.txt` in each run
folder) show 32 x 1350 MHz while the model loads and traces, and 1031-1312 MHz (mean 1158-1187) in the samples
taken while timed denoise steps ran: job 240095 at 01:15:08 PST, job 240600 at 03:45:45, 03:47:25 and 03:47:46
PST (two samples in between show 5 chips at 1256-1337). That is 12-14% under 1350 MHz at the mean, about the
size of the gap to blx04 (9-13% per step) and in line with the step time rising over a job (1157 to 1200 ms
over six clips). An earlier version of this page said the clocks stayed at 1350 MHz while job 240095 ran: that
came from the samples before its timed clips. Not measured: what lowers the clock (temperature, power or a
firmware limit) and whether blx04's chips do the same under this load.

## CPU-only reference renders of the authors' code (`--ref-render`, tasks #1417 and #1420, 2026-12-06)

- `fh-submit.sh --mode cpu --ref-render --time MIN` takes up to 480 minutes (never 20) for one clip's CPU-only render with
  the authors' code: FastH3's own setting of 23:35 PST 12-06 in the charter's exabox line, which the user can set back.
  Every other job keeps the 30-minute limit. The job name gets the prefix `ref-`; a third node for such jobs is refused.
- The job saves its state after each forward, so a requeued or cut job resumes; a partition's own limit still binds
  (bh_110a_sc16: 6 h). Test: `tt-project/exabox/test_refrender_time.sh` (CPU-only).
