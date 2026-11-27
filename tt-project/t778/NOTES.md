# t778: exabox as a second device box for the H3 speed work

State at 22:55 PST 2026-11-26 (exabox clocks are UTC = PST + 8 h).

## Done

- Node table: `tt-project/exabox/EXABOX.md`, section "Nodes". Five candidates of partition `bh_wan_machines`
  (a07u08, a07u02, a06u08, a09u02; a06u02 was one until Quad's note said it is held for others) are idle and showed 32/32 chips in the cluster's CI health sweep
  of 22:22-22:30 PST. Under the 2 h idle rule (a CI health job counts as another user's job) they may be taken
  from about 00:30 PST 11-27. Keep-off list (coordinator update 22:35 PST, tray power faults): a08u02
  (DIIM-909; drained by the cluster when our build job 239740 started, change #6367), b02u02, b02u08, b03u02.
  a09u08 is out for memory (8.6 G free).
- Weights: `/data/smarton/fasth3/models` (46 files, 111 G, every sha256 equal to blx04's; `weights.sha256`).
- Source: `/data/smarton/fasth3/trees/t764tip` at f5a3c0431f34 (moved by `git bundle`), python env
  `/data/smarton/fasth3/python_env`, cmake configured. Not compiled yet: the compile is the run's build job.
- Wrapper `tt-project/exabox/submit.sh` and its guide `tt-project/exabox/EXABOX.md`; the cluster side is
  `tt-project/exabox/remote/` (copied to `/data/smarton/fasth3/bin` at each submit). Since 22:50 PST it refuses,
  before sbatch, keep-off nodes, nodes under 32/32 chips, nodes under 64 G free memory and nodes with a job
  queued; with `--wait-node` a submit that loses to another caller waits again (2-job limit across callers).
- Machine changes recorded: #6362 (staging under /data/smarton/fasth3), #6367 (a08u02 drain).
- The first unattended run `smoke6s-1127T063450` was stopped by this task at 22:42 PST (coordinator update on
  user msg #1014) before it submitted any job; its `run.rc` (`RUN_RC=0 ... build`) is not a result.

## Running now

Run `smoke6s-1127T065117`, started 22:51 PST with:

```
tt-project/exabox/submit.sh tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-764.sh \
  --with tt-project/t764/test_t764_drive.py --node auto --time 10 --wait-node 300 --repeat 6 --prewarm \
  --name smoke6s --purpose "t778 build + 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0)"
```

Its driver (`fh-run.sh`) runs on the exabox login node, in `/data/smarton/fasth3/runs/smoke6s-1127T065117`.
It holds nothing in Slurm while it waits: every 2 min it reads whether a candidate may be taken (up to 300 min).
Then: one build job (up to 40 min, also reads the weights into the node's page cache; one more if it runs out
of time), then the 6 s dense device job on the same node (10 min each), repeated up to 6 times while the job
script exits 75. The first device jobs only fill the converted-weight cache (96 G on blx04) and the kernel
cache; the clip and its timings come from the first job that passes.

State at 23:12 PST 11-26: build job **239880** runs on **bh-glx-110-a06u08** (partition `bh_sc36_6`) since
23:10 PST, 40 min limit; the cluster's prolog health check let it start. Node as found (`node-bh-glx-110-a06u08.txt`):
64 cores (EPYC 9354P; the job sees all of them although Slurm lists CPUTot=1), 566 G memory with 222 G free,
32 chips at 1350 MHz, firmware 19.16.0.0, clang++-20, ccache, cmake and ninja present, no system ffmpeg (not
needed: the clip is written with PyAV from the python env), root disk 98% full (24 G free; we write to /data).
The driver's "done" file is `/data/smarton/fasth3/runs/smoke6s-1127T065117/run.rc` (`RUN_RC=0` = passed);
`submit.sh status smoke6s-1127T065117` reads it (exit 0 once the run has ended).

Why this node: the coordinator's steer of 23:04 PST 11-26 (user msg #1021: "Get exabox onto a healthy node.")
said not to wait on `bh_wan_machines` alone. `remote/fh-lib.sh` got `FH_FALLBACK` (seven nodes in
`bh_110a_quad9`, `bh_110a_sc16`, `bh_sc36_6`, tried after the five `bh_wan_machines` candidates) and
`remote/fh-submit.sh` takes each node's own partition and refuses `bh_sc36_2`. Installed on exabox at 23:08 PST;
the waiting driver picked it up at its next 2-min check. Table: `tt-project/exabox/EXABOX.md`, "Fallback nodes".

Expected: build ends about 23:30-23:50 PST (cold, no ccache hits), then the device jobs on the same node
(10 min each, the first ones fill the caches); the run ends about 00:30-01:15 PST, at the latest about 02:30 PST.
Other FastH3 tasks call `submit.sh` tonight too (user msg #1014): they share the 2-job limit and the
candidates, so this run may wait behind them.

Local watcher `watch778c` (detached, `tt-project/t778/watch778.sh`): reports each finished Slurm job of the
run and records progress on order o93 every 100 min; it ends when the run ends or after 9 h.

## Second launch (run 2998, 23:27 PST 11-26): run `smoke6s-1127T072228`

Run `smoke6s-1127T065117` ended `RUN_RC=1`: its build job 239880 (bh-glx-110-a06u08, 23:10-23:13 PST) failed with
`ccache: error: Failed to fork: Resource temporarily unavailable` and `riscv-tt-elf-g++: fatal error: cannot
execute '.../cc1plus': posix_spawn: Operation not permitted`. Cause: Slurm carries the login node's soft limit
of 512 processes into the job. Fix (commits 326ec0ff4746, 23d78d1298c6): `fh-job.sbatch` raises its soft limits
to the node's hard limits. `sbatch --propagate=NONE` was tried and dropped: the cluster refuses such a submit
(`Unspecified error`; two refused submits at 23:22 and 23:24 PST, no job made).

The same launch command (same options, same job script) made run **`smoke6s-1127T072228`**, folder
`/data/smarton/fasth3/runs/smoke6s-1127T072228`, done file `run.rc` there. Build job **239902** runs on
bh-glx-110-a06u08 since 23:27 PST with `ulimit_u=2318132`, continuing the first build (291 steps left).
Everywhere below, read `smoke6s-1127T072228` for `smoke6s-1127T065117`.

Also in run 2998 (coordinator update 23:25 PST): bh-glx-120-a06u02 and bh-glx-120-a08u08 are held for others;
`FH_HELD` in `remote/fh-lib.sh` makes `fh-submit.sh` refuse both before sbatch, and a06u02 left `FH_NODES`.

## Next step (on the wake)

0. Since 23:10 PST 11-26 the wait ends model-free: once `submit.sh status smoke6s-1127T065117` exits 0 the daemon
   runs `tt-project/t778/finish778.sh smoke6s-1127T065117` (the hand-off's `on_pass_cmd`). It does steps 1, 2, 3
   and 5 below, but only on a clean pass (`RUN_RC=0`, pytest `1 passed`, two timed gens with ms/step in
   300-4000, the clip's md5, none of the run's jobs left in squeue): it fills EXABOX.md, appends "Result" here,
   commits and writes the `done` hand-off. On anything else it exits 1 printing `run.rc`, the driver log's tail
   and the last job log's first error line and last 20 lines: a worker then does step 4. Safe to run twice.

1. `tt-project/exabox/submit.sh status smoke6s-1127T065117` (exit 0 = ended), then
   `tt-project/exabox/submit.sh fetch smoke6s-1127T065117` (copies to
   `/home/smarton/fasth3/data/exabox/smoke6s-1127T065117` and rewrites JOBS.md).
2. Read `run.rc` (`RUN_RC=0` passed, 1 a job failed, 4 no usable node in 300 min, 11 refused, 143 stopped),
   `run.log`, `node-<node>.txt` (cores, memory, chips, chip clock as found), `build-t764tip.log`, `h3-<job>.log`.
3. From the passing job's `h3-<job>.log`: the "denoise breakdown ... (N ms/step)" lines, the "t764 gen wall"
   lines and the md5 of `mp4/dense_f158_s0.mp4`. blx04's: 1042 and 1049 ms/step, gen wall 9.66 and 9.70 s,
   md5 a38d0b828c08289b1323836d82cedb4c (`/home/smarton/fasth3/data/t764/out_before_f158`).
4. If the run ended while its last device job still exited 75 (caches not full after 6 jobs) or with
   `RUN_RC=4`: start the same command again without `--prewarm` (it builds nothing new and continues from the
   caches). If a job failed: quote its last 20 log lines and its first error line before naming a cause. If a
   node cannot load H3, record why in the node table; the run itself takes the next candidate (at most 3 nodes
   in all, a08u02 was the first). If no `bh_wan_machines` node can load H3: the fallback partitions are in
   EXABOX.md (pass `--part` through `submit.sh` first).
5. Fill the exabox column of the table "Exabox against blx04" and the node facts in `EXABOX.md`;
   `tt-project/exabox/submit.sh jobs`; `squeue -u smarton` on exabox must show nothing of ours; commit with
   `tp-commit`; final `result.json` with `message`, `conclusion` and `no_push`. Hand over as soon as one 6 s
   clip ran on a healthy node (coordinator update 22:35 PST).

## Open question for the coordinator

Whether the cluster's own CI health jobs (`fabric-health-<node>`, user `ci-provisioner`, about 7 min) restart
the 2 h idle clock. This task read the rule strictly (they do), which cost 2 h tonight. If they need not count,
the change is one line in `usable()` of `tt-project/exabox/remote/fh-submit.sh`.
