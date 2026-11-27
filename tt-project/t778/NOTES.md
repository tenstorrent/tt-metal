# t778: exabox as a second device box for the H3 speed work

State at 22:40 PST 2026-11-26 (exabox clocks are UTC = PST + 8 h).

## Done

- Node table: `tt-project/exabox/EXABOX.md`, section "Nodes". Five candidates (a07u02, a07u08, a06u02, a06u08,
  a09u02 of partition `bh_wan_machines`) are idle and passed the cluster's CI health sweep at 22:22-22:30 PST.
  Under the 2 h idle rule (a CI health job counts as another user's job) they may be taken from about
  00:30 PST 11-27. a08u02 was drained by the cluster when our first build job 239740 started on it (health
  check `smi_snapshot` failed; change #6367): it counts as the first of at most 3 candidates tried.
- Weights: `/data/smarton/fasth3/models` (46 files, 111 G, every sha256 equal to blx04's; `weights.sha256`).
- Source: `/data/smarton/fasth3/trees/t764tip` at f5a3c0431f34 (moved by `git bundle`), python env
  `/data/smarton/fasth3/python_env`, cmake configured. Not compiled yet: the compile is the run's build job.
- Wrapper `tt-project/exabox/submit.sh` and its guide `tt-project/exabox/EXABOX.md`; the cluster side is
  `tt-project/exabox/remote/` (copied to `/data/smarton/fasth3/bin` at each submit).
- Machine changes recorded: #6362 (staging under /data/smarton/fasth3), #6367 (a08u02 drain).

## Running now

Run `smoke6s-1127T063450`, started 22:35 PST with:

```
tt-project/exabox/submit.sh tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-764.sh \
  --with tt-project/t764/test_t764_drive.py --node auto --time 10 --wait-node 300 --repeat 6 --prewarm \
  --name smoke6s --purpose "t778 build + 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0)"
```

Its driver (`fh-run.sh`) runs on the exabox login node, in `/data/smarton/fasth3/runs/smoke6s-1127T063450`.
It holds nothing in Slurm while it waits: every 2 min it reads whether a candidate may be taken (up to 300 min).
Then: one build job (up to 40 min, also reads the weights into the node's page cache; one more if it runs out
of time), then the 6 s dense device job on the same node (10 min each), repeated up to 6 times while the job
script exits 75. The first device jobs only fill the converted-weight cache (96 G on blx04) and the kernel
cache; the clip and its timings come from the first job that passes.

Expected: build starts about 00:30 PST, the run ends about 01:45-02:15 PST, at the latest about 03:30 PST.

Local watcher `watch778b` (detached, `tt-project/t778/watch778.sh`): reports each finished Slurm job of the
run and records progress on order o93 every 100 min; it ends when the run ends or after 9 h.

## Next step (on the wake)

1. `tt-project/exabox/submit.sh status smoke6s-1127T063450` (exit 0 = ended), then
   `tt-project/exabox/submit.sh fetch smoke6s-1127T063450` (copies to
   `/home/smarton/fasth3/data/exabox/smoke6s-1127T063450` and rewrites JOBS.md).
2. Read `run.rc` (`RUN_RC=0` passed, 1 a job failed, 4 no usable node in 300 min, 11 refused), `run.log`,
   `node-<node>.txt` (cores, memory, chips, chip clock as found), `build-t764tip.log`, `h3-<job>.log`.
3. From the passing job's `h3-<job>.log`: the "denoise breakdown ... (N ms/step)" lines, the "t764 gen wall"
   lines and the md5 of `mp4/dense_f158_s0.mp4`. blx04's: 1042 and 1049 ms/step, gen wall 9.66 and 9.70 s,
   md5 a38d0b828c08289b1323836d82cedb4c (`/home/smarton/fasth3/data/t764/out_before_f158`).
4. If the run ended while its last device job still exited 75 (caches not full after 6 jobs) or with
   `RUN_RC=4`: start the same command again (it builds nothing new and continues from the caches).
   If a job failed: quote its last 20 log lines and its first error line before naming a cause. If a node
   cannot load H3, record why in the node table and let the run take the next candidate (at most 3 nodes).
5. Fill the exabox column of the table "Exabox against blx04" and the node facts in `EXABOX.md`;
   `tt-project/exabox/submit.sh jobs`; `squeue -u smarton` on exabox must show nothing of ours; commit with
   `tp-commit`; final `result.json` with `message`, `conclusion` and `no_push`.

## Open question for the coordinator

Whether the cluster's own CI health jobs (`fabric-health-<node>`, user `ci-provisioner`, about 7 min) restart
the 2 h idle clock. This task read the rule strictly (they do), which cost 2 h tonight. If they need not count,
the change is one line in `usable()` of `tt-project/exabox/remote/fh-submit.sh`.
