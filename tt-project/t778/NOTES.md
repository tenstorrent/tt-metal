# t778: exabox as a second device box for the H3 speed work

State at 01:00 PST 2026-11-27 (exabox clocks are UTC = PST + 8 h). Run 3010.

## Done

- Node table: `tt-project/exabox/EXABOX.md`, section "Nodes". Candidates of partition `bh_wan_machines`:
  bh-glx-120-a07u08, a07u02, a06u08, a09u02 (32/32 chips in the cluster's CI health sweep of 22:22-22:30 PST
  11-26), then six fallback nodes in `bh_110a_quad9` and `bh_110a_sc16`. Keep-off (tray power faults): a08u02
  (DIIM-909; drained by the cluster when our build job 239740 started, change #6367), b02u02, b02u08, b03u02.
  Held for others: a06u02, a08u08. a09u08 is out for memory (8.6 G free).
- Weights: `/data/smarton/fasth3/models` (46 files, 111 G, every sha256 equal to blx04's; `weights.sha256`).
- Source and build: `/data/smarton/fasth3/trees/t764tip` at f5a3c0431f34 (moved by `git bundle`), python env
  `/data/smarton/fasth3/python_env`; built by job 239902 (23:27-23:32 PST 11-26).
- Wrapper `tt-project/exabox/submit.sh` and its guide `tt-project/exabox/EXABOX.md`; the cluster side is
  `tt-project/exabox/remote/` (copied to `/data/smarton/fasth3/bin` at each submit).
- **No idle-time condition since commit 02b30e8d4d91 (00:20 PST 11-27; user msg #1027).** Every job is queued
  at once with plain sbatch; an idle candidate is taken first, else the job queues on the least busy one. The
  2-node limit is counted by nodes. New mode `submit.sh cancel <run>`. Commit 711174c0bd71: `fh-submit.sh` waits
  until `sacct` knows the new job before it prints the job id (without it the driver of run
  `smoke6s-1127T083132` took job 240036 for lost 1 s after sbatch; that run's driver was restarted by hand and
  adopted the job).
- Quad got the correction of my earlier note (reply 302b0c6cd9731f41 to 35c16869537995bd).
- Machine changes recorded: #6362 (staging under /data/smarton/fasth3), #6367 (a08u02 drain), #6381
  (bh-glx-110-a06u08 needs a board reset), #6382 (the one reset attempt planned there inside our own
  sbatch job, queued by `repair778.sh submit` once the clip is in).

## What ran

| Run | Node | Jobs | Result |
|---|---|---|---|
| `build-t764tip-...` | bh-glx-120-a08u02 | 239740 | never started: the cluster's prolog health check drained the node (tray 4 without power, DIIM-909) |
| `smoke6s-1127T065117` | bh-glx-110-a06u08 (`bh_sc36_6`) | 239880 | build failed on the login node's 512-process limit carried into the job; fixed in `fh-job.sbatch` (commits 326ec0ff4746, 23d78d1298c6) |
| `smoke6s-1127T072228` | bh-glx-110-a06u08 | 239902 build ok; 239948, 239960 device | 239948: weight upload hung (tensor 1 of 530, then nothing for 7 min), killed by its time limit; 16 of 32 chips had missed the profiler's sync at start (blx04 and a07u08: none). 239960: `Device 18 init: failed to initialize FW! Try resetting the board`. Node out of the candidates, `.bad` file, change #6381. Logs: `/home/smarton/fasth3/data/exabox/smoke6s-1127T072228` |
| `smoke6s-1127T083132` | bh-glx-120-a07u08 (`bh_wan_machines`) | 240036 and its repeats | started 00:32 PST 11-27. The weights convert at about 3 tensors/s (no hang, no profiler sync timeouts); chip clocks 32x800 MHz idle before the job, 32x1350 while it runs. The first jobs fill the converted-weight cache (`/data/smarton/fasth3/dit_cache/eros`, empty before; 96 G on blx04) |

The line "pin staging: no free hugepages for a 1024 MiB ring ... per-tensor pin path" is not the cause of the
hang: blx04's own dense 6 s log (`/home/smarton/fasth3/data/t764/out_before_f158/run.log`) shows it too.

## Running now: run `smoke6s-1127T083132`

```
tt-project/exabox/submit.sh tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-764.sh \
  --with tt-project/t764/test_t764_drive.py --node auto --time 10 --wait-node 60 --repeat 6 --prewarm \
  --name smoke6s --purpose "t778 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0)"
```

Driver `fh-run.sh` on the exabox login node, folder `/data/smarton/fasth3/runs/smoke6s-1127T083132`; its done
file is `run.rc` there (`RUN_RC=0` = passed). Device jobs of 10 min each on bh-glx-120-a07u08, repeated up to 6
times while the job script exits 75 (out of time, caches grew). Each model's converted weights are published
to the cache only when that model is complete, so a job that ends mid-model keeps nothing of that model.
Jobs so far: 240036 (00:32-00:41 PST) converted and published the transformer (39 G); 240045 (00:41-00:50)
converted the text encoder in 337 s but ran out of time 13 G into its 47 G cache write (lost: a partial write is
not used); 240062 (from 00:50) converts it again, faster (weights now in the node's page cache). The cache
write runs at about 130 MB/s, so the text encoder needs about 6 min of write after its convert.
Expected end: about 01:20-01:35 PST 11-27.

## Next step

Coordinator update 00:38 PST 11-27 (it wins over the spec): (1) do not repeat a cold job that hits the same wall;
on exabox a job is sized to its run, never 20 min and no 1200 value; (2) when the first clip is in, the working
recipe goes to the top of `EXABOX.md`, committed, with a `ttp note`; (3) after the first clip, one board reset
attempt on bh-glx-110-a06u08 inside one self-ending sbatch job of ours; if it does not come back, leave it out
and report fault, job ids and log path.

The wait ends model-free in two stages (hand-off of run 3010):

1. `retry_when` `tt-project/exabox/submit.sh status smoke6s-1127T083132`, then `on_pass_cmd`
   `tt-project/t778/finish778.sh smoke6s-1127T083132`: strict checks (`RUN_RC=0`, pytest `1 passed`, two timed
   gens with ms/step in 300-4000, the clip's md5, none of the run's jobs in squeue), then the results row, the
   hand-over state and the recipe's status line in `EXABOX.md`, "Result" here, commit, `ttp note`, the clip
   hand-off in `tt-project/t778/result-clip.json`, and `repair778.sh submit` (queues
   `tt-project/exabox/jobs/repair-node.sh` on bh-glx-110-a06u08, run name in `tt-project/t778/repair.run`).
2. `retry_when` `tt-project/t778/repair778.sh probe`, then `on_pass_cmd` `tt-project/t778/repair778.sh finish`:
   reads the job's `REPAIR_RESET` / `REPAIR_CHIPS` / `REPAIR_OPEN` lines, fills the a06u08 line of the recipe,
   commits, and writes the task's `done` hand-off (clip hand-off plus the repair result).

If a script exits 1 a worker wakes with its output and does the step by hand:

- The run ended with `RUN_RC` not 0: read the last job's log. Exit 75 after 6 jobs, or a job without 100 M of
  new cache: look at which models are in `/data/smarton/fasth3/dit_cache/eros/minimax-h3` (blx04 has 4:
  transformer 39 G, text_encoder 47 G, vae_decoder 9.2 G, audio_decoder 0.5 G). If the text encoder's write
  never fits a 10 min job, raise the device cap in `remote/fh-submit.sh` (`MAX=10`) to 15 for that fill and
  start the same command again with `--time 14` (never 20). A failed job: quote its last 20 log lines and its
  first error line before naming a cause.
- The repair job: `repair-node.sh` resets only when the node has tt-smi, ipmitool and sudo without a password;
  otherwise `REPAIR_RESET=not-run:<why>` and the node stays out. The quote of job 239960 for the hand-off is in
  `tt-project/t778/failed-239960.txt`. Chip clocks: 800 MHz is the idle clock after any device close (a07u08
  shows it too), 1350 MHz while a job runs; a06u08's 1350 as found was the previous user's state.
- At the end `squeue -u smarton` on exabox must show nothing of this task; `tp-commit --check` lists none of ours.

## Result (smoke6s-1127T083132)

Written by `finish778.sh` at 02:30 PST 11-27. Node bh-glx-120-a07u08, Slurm job 240095 (device job 5 of the run), ended 01:15 PST 11-27.
Exabox 1138 and 1149 ms/step, gen wall 10.43 and 10.48 s, VAE decode 0.88 s; blx04 (job 688) 1042 and 1049 ms/step,
9.66 and 9.70 s. Clip md5 a38d0b828c08289b1323836d82cedb4c (equal to blx04's). Chip clocks as found: 32x1350 MHz before the job, 32x1350 MHz while it ran. squeue shows 8 job(s) of other FastH3 tasks, none of this run. Logs: /home/smarton/fasth3/data/exabox/smoke6s-1127T083132 (the clip stays on exabox: /data/smarton/fasth3/runs/smoke6s-1127T083132/mp4).

## Repair attempt on bh-glx-110-a06u08

Written by `repair778.sh` at 02:30 PST 11-27. Run `none: task #800 left the reset attempt out: bh-glx-120-a07u08 and a07u02 are FastH3's two nodes and the 2-node limit allows no third`, job none: reset not run, chips not read, clocks not read, mesh open not tried. bh-glx-110-a06u08 (bh_sc36_6) stays out (02:30 PST 11-27): no repair job could be submitted (task #800 left the reset attempt out: bh-glx-120-a07u08 and a07u02 are FastH3's two nodes and the 2-node limit allows no third). It needs the cluster's admins. Fault: our job 239948 hung there in the weight upload (16 of 32 chips had missed the profiler's sync at its start) and was killed by its time limit; job 239960 then failed with 'Device 18 init: failed to initialize FW! Try resetting the board'. Logs: /home/smarton/fasth3/data/exabox/smoke6s-1127T072228 (quote: tt-project/t778/failed-239960.txt).
