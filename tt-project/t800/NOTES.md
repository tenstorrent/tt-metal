# t800: exabox weight caches, the first 6 s clip, the batched-job recipe

State at 06:10 PST 2026-11-27 (exabox clocks and this host's `date` are UTC = PST + 8 h). Runs 3070, 3092. Task done.

## Done

- **Weight caches:** the four 10Eros-Max models are complete in `/data/smarton/fasth3/dit_cache/eros/minimax-h3`
  (shared by every node). The fill took jobs 240036, 240045, 240062, 240084 on bh-glx-120-a07u08: a 10 min job
  could not hold one model's convert, its 39-47 G write at about 130 MB/s and the reload (240045 lost the text
  encoder 13.5 G into its 47 G write; 240062 did it again and published it; 240084 wrote the audio and VAE
  decoders, then compiled kernels until its limit). No prepare job was needed after that.
- **First 6 s clip:** job 240095 (run `smoke6s-1127T083132`, a07u08), rc 0 after 407 s: weight load 40.4 s
  (4 HIT / 0 MISS), first generation 303.2 s, two timed generations 1138 and 1149 ms/step, whole clip 10.426 and
  10.485 s (blx04: 1042 and 1049 ms/step, 9.66 and 9.70 s). Clip
  `/home/smarton/fasth3/data/exabox/smoke6s-1127T083132/mp4/dense_f158_s0.mp4` (md5
  a38d0b828c08289b1323836d82cedb4c, equal to blx04's), still `dense_f158_s0_t3s.png` beside it.
  Rep 1 reconciled: text encode 0.230 + denoise 9.291 (preamble 0.1 + first step 1.1 + 7 x 1.149 = 8.04, residue
  about 0.05) + decode and audio tail 0.964 (VAE 0.88) = 10.485 s. Exabox is 9% slower per step; the attention
  op itself is 9.7% slower (13.35 against 12.17 ms per call). Corrected 04:40 PST: the clocks were not at
  1350 MHz all job. The 20 s samples (`aiclk-<job>.txt`) show 32x1350 MHz during load and trace, but
  1031-1312 MHz (mean 1158-1187) while timed denoise steps ran (job 240095 at 09:15:08Z; job 240600 at
  11:45:45Z, 11:47:25Z, 11:47:46Z). That is 12-14% under 1350 at the mean: the likely cause of the gap and of
  the step time rising over a job. Not measured: what lowers the clock, and blx04's clocks under this load.
- **Recipe:** `tt-project/exabox/EXABOX.md`, "Working recipe": what is warm, where a 10 min job goes (jobs 240095,
  240214, 240196, 240202, 240207, 240206), minutes of device work warm and cold, how to size a batch, what a job
  that keeps exiting 75 spends its time on, builds, commands.
- **Wrapper (commit 7f8d3b969e09):** `fh-sync.sh` leaves an unchanged tree alone (default, seen live at run 1's
  submit); opt-in `--share-build` (build by copy on the login node, `remote/fh-share-build.sh`; a run waits for
  another run's build of the same key) and `--env FH_SHARE_KERNELS=1|auto` (kernel cache per build key and node,
  `jit/key-<key>.<node>`, root link `/tmp/fasth3-roots/<key>`); batched job `jobs/h3-batch.sh` with
  `jobs/test_fh_batch.py`.
- Decided: a device job is 10 min by default and at most 30 with `--time`, never 20 (coordinator, 04:55 PST 11-27,
  replacing the 10 min cap of 03:30 PST; charter Resources). No CPU-only partition on exabox, so
  builds stay on the two device nodes. Step f (board reset of bh-glx-110-a06u08) was left out: a07u08 and a07u02
  are our two nodes and the limit allows no third.

## Results since 03:50 PST

- **Run 1 = job 240600 on bh-glx-120-a07u02, rc 0 after 311 s** (run `t800-batch-1127T112650`, 03:42-03:48 PST):
  load 29.7 s (4 HIT / 0 MISS), kernel cache 3206 M reused, first generation 160.6 s (encode 24.3, denoise 83.3,
  tail 53.0), 6 cells: 10.569/1157, 10.661/1170, 10.727/1178, 10.764/1186, 10.829/1194, 10.847 s / 1200 ms per
  step; median 1182 ms/step, 10.75 s. md5 s0 a38d0b828c08289b1323836d82cedb4c (reference). Data:
  `/home/smarton/fasth3/data/exabox/t800-batch-1127T112650/`. This is the a07u02 half of the o124 receipt.
- **Run 2** `t800-share-1127T114049` (tree t800a, `--share-build --env FH_SHARE_KERNELS=1`): build by copy
  worked (48 s, no build job); job 240620 compiled into the per-key cache (0 M -> 2459 M) and exited 75 after
  538 s as expected; the repeat job 240666 decides (pass: rc 0, starts with that cache, md5 a38d0b82...).
- **Four nodes (coordinator update 04:15 PST), commit 27c1f9a89920:** `remote/fh-lib.sh` (`FH_STAGED`,
  `FH_SPARE`, `fh_cands`, `fh_main`, `FH_MAX_JOBS=4`), `remote/fh-submit.sh` (a staged node only once
  `$F/nodes/<node>.ok` exists or for a job named `stage-*`; spare and fallback only as node 1 or 2; `auto`
  takes an idle node, else the least queued; FreeMem pre-check only before our first job on a node),
  `remote/fh-run.sh` (`FH_STICK`: a repeat stays on its run's node). Stub test of the pick rules passed.
- **Staging:** `tt-project/t800/stage.sh` (detached as `t800-stage`, log and rc in
  `tt-project/state/runs/3070/`): per node one batched job (dense 6 s, seed 0 x 2 reps, tree t764tip,
  `--repeat 3`), pass = RUN_RC=0, 2 rows, reference md5, node healthy in sinfo; then it writes
  `$F/nodes/<node>.ok`. State: `stage-<node>.run` and `stage-<node>.verdict` here. a09u08 only after a09u02
  passed. First job on a09u02 (240694) found the node's page cache cold: the transformer's cache load ran
  over 208 s (30 s on a warm node).
- **Receipt job for a07u08:** run `t800-b08-1127T123851` (`b08.run`), job 240708, the same batch as run 1,
  queued 04:39 PST behind 3 jobs. JOBS.md has no rc 0 batched job on a07u08 after 240095 (all rc 75 or failed).

## Results since 04:45 PST

- **Stage job 240694 on bh-glx-120-a09u02 ended exit 124 (04:34-04:43 PST), not a node fault.** The node's page
  cache was cold: the transformer's weights were read in 262 s (30 s for the whole model on a warm node), the
  text encoder's were still being read after 200 s when pytest's timeout (483 s) fired. First error line:
  `[h3-batch] pytest rc=124 aiclk=32x1350`. The node was healthy: 33 entries in `/dev/tenstorrent`, 493 G
  available, idle afterwards. The driver of that time wrote a FAIL verdict and a `.bad` line: both removed
  (04:50 PST); the old run name is in `stage-bh-glx-120-a09u02.run1`.
- **Cold-start step (coordinator 04:48 PST):** `tt-project/exabox/jobs/warm-node.sh`, no device use: reads the
  converted weights (108 G) and every tree's kernel cache into the node's page cache; exit 75 = out of time,
  the repeat goes on. `stage.sh` now runs it first (`warm-<node>.run`), then the stage job once
  (`stage-<node>.run`). Driver `t800-stage4` (log and rc in `tt-project/state/runs/3070/`), started 04:53 PST;
  warm job 240759 on a09u02 started 04:53:48 PST.
- **Moves (coordinator 04:42 PST):** `tt-project/exabox/submit.sh move [--dry] [--by WHO] <jobid>...`
  (`remote/fh-move.sh`): re-points a pending job with `scontrol update JobId=<id> ReqNodeList=<node>` when a
  cleared node of ours has fewer of our jobs than are ahead of it; logs a `move` line in `alloc.log`, which
  `jobs_md.py` shows in JOBS.md. `stage.sh` calls it for the ids in `move.list` (240684 240695 240683) after
  each node passes; output in `moves.log`. A no-op `scontrol update` on our own pending job 240708 was accepted.
- **Run 2 passed:** job 240666 (04:41-04:46 PST) rc 0 after 294 s, started with the per-key cache (2459 M), load
  26.1 s, first generation 201.3 s, 2 cells 10.575 s / 1158 ms and 10.628 s / 1164 ms, md5 = reference. In EXABOX.md.
- The device lint refused warm-node.sh for naming the weight folder on NFS; it now takes the folders from
  `fh-h3-env.sh` like the full-model jobs (note `missing-entry` filed).

## Results since 05:00 PST

- **o124 receipt filed 05:16 PST:** bh-glx-120-a07u02 = job 240600 (above); bh-glx-120-a07u08 = job 240708 (run
  `t800-b08-1127T123851`, 05:01-05:08 PST): rc 0 after 411 s, 6 of 6 cells, model load 31.9 s (4 HIT / 0 MISS),
  kernel cache 3206 M reused, first generation 249.4 s, cells 10.475/1144, 10.504/1150, 10.518/1153, 10.491/1154,
  10.535/1157, 10.535 s / 1158 ms per step; median 1153.5 ms/step, 10.511 s; md5 = reference. Data:
  `/home/smarton/fasth3/data/exabox/t800-b08-1127T123851/`.
- **bh-glx-120-a09u02 is out** (coordinator 04:57 PST): HugePages_Free 0 of 1412 (jobs 240694, 240759, 240766).
  Cold-start job 240759 ended rc 0 in 210 s; stage job 240766 was cancelled by us about 50 s in (submitted
  before the steer arrived). Ledger #6409. Nothing changed on the node.
- **Wrapper, commit 423350984af4:** `submit.sh` and `remote/fh-submit.sh` take a device `--time` of 1..30, never
  20, default 10; `FH_DEADLINE` follows the real limit (`fh-job.sbatch`); for a job over 10 min `submit.sh`
  calls the harness lint over ssh with `LINT_CAP=1800` (device-lint.sh does not carry it: `missing-entry` note
  filed; checked: 900 s rc 0, 1800 s rc 0, 1860 s refused). Repeat after exit 75 = 30 min behind
  `$F/long-repeat.on` or a run's own `long-repeat.on` (`fh-run.sh` calls `fh-submit.sh` fresh per repeat, so
  running chains gain at their next repeat). Staged rule: `stage-check*` always, `stage*` needs `nodes/<node>.fit`
  (`jobs/node-check.sh`), anything else needs `.ok`. `FH_STAGED="bh-glx-120-a09u08 bh-glx-120-a06u08
  bh-glx-120-a09u02"`, no spare. Progress check in `jobs/h3-batch.sh`: kernel cache size read before the job for
  real; exit 75 only with a finished cell or with kernel growth over 50 M at the deadline (stub-tested).
- **bh-glx-120-a09u08 is out:** pre-check run `stage-check-a09u08-1127T131343`, job 240834 (05:13 PST), exit 32
  from `fh-job.sbatch` before the check script: `only 4 G of host memory available (need 64 G)` (Mem 566 total,
  554 used with the node idle), HugePages_Free 0 of 1412. Verdict SKIP; ledger entry made.
- **bh-glx-120-a06u08 (node 3):** pre-check job 240835 passed at 05:14 PST (`NODE_CHECK=fit`, 5648 MiB of
  hugepages free, 33 chip entries). Driver `t800-stage5` (log and rc in `tt-project/state/runs/3070/`) then
  started the cold-start run `stage-warm-a06u08-1127T131459` (`--time 2 --repeat 6 --with long-repeat.on`: its
  first job is cut and exits 75, the repeat must show `min=30` in `alloc.log`: the live test of the repeat
  lengthening), then the stage run (`--time 15`: the live test of a job over 10 min). On PASS it writes
  `nodes/bh-glx-120-a06u08.ok`, creates `$F/long-repeat.on` if the 30 min repeat was seen (ledger entry, off
  switch `ssh exabox-login rm /data/smarton/fasth3/long-repeat.on`), and moves our pending jobs, oldest first
  (`moves.log`).
- **Runs that still repeat at 10 min:** every run, until `$F/long-repeat.on` exists (the driver creates it only
  after the a06u08 test). If a06u08 fails or is skipped, test the 30 min repeat on a job of our own on
  a07u02/a07u08 before switching it on.
- No fourth-node candidate: the idle bh_wan_machines nodes at 05:03 PST were a06u02 (held for others), a06u08,
  a09u02 and a09u08 (both out), b05u08 (b-row, the trays project's).
- Old files here, no longer used: `probe2.sh`, `finish2.sh`, `move.list`, the `*a09u02*` state files.

## Results since 05:27 PST (driver `t800-stage5` ended rc 0)

- **bh-glx-120-a06u08 is node 3, in `auto` since 05:27 PST** (`stage-bh-glx-120-a06u08.verdict`: PASS). Cold-start:
  job 240838 (`--time 2`) cut after 59 s, exit 75; its repeat 240873 was submitted with `min=30` and read the
  108 G in 214 s: the live test of the repeat lengthening. Stage job 240881 (`minutes=15`: the live test of a
  job over 10 min): rc 0 after 364 s, transformer cache load 12 s, 2 cells 10.573 s / 1150 ms and 10.548 s /
  1151 ms per step, md5 = reference, node idle afterwards. Data:
  `/home/smarton/fasth3/data/exabox/stage-a06u08-1127T132021/`.
- **`/data/smarton/fasth3/long-repeat.on` exists since 05:27 PST:** every FastH3 run's repeat after exit 75 now
  gets 30 min. Off: `ssh exabox-login rm /data/smarton/fasth3/long-repeat.on`.
- **Moves (`moves.log`):** job 240877 (t767-batch) moved bh-glx-120-a07u02 -> bh-glx-120-a06u08 (accepted by
  `scontrol update`); 240886 (t789-b243) stayed (no shorter wait elsewhere). Owner task told by `ttp note`.
- The driver's two ledger calls were refused (`ttp: give an end`): `stage.sh` now passes `--expires 7d`, and both
  entries were made by hand in run 3092.
- **06:04 PST: the route to exabox stalled** (`ssh exabox-login`: `Connection timed out during banner exchange`
  on the local forward 127.0.0.1:22788, three tries until 06:09 PST; the forward is not a process of ours).
  `finish3.sh` got the file listing and `alloc.log` lines (`final.txt`) but no squeue or sinfo, and
  `submit.sh jobs` (JOBS.md) could not run: the next submit of any task rewrites it with the move line.

## Results since 06:10 PST (run 3092, exabox-login not answering)

Corrected by #818: the tunnel was fine. The login node refused new ssh connections ("Exceeded MaxStartups", user msg
#1120). All exabox ssh now goes over one shared connection (`fasth3-exabox-conn`; cause of an outage: its `diagnose`).

- **Job 240877 (task 767) died rc=5 after 8 s on bh-glx-120-a06u08** right after my move (JOBS.md, coordinator
  06:15 PST). Cause from local records: `tt-project/t767/exa767.sh` line 28 stops when `/` is over 88%, and the
  node's `/` was at 91% in pre-check job 240835 (`stage-check-a06u08-1127T131404/node-bh-glx-120-a06u08.txt`).
  Tree, run folder, weights and kernel cache are on `/data`, the same on every node: nothing was missing. The
  job's own log line is not read yet (exabox-login not answering). Task 767 told by `ttp note` at 06:25 PST.
- **Fix, stub-tested, not yet on exabox:** `fh_root_unfit` in `remote/fh-lib.sh` (used by `usable()` in
  `fh-submit.sh` and by `fh-move.sh`): a job script with its own root-disk limit is kept off a node whose last
  recorded `root_pct=` is over it; `fh-job.sbatch` records `root_pct=` with every job. No record: no refusal.
- **ssh stall:** `SSHO` in `submit.sh` (ConnectTimeout 15, ServerAlive 15 x 3) for every ssh and rsync, `up()`
  under `timeout 30`. While exabox-login did not answer, `submit.sh status <run>` ended rc 255 after 16 s.
- Ledger: #6415 (`nodes/bh-glx-120-a06u08.ok`), #6416 (`long-repeat.on`), both made by hand in this run.

## Follow-ups for the final hand-off

- Make `--share-build` and `FH_SHARE_KERNELS=auto` the default (run 2 passed); first one check that a
  second tree with the same build key reuses the `jit/key-<key>.<node>` cache on that node.
- One immutable build per build key that every tree of that key runs from (no copy at all).
- Whether an open task needs a checkpoint other than 10Eros-Max in the weight cache (t790's job 240189 ended
  rc=3 after 9 s on a07u08: not read here).
- The chip clocks fall under load on exabox (see above): read blx04's clocks under the same load and the
  boards' telemetry (temperature, power) during a timed clip.
- Remove `tt-project/worktrees/t800a` and the exabox tree t800a (ledger #6401) when the test is over.

## Next step (the wake)

The wait is on the exabox tunnel (`timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=8 exabox-login true`). When it
answers, `tt-project/t800/tunnel-back.sh` runs without a model (the hand-off's `on_pass_cmd`): it reads job
240877's log into `diag240877.txt`, syncs the toolkit, records bh-glx-120-a06u08's `root_pct=91`, reads the queue
and our jobs on that node since the move, rewrites JOBS.md, commits and writes the hand-off from
`result-base.json` with `mkresult800.py` (done when the log shows `[t767] / at NN%` and no other FastH3 job
failed on that node; needs_review otherwise). If it exits 1, a worker reads its output, runs it again with
`TTP_RESULT=$TTP_RUN_DIR/result.json`, and judges `diag240877.txt` itself.

## Timing section of job 240095, second timed generation (verbatim, log prefix trimmed)

```
09:15:09.641 t764 timed gen arm=dense rep=1
09:15:09.641 t2va 1344x768, 158 frames (6.58 s), 47 latent frames, 263 audio latents, 9 steps, anchors=()
09:15:09.641 encoding 33 presentation tokens on device
09:15:09.871 packed sequence 47935 -> bucket 48896, 6112 rows/device, 0 condition rows
09:15:19.162 denoise breakdown: preamble 0.1s (rope 0.0s) | first step 1.1s | steady 8.0s over 7 steps (1149 ms/step)
09:15:20.116     readback per wave: min 3 / median 5 / max 5 ms  [5 5 5 4 5 5 5 5 3]  on (1, 3, 28, 768, 1344) DataType.FLOAT32
09:15:20.116     device (dispatch) per wave: min 3 / median 4 / max 5 ms  [3 3 4 4 4 4 5 4 3]
09:15:20.116 VAE decode profile: 0.88 s over 8 waves / 252 units (32 devices, 31.5 units/wave)
09:15:20.116     device (dispatch)   0.42 s  (47.9 %)      53 ms/wave
09:15:20.116     readback            0.04 s  ( 4.8 %)       5 ms/wave
09:15:20.116     readback_join       0.31 s  (35.4 %)
09:15:20.116     stitch              0.00 s  ( 0.0 %)
09:15:20.116     unpatchify          0.00 s  ( 0.0 %)
09:15:20.116     tiling              0.00 s  ( 0.2 %)
09:15:20.116     upload              0.02 s  ( 2.2 %)
09:15:20.116     host_prep           0.02 s  ( 2.5 %)
09:15:20.117     blend               0.06 s  ( 6.4 %)
09:15:20.117     residual            0.00 s  ( 0.5 %)
09:15:20.117     readback volume 0.39 GB
09:15:20.117 program cache misses: {'encoder': 0, 'denoising': 0, 'audio': 0, 'vae': 0}
09:15:20.126 t764 gen wall arm=dense rep=1 10.485 s
09:15:21.208 Saved: /data/smarton/fasth3/runs/smoke6s-1127T083132/mp4/dense_f158_s0.mp4 (158f @ 24fps, yuv420p fast path)
```
