# t800: exabox weight caches, the first 6 s clip, the batched-job recipe

State at 04:57 PST 2026-11-27 (exabox clocks and this host's `date` are UTC = PST + 8 h). Run 3070.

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
- Decided: the device job cap stays 10 min (coordinator, 03:30 PST 11-27). No CPU-only partition on exabox, so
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

## Follow-ups for the final hand-off

- Make `--share-build` and `FH_SHARE_KERNELS=auto` the default once run 2 has passed; then one check that a
  second tree with the same build key reuses the `jit/key-<key>.<node>` cache on that node.
- One immutable build per build key that every tree of that key runs from (no copy at all).
- Whether an open task needs a checkpoint other than 10Eros-Max in the weight cache (t790's job 240189 ended
  rc=3 after 9 s on a07u08: not read here).
- The chip clocks fall under load on exabox (see above): read blx04's clocks under the same load and the
  boards' telemetry (temperature, power) during a timed clip.
- Remove `tt-project/worktrees/t800a` and the exabox tree t800a (ledger #6401) when the test is over.

## Next step (the wake)

1. `tt-project/t800/finish2.sh > tt-project/t800/final.txt 2>&1` (probe: `probe2.sh`), read `final.txt`.
2. Stage verdicts (`stage-*.verdict`): PASS = `.ok` written, ledger entry made, moves in `moves.log`. FAIL: quote
   the job's last 20 log lines and first error line; a node reason = stop using that node (JOBS.md, hand-off).
3. o124 receipt: job 240600 (a07u02) and job 240708 (a07u08, run in `b08.run`) once rc 0 with caches reused;
   else job 240095 with its caveat. `ttp obligation receipt o124 "<evidence>"`; the same for o93.
4. EXABOX.md: the node table lines marked STAGE3 and STAGE4, the cold-start numbers under "What is warm".
   Commit with tp-commit.
5. Clean up: `git worktree remove tt-project/worktrees/t800a`; `squeue -u smarton` shows nothing of t800;
   `tp-commit --check` lists none of ours; `done` hand-off with the conclusion paragraph and the timing section.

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
