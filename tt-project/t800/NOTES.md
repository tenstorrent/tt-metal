# t800: exabox weight caches, the first 6 s clip, the batched-job recipe

State at 03:50 PST 2026-11-27 (exabox clocks and this host's `date` are UTC = PST + 8 h). Run 3034.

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
  op itself is 9.7% slower (13.35 against 12.17 ms per call) with the clocks at 1350 MHz all job, so the gap is
  on the device side and the logs do not show its cause.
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

## Running

- Run 1: `t800-batch-1127T112650`, job 240600 on bh-glx-120-a07u02 (queued 03:27 PST), tree t764tip with weights
  and kernels cached: dense 6 s, seeds 0,1,2 x 2 reps, `--repeat 2`. Pass: `RUN_RC=0`, 6 rows, the seed 0 clip's
  md5 is a38d0b828c08289b1323836d82cedb4c.
- Run 2: `tt-project/t800/run2.sh` (detached as `t800-run2`, log and rc in `tt-project/state/runs/3034/`) waits
  for the exabox lock, then submits the new tree t800a (`tt-project/worktrees/t800a`, f5a3c0431f34, build key
  bb82109aee38) with `--share-build --env FH_SHARE_KERNELS=1`, dense seed 0 x 2 reps, `--repeat 2`. The run name
  goes to `tt-project/t800/run2.run` (or `FAILED: why`). Pass: no build job, job 1 compiles into
  `jit/key-bb82109aee38.<node>` (exit 75), job 2 starts with that cache and ends rc 0 with the same md5.
  The first submit (03:27 PST) was cut by a local timeout; the login node finished that tree sync by itself and
  left the empty folder `/data/smarton/fasth3/runs/t800-share-1127T112716` (run2.sh removes it).

- 03:42 PST: run 2 is `t800-share-1127T114049`, job 240620 on bh-glx-120-a07u02. Build by copy worked: "t800a now
  runs the build of t764tip (build key bb82109aee38, copied in 48 s): no build job". Both runs wait in a07u02's
  queue (4 pending, 1 running at 03:42 PST). Likely end: run 1 about 04:10 PST, run 2 about 05:25 PST (its
  first job compiles the kernels and exits 75, the repeat queues again); at the latest about 06:30 PST.

## Follow-ups for the final hand-off

- Make `--share-build` and `FH_SHARE_KERNELS=auto` the default once run 2 has passed; then one check that a
  second tree with the same build key reuses the `jit/key-<key>.<node>` cache on that node.
- One immutable build per build key that every tree of that key runs from (no copy at all).
- Whether an open task needs a checkpoint other than 10Eros-Max in the weight cache (t790's job 240189 ended
  rc=3 after 9 s on a07u08: not read here).
- Exabox is 9% slower per step than blx04 with the clocks at 1350 MHz: cause not in the logs.
- Remove `tt-project/worktrees/t800a` and the exabox tree t800a (ledger #6401) when the test is over.

## Next step (the wake)

1. `tt-project/t800/probe.sh` passed: run `tt-project/t800/finish.sh` (fetches both runs, prints the rows
   reconciled, the md5s and the cache lines).
2. Judge: run 1 rc 0 with 6 rows = the first batched job on a07u02 that ended rc 0 with weights and kernel
   cache reused (on a07u08 it is job 240095: one load, two timed generations, rc 0; look in JOBS.md for a later
   one of another task too). Put the per-step and whole-clip numbers and the measured first generation with a
   warm kernel cache into the `t800-batch` block of EXABOX.md and correct "Sizing a batch" if they differ.
3. Run 2 passed: say so in EXABOX.md (both options stay opt-in; making them the default is a follow-up). Failed:
   quote the job's last 20 log lines and first error line, keep the options opt-in and marked untested.
4. Clean up: `git worktree remove tt-project/worktrees/t800a`; on exabox the tree t800a may stay (ledger).
   `squeue -u smarton` shows nothing of t800; `tp-commit --check` lists none of ours; ledger entries; receipts
   for o93 and o124; `done` hand-off with the conclusion paragraph and the timing section below.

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
