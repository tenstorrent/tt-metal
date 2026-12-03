# Task #1239 notes (Sulphur 3 at 50 steps: the tip's seven-off against job 142 and tt-metal main)

FINAL checkpoint 11:35 PST 12-03 (run 4579): the task is finished; nothing is left to do at a wake.
- Jobs: 3 of 3 used (463 driver bug, fixed in 3446512ad33b; 469 arm M, no clip; 476 arm A, clip kept). No job of this
  task is queued or running on blx04; `go1239` ended 10:31 PST (go1239.done).
- Arm A (blx04 job 476: tip b6a77fd244e6, seven-off + H3_VAE_ENCODER_BF16=1, same start noise) is job 142's render
  bit for bit: latent hash f2e63b265b9bcc0c, frames crc32 ad7bac0f, audio hash d9e2826b3e13326d, the mp4 has the same
  sha256 (4d738a052f6a7de4...). Measured row = d142's row; band B1 to B4 hold; verdict 'cause, reproduced'.
- So commit 07d96d4d2f21 (float32 start-frame VAE encode) is the whole difference between job 142 and the tip's job
  331. The weekly merge 0a817e50a13a and every other commit between the two trees change nothing in this render.
  The commit is a deliberate accuracy change (start-picture latent closer to the authors' float32 CPU encode), not a
  fault: no code fix is proposed. A tip seven-off render can serve as the full-steps baseline as it is.
- Against main (job 163): the tip (26.24 dB before the cut) is no farther than job 142 (25.81 dB); same cut frame
  114, same sign text, same look on the sheets. Job 331's leaves figure (0.209 against the 0.20 line) is one content
  event at frames 32 to 53 (a hand enters the window's corner), not flicker; 0.131 with the corner left out.
- Arm M (the tip set like main) has no clip: job 469 built the Sulphur 3 leaf (load 258.1 s) and the driver's guard
  refused a clip it could not finish inside 600 s (exit 7). 'The tip set like main is main bit for bit' is unmeasured
  on Sulphur 3 at 50 steps (on record only for base H3 with HyperFlow, task 1200, blx04 job 422). A rerun needs two
  jobs (one builds the leaf, one renders) under a new task.
- Clean-up: the 39 G transformer leaf was deleted 11:21 PST (/home free 433 G -> 471 G); the data folder (5.2 G) at
  11:29 PST; ledger 7193 closed, 7194 (result files, ends 12-10) stays. `reserve-armA.ran` deleted.
- For order 2867 (the two-pass upscaler, another task's): nothing of this task holds blx04; no job was queued,
  stopped or changed for it.
- Results: `/home/smarton/fasth3/private/sulphur3/tip-vs-main/` TABLE-TVM.txt (rows main, d142, d331, A),
  TABLE-TVM.notes.txt, pairs/main-vs-A.mp4, main-vs-d142.mp4, main-vs-d331.mp4, look/, windows/, clips/, records/.
  To rebuild the table from the kept measures: `stop1239.table(...)` over measure/tvm.json (python -I, any empty
  working directory, through harness/bin/fasth3-cpu).

Checkpoint 08:22 PST 12-03 (run 4522). Read this first at a wake; do not redo steps 0 to 2.

Checkpoint 09:20 PST 12-03 (run 4551): nothing redone. Record step for task #1187 re-checked (git patch-id of
d97529680f5c and 51a4e808fa4c equal, 6c3c26de748f; superseded since 07:28 PST). No Sulphur 3 transformer leaf that
matches arm A exists under `/home/smarton/fasth3/data` (only ErosMax and Mystic leaves, and task #1200's Sulphur 3 +
HyperFlow leaf built by tt-metal main), so the first job still rebuilds it. `go1239` unchanged, try 50 at 09:17 PST:
/home 348 GiB free against 372 GiB (368 at 08:24, 356 at 08:56 PST). 0 of 3 jobs used. Coordinator (08:28 PST digest):
keep the chain retrying, change no line and no gate; hand off the K, S, A, P, C, X lines as soon as arm A's read is in.
The retry_when is now `bash tt-project/t1239/probe1239a.sh` (passes once `c1239a.done` exists, or go1239 ended); arm M
may still be running at that wake: hand off arm A's read first, wait on `probe1239.sh go1239` for arm M.

Checkpoint 10:25 PST 12-03 (run 4560): woken by the spec's new update (urgent order of message id 2848): no new
blx04 job of this task until `/home/smarton/fasth3/private/urgent-2848-submitted` exists or 11:45 PST 12-03. Done: the
hold is a line in `blx04-submit.sh` (exit 75, like a busy box; epoch 1796327100), so arm A's chain `c1239a2` keeps
retrying behind it and submits by itself afterwards; nothing was stopped or relaunched; acked by note. Job 469 (arm M)
stays in line (3rd at 10:17 PST, behind jobs 467 and 468); nothing has rendered yet; /home 365 GiB free. 1 of 3 jobs
used (463). The #1187 record step is done (superseded by 51a4e808fa4c). Probe unchanged: `probe1239b.sh`.

## Where things are
- Output folder: `/home/smarton/fasth3/private/sulphur3/tip-vs-main/` (RULE-TVM.txt, never rewrite it;
  TABLE-TVM.txt, TABLE-TVM.notes.txt, INPUTS-TVM.txt, look/, measure/, windows/, pairs/; clips/ comes with the arms).
- Data folder: `/home/smarton/fasth3/data/t1239/` was removed at 11:29 PST 12-03 (ledger entry 7193 closed). The
  jobs' small records are in the output folder's `records/` (s3.de/ job 476, s3.lm/ job 469, the three broker logs,
  cases.json, the start picture, work/).
- Scripts here: stop1239.py (measures: `stop1239.py numbers look pairs`), event1239.py, run1239.sh (job script),
  drive_t1239.py (pytest driver), post1239.py (export), blx04-submit.sh (submit, with the disk gate),
  chain1239.sh (one arm), go1239.sh (arm A, then arm M), probe1239.sh (retry_when).

## Done (steps 0 to 2, from existing clips and records; no device job)
- Stop check by the number: job 331 (the tip's seven-off) is outside the band on B2 only (leaves 0.209 against 0.20 and
  main's 0.12 + 0.05); cut at 114 like main, sign text 0.131 like main, 26.24 dB to main (job 142: 25.81 dB).
- By the look: the leaves gap is one event at frames 32 to 53 (the raised hand enters the window's corner). Content
  that moves, not flicker. With that corner left out: main 0.115, job 142 0.112, job 331 0.131.
- Inputs compare, job 142 against job 331: only the tree differs. S1 = 07d96d4d2f21 (float32 start-frame encode),
  S2 = the compiled code of the weekly merge of main (no off switch).
- Inputs compare, seven-off against main (S3): both seven-off jobs ran MINIMAX_H3_DYNAMIC_LENGTH=0, accurate, HiFi4;
  main's job 163 ran dynamic length, balanced, HiFi2, bfloat16 start-frame encode. Seven-off is not main's
  configuration. Task #1200's records (base H3 + HyperFlow): the tip set like main is main bit for bit (job 422).

## Device jobs so far (3 allowed in all; checkpoint of run 4558, 09:58 PST 12-03)
- Job 463 (arm A, chain `c1239a`, queued 09:26 PST, ran 09:40 PST): FAILED in 17.7 s, exit 6. Cause: my driver bug.
  The mesh parametrize decorator sat on the helper `_encoder_leaves()` instead of on the test, so the test ran as
  `test_t1187[blackhole]` on a 1x32 mesh: `ValueError: no MiniMax-H3 preset for mesh shape (1, 32) on Blackhole`.
  Nothing rendered, no leaf built. Fixed in commit 3446512ad33b (decorator on `test_t1187`); the CPU collect-only check
  shows `test_t1187[NOTSET-4x8]`. Log: `/var/log/tt-device-broker/2026-12-03_172630_463.log`. Not a box fault.
- Job 469 (arm M, chain `c1239m` under the old step `go1239` of run 4522, pid 1197252): queued 09:42 PST, 3rd in line
  at 09:53 PST. It copies the fixed driver at its start, builds the shared Sulphur 3 transformer leaf (62-63 G) and can
  render its one clip in the same job (task #1187's job 330 did: load 223 s, clip about 187 s).
- Third job, arm A again: chain `c1239a2` (label s3.de, plan ex4s-10-f49-de-s44, at most 1 job), detached by run 4558:
  `ttp detach c1239a2 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1239/chain1239.sh c1239a2 s3.de ex4s-10-f49-de-s44 - 1`
  (pid 1321906; log and rc `tt-project/state/runs/4558/c1239a2.log`, `.rc`; chain files here `c1239a2.*`).
  At 09:53 PST its submit is refused by the disk gate (366 GiB free, 372 needed while the leaf is not built); it
  retries every minute, 360 times. It passes once job 469 has built the leaf or the room is back. No gate was changed.
- `reserve-armA.ran` (one line, no job id): makes the task's count 3 once job 469 ends, so the old arm M chain
  (started with 2 jobs) cannot take the third job from arm A. The old step `go1239` was left running: stopping it
  with `ttp detach --stop` would have cancelled job 469 and lost its place in line.
- Probe (retry_when): `bash tt-project/t1239/probe1239b.sh`: 0 once `c1239a2.done` exists, its step is gone, or at
  15:00 PST 12-03 (the order is due 18:00 PST: report what is in then). probe1239.sh and probe1239a.sh are the old ones.

## What each result means
- Arm A (seven-off + H3_VAE_ENCODER_BF16=1): the record's latent hash (out/s3.de/, results rows).
  = f2e63b265b9bcc0c (job 142's): S1 is the whole difference between jobs 142 and 331; the merge is cleared.
  = 87d34a190b5f5576 (job 331's): the switch changed nothing; S1 cleared if the log shows bfloat16 and the bf16 leaf.
  a third hash: S2 (or both) moved the render; judge by the band and the 38 dB line of RULE-TVM.txt.
- Arm M (the tip set like main): exported frames against main's clip
  (`/home/smarton/fasth3/private/sulphur3/clips/s3h-ex4s-10-f49-e-s44.mp4`). Equal, or 50 dB or more before the cut:
  the tip is main once set like main; the seven-off renders differ from main by their settings. Otherwise the band.
- An arm counts only if its log shows the start noise hashes (video 3cf73970d8b8d41b, audio 2661cf4b2d127018) and the
  switch applied (A: vae_encoder_dtype bfloat16 and the bfloat16 leaf; M: 'denoise path: dynamic length').

## Next step at the wake
None: the task is finished (see the FINAL checkpoint at the top). The steps below this line in older copies
of this file (probe, measures, leaf removal) are all done.
