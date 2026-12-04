# Task 1292 notes (one file; newest state first)

## State at 20:35 PST 12-03 (run 4687)

- 0 of 2 blx04 jobs submitted, 0 box-minutes used. Everything on the CPU side is ready and dry-tested.
- The coordinator's update of 20:15 PST: task 1290 (the residency fix) has the device first. A job of ours is submitted
  only when `gate1290.sh` exits 0: task 1290 has a note starting `S2:` or is done, and no job of task 1290 is queued or
  running on the broker. `blx04-submit.sh` calls the gate before every submit and exits 75 while it is closed.
- The chain `chain1292.sh` (launched with `ttp detach chain1292 --idle-ok ...`) waits on that gate by itself (a refused
  submit is retried a minute later, 12 h at most), then submits job A, then job B, each once, each with a `LINE:` note,
  then runs `post1292.sh` on the CPU. It writes `chain1292.results` (one line per event), `chain1292.state`,
  `chain1292.ran` (ids of the jobs that started), `chain1292.log` and, at its end, `chain1292.done` (0 or a fail code).

## The two jobs

- A (`run1292.sh <ltx-rt> pin 570 fp-d`): job 562's request of task 1288 (ltx-rt 51a4e808fa4c set like main, 1344x768 x
  158, seed 44, stage saves) with `MINIMAX_H3_AGMM_MODE` unset, so the tree's default matmul pins apply. The driver's
  text-embedding save is fixed (`pm.local_device_to_torch` on the device tensor). Output:
  `/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44.{yuv,json}` and its stage files.
- B (`run1292.sh <ltx-rt> brk 570 bm-d bl-e,ap-e,bm-e`): ltx-rt at its own defaults on job 561's load line; 1344x768 x
  141 frames at seed 44, then, while time is left, seed 45 at 158, 124 and 141 frames. Output:
  `/home/smarton/fasth3/data/t1292/out/brk/brk-*.{yuv,json}`.
- Only one length the pipeline accepts lies between 124 and 158 frames: 141 (frames are 17n + 5; 42 latent frames).
  The spec asked for two lengths near 40 and 44 latent frames; there is one. Said in RULE-BRACKET.txt and the table.
- During a job the driver is copied into the read-only tree's tests folder (`drive_t1292_<label>_job.py`) and removed
  by the script's exit trap; the kernel cache `/home/smarton/fasth3/data/t1275/jit` may gain kernels, as in task 1288.

## How to read the result (the next run)

1. `chain1292.done` (0 = both clips kept; 1 job A's clip missing; 2 job B's 141-frame clip missing; 5 / 6 job A / B did
   not start; 12 no job id; 13 an input check failed; 99 a device fault) and `chain1292.results`.
2. A failed job: the last 20 lines and the first error line of `/var/log/tt-device-broker/*_<id>.log`.
3. Part A: `/home/smarton/fasth3/data/t1292/out/cmp/stages.txt`: the `VERDICT-A` line (forward 1's relative L2 and PCC
   beside 0.01083 / 0.999941; pass at 0.0078 or less), the later forwards, the clip level beside 79.7 and 80.2, and the
   line on the text embeddings. Main's job 563 and job 562 saved no text embeddings (their save raised), so job A's
   save has no partner: a limit.
4. Part B: `/home/smarton/fasth3/private/lx-ref-dark/bracket/TABLE-BRACKET.txt`, the `bracket:` line (step or slide by
   RULE-BRACKET.txt (B)) and each clip's level line.
5. Step 4: if a step, a code read of at most 20 minutes in both trees for what keys on the row or frame count; write it
   into `tt-project/t1292/STEP4.txt` (the table takes its lines) and rerun
   `tt-project/harness/bin/fasth3-cpu bash tt-project/t1292/post1292.sh`. A first candidate to check:
   `length_classes.py:22` (`LENGTH_CLASSES`, 6144 rows per device: 124 frames 4914, 141 frames 5544, 158 frames 6174),
   and whether it applies with dynamic length off and in main's tree. If a slide: say this read cannot tell the adapter
   past its workflow's length from our device path.
6. Look at the contact sheets in the result folder (a model's read; no person watched), then the hand-off with the
   BR- lines and `ttp obligation receipt o413`.

## Kept from the dry tests (no device)

- `cmp1292.py` with job 562 in job A's place gives 0.01083 / 0.999941 at forward 1 and the MISS line: the compare works.
- `post1292.py` over the two end clips measures 110.2 (124 frames, job 561) and 78.7 (158 frames, job 477) again.
- No time figure goes into the hand-off: `out/boxtime.txt` is read only for the box-minutes count against the cap.
