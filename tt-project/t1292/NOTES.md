# Task 1292 notes (one file; newest state first)

## Final state at 22:05 PST 12-03 (run 4703, hand-off 'done')

- Both jobs ended with exit 0: job A = blx04 job 574 (20:33 to 20:57 PST), job B = blx04 job 582 (21:03 to 21:53 PST; the
  task-1290 gate refused 5 submits before it). 2 of 2 jobs used, 5.4 of 20 box-minutes. No further device job.
- Part A (out/cmp/stages.txt, VERDICT-A): PASS. ltx-rt 51a4e808fa4c set like main with MINIMAX_H3_AGMM_MODE unset is
  bit-equal to main's job 563 at forward 1 (relative L2 0.00000, PCC 1.000000; job 562 with balanced pins: 0.01083 /
  0.999941), at forwards 2 to 4 and after the decode (same sha256 of the latents and of the lossless clip; clip mean
  luma 80.2 on both, job 562 read 79.7). The balanced pins were what parted the two. Text embeddings saved on job A's
  side only (main's and job 562's saves raised): no partner to compare.
- Part B (TABLE-BRACKET.txt, the `bracket:` line): by RULE-BRACKET.txt SLIDE at seed 44: 124 frames 110.2, 141 frames
  88.9, 158 frames 78.7. Seed 45, numbers only: 124 frames 91.6, 141 frames 117.4, 158 frames 79.5 (not ordered by
  length; its three clips ran 2nd to 4th of one load).
- Added after the result (not part of the rule): `hi1292.py` (highlights and colour of the same five frames,
  out/cmp/hi1292.json) and `STEP4.txt` (the step-4 text the table takes in). The 158-frame clips have lower highlights
  (95th-percentile luma 158 to 171 against 187 to 194) and less colour (9.9 to 11.6 against 14.8 to 18.3); the two low
  clips at 124 and 141 frames keep both. A model looked at the contact sheets; no person did.
- Step 4: slide branch, so this read cannot tell the adapter past its workflow's length from our device path. Candidate
  on the default path: none (see the pre-read below). A CPU reference with the authors' code at 124 and 158 frames
  would tell them apart; none is on record, and this task files no device follow-up (its stop condition).
- To regenerate the table and page: `tt-project/harness/bin/fasth3-cpu bash tt-project/t1292/post1292.sh`.

## State at 20:40 PST 12-03 (run 4687, hand-off 'waiting')

- The chain runs detached: `ttp detach chain1292 --idle-ok "waits on the blx04 broker"`, pid 3574715, log
  `tt-project/state/runs/4687/chain1292.log`, rc file `tt-project/state/runs/4687/chain1292.rc`. The wait is
  `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4687/chain1292.rc`.
- Task 1290's `S2:` note came at 20:33:01 PST (its job 570 ended at 20:32 PST, exit 0) and the gate opened. Job A was
  submitted at 20:33:23 PST as blx04 job 574 (the `LINE:` note went out with it). At 20:37 PST it was first in line
  behind another project's job 573 (quad, preemptable, 25 min limit). 1 of 2 jobs submitted, none started yet.
- Job B: the chain checks the gate again before it submits. Nothing of ours pulls, cancels or preempts a job.

## Step 4 pre-read (done while job A waited; about 10 of the 20 minutes used)

Trees: ltx-rt `/home/smarton/fasth3/data/t1275/tree-51a4e808fa4c`, main `/home/smarton/fasth3/data/t1257/tree-main-ef845e9eb28a`;
files under `models/tt_dit/models/transformers/minimax_h3/` and `models/tt_dit/pipelines/minimax_h3/`.

- `length_classes.py:22` in both trees: `LENGTH_CLASSES = (LengthClass("short", 6144), LengthClass("long", None))`,
  chosen by rows per device. 1344x768: 124 frames = 4914 rows, 141 = 5544, 158 = 6174. So the bound 6144 lies between
  141 and 158 frames: the only row-keyed switch found so far that could make a step there.
- Where the class is used: (1) `agmm_config.py` `agmm_kwargs` (ltx-rt :292, main :252) picks a matmul pin by class, only
  when the mode has pins (balanced); with no pins the block size comes from `AGMM_BLOCK_SIZES` by (K, N, rows per core).
  (2) `attention_minimax_h3.py` (ltx-rt :286-301 and :953-956, main :259-273 and :812-815): the ring attention's chunk
  sizes by class, only when dynamic length is on; with it off `_sdpa_program_config` (ltx-rt :476) uses the measured
  chunk sizes of the served lengths or the generic (256, 512), the same for 4914, 5544 and 6174 rows.
- Is the class used on the clips at hand? Dynamic length: the (4, 8) preset says True in both trees
  (`pipeline_minimax_h3.py` ltx-rt :549, main :467), but it yields when the caller passes `bucket_denoise`, `trace_denoise`
  or `bucket_ladder` (ltx-rt :336-337, main :269-270). Main's driver (drive_main1288.py:139) and the 'set like main' arm
  (drive_t1292.py:343) pass `bucket_denoise=False`, and jobs 561 and 477 set `MINIMAX_H3_DYNAMIC_LENGTH=0`: dynamic
  length is off on every clip (the records of jobs 562, 561 and 477 say `dynamic_length: False`; main's record has no
  such field). So the attention's class chunks apply to none of them. The matmul class pins applied only to job 562
  (balanced mode); main takes no pins and ltx-rt's default mode (accurate) takes none either.
- So far: on ltx-rt's default path (job B's clips) nothing read keys on the 6144 bound. If (B) is a step between 141 and
  158 frames, name `length_classes.py:22` as the candidate with exactly this limit, and say what is not read yet: the
  VAE decode's chunking by frame count, the Sol attention path (`H3_SOL_ATTN=1` on jobs 561 and 477), the persistent
  all-gather buffer rows (`ag_row_capacity`) and the AdaLN table rows.
- These are blocking and chunk choices (they change the order of sums), not an obvious cause of a 30-level fall.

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
