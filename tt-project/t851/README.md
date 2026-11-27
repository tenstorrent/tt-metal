# t851: set-up before a stage's first forward and the VAE decode spread in H3 clips

2026-11-27, blx04. No device job ran (0 box-minutes): saved job logs, the served workers' own logs
and a host-only timing of the decode's clip assembly answered both. Times are PST.

## Conclusions

| cost | in our measurement jobs | in the served path | cause |
|---|---|---|---|
| 1. set-up before a stage's first forward | measurement-order effect: #808's jobs alternate arms whose step schedules do not fit the tables together, so every timed clip paid it (0.74-1.63 s per stage) | real, but only on the request after a switch of weights, task or step count: 55 of 506 requests, median 0.59 s (4 forwards) and 1.04 s (8 forwards); 0.0 s on repeats | rewrite of the resident AdaLN tables |
| 2. VAE decode spread | host-state effect in the numbers we reported, on top of a first-clips-of-a-process cost | real: 128 of 323 served decodes carry over 0.3 s of it, about 0.5 s per served request on average, median 1.21 s on a worker process's first request | page faults in the host-side clip assembly (`blend`); device time is constant |

Neither is a device cost and neither changes the output.

## Cost 1: the AdaLN table rewrite

Served tree `/home/smarton/tt-metal-ltx-rt` at 4901c7667a34, `models/tt_dit`:

- `pipelines/minimax_h3/pipeline_minimax_h3.py` `_denoise` (3376). The `preamble` timer covers lines
  3412-3573: arena and bucket checks, slot routing, RoPE rebuild on a new shape, upload of the
  condition rows, `transformer.prepare_static_sources` and a device sync, index uploads on a new
  shape, upload of the target video and audio rows.
- Between the end of that timer and the first forward's own timer: `_adaln_segment` (called at 3594,
  defined at 3290-3358). When the request's step schedule is not in the resident tables it calls
  `transformer.write_adaln_tables` (`models/transformers/minimax_h3/transformer_minimax_h3.py:768`),
  which rewrites the rows of every resident schedule, one step at a time over all 50 blocks and 6
  tables. No log line times it; it shows as the gap between `preamble` and the first forward.
- The tables hold 128 rows (`adaln_schedule_minimax_h3.py:52`, env `MINIMAX_H3_ADALN_PRECOMPUTE_ROWS`
  read at line 60; the service sets no override). A schedule takes steps x 9 rows (12 for ref2va).
  When a new schedule does not fit beside the resident ones, they are dropped and written again later.

Size: about 0.2 s + 0.011 s per row written. Job 804 (table-808.md): 54 rows 0.74-0.85 s, 72 rows
0.92-0.96 s, 90 rows 1.17-1.28 s, 99 rows 1.24-1.34 s, 126 rows 1.62-1.63 s; the same clip repeated,
no write: 0.11-0.16 s. #808's arms need 216 rows together against 128, so each timed clip found its
schedule gone. A single configuration served again and again pays nothing.

Served path (table-served.md, 637 requests of 131 worker processes, 11-24 to 11-27): 55 of the 506
requests that were not the first of their process wrote tables. 4 forwards: median 0.59 s (0.37-0.76,
n 45). 8 forwards: median 1.04 s (0.87-1.29, n 10 of 134). Typical trigger: `fl2va 8 forwards` then
`ref2va 4 forwards` (96 + 48 rows = 144 > 128).

Fix (follow-up, not landed here): write only the new schedule's rows and batch its steps into one
projection per block; keep the least recently used schedules instead of dropping all; or hold more
rows (160 holds 96 + 48; about 25 MB per device per 32 rows, and DRAM is tight on 10 s clips).
Saving: 0.6 s (4 forwards) to 1.0 s (8 forwards) on the request after a switch, about 0.07 s per
served request on average.

## Cost 2: the decode's clip assembly

The decode profile's `blend` phase is `assemble_clip_parts`
(`models/vae/minimax_h3/vae_minimax_h3.py:196-240`, timed at 1753-1769): host-side joining of the
decoded chunks into one buffer, with a cross-fade at each seam. The `vae` stage timer covers the
whole decode: device dispatch, readback, this assembly.

table-decode.md (6 s clips, 252 units):

| job | PST | decodes | device s (median) | blend s | decode s |
|---|---|---|---|---|---|
| 804 (#808) | 04:31-04:35 | 22 | 0.44 | 0.07-2.58, median 0.50 | 0.85-5.77, median 1.28 |
| 820 (#808) | 07:55-07:58 | 17 | 0.45 | 0.44 first, then 0.05-0.07 | 0.83-0.86 after the first |
| 834 (#811) | 08:35-08:38 | 4 (2 processes) | 0.45 | 2.54, 0.93, 1.00, 1.20 | 1.71-3.32 |

A fast decode is 0.86 s (device 0.43, join 0.27, blend 0.08); a slow one 2.11 s with the same device
time and 1.33 s of blend. The 3.33 s decode of job 834 is 2.54 s of blend. Job 804 ran while our
scoring loaded the host. The users' decode at 3 s reported at 05:40 is the same effect: served 10 s
decodes between 06:00 and 07:00 took 1.36 s with 0.09 s of blend, or 2.1-3.9 s with 0.8-2.4 s of it.

Served path (323 decodes with a profile): 128 had over 0.3 s of blend; the extra over 0.1 s sums to
163 s. First request of a worker process: median 1.21 s, p90 3.34 s, max 5.00 s (n 65). Repeats:
median 0.09-0.10 s, p90 0.80-0.86 s, max 3.26 s (n 184). It comes in episodes: 11-26 17h 11 of 11
slow, 11-27 06h 22 of 44, 07h 0 of 3. 10 s clips (392 units, n 91): median 0.09 s, p75 0.68 s,
p90 1.13 s.

Host-only reproduction (blend_bench.py, blend-bench.txt; the served tree's own function on made-up
chunks, no device, 4 threads at nice 19, host load 47-97, 5-18 GB free of 566 GB, about 440 GB page
cache):

| variant, 6 s clip | wall s per call | system time s | page faults |
|---|---|---|---|
| served code | 0.18-6.10 | 0.2-19.8 | 12k-278k |
| served code, `NUMPY_MADVISE_HUGEPAGE=0` | 0.23-0.60 | 0.3-0.8 | 121k-331k |
| served code, malloc told to keep memory | 1.9 first, then 0.12-0.32 | 0.00 | 0-2 |
| seam arithmetic through scratch frames each thread keeps, threads kept | 0.06-0.19 | 0.00 | 0 |

10 s clip: served code 0.21-3.34 s, scratch variant 0.16-0.58 s with 0 faults. User CPU is the same
0.15-0.35 s in every variant. The scratch variant's output equals the served function's.

Cause: each seam makes several float32 temporaries of about 30 MB in threads created for that call,
so every decode maps tens of thousands of new pages even though the output buffer is recycled
(`utils/host_buffers.py`). numpy asks for huge pages for them; with memory almost all page cache
(`thp_fault_fallback` 549k, `compact_stall` 2.36M, `allocstall_normal` 809k since boot) those faults
stall in compaction and reclaim for seconds. CPU contention adds a little (0.58 s once with no
faults).

Fix (follow-up, not landed here): do the seam arithmetic in scratch frames kept per worker thread,
keep one thread pool, and map the output buffers of the served clip lengths at load. Bit-identical
output. Saving: about 0.5 s per served request on average, about 1.1 s on a worker's first request,
3-5 s in bad episodes; blend goes to 0.06-0.2 s.

## Reconcile (job 804, clip 10: default 8 forwards, 6 s, seed 0)

wall 11.745 s = encoder 0.189 + 0.024 between stages + denoise 9.364 + audio 0.046 + VAE 2.122.
Denoise 9.364 = set-up 0.957 (preamble 0.1, table write of 72 rows until 0.89, 0.07 before the first
forward's timer) + 8 forwards x 1.049 (8.393) + 0.014 after the last. VAE 2.122 = device 0.45 +
readback, join and host prep 0.30 + blend 1.33 + 0.04 rest. Residue: under 0.01 s.
With both fixed: set-up 0.15 s and VAE 0.86 s, so this clip takes about 9.67 s. #808's medians
(denoise 9.32, VAE 1.29, wall 10.93) are per-stage medians and differ from their sum by 0.06 s.

## What this means for #808's numbers

Every timed clip of #808 paid a table write that a steady service does not pay: 0.92 s in the default
arm, and 0.67-1.32 s plus 0.75-1.62 s (two stages) in the two-stage arms. So #808's comparison
understates the two-stage arms against the default by about 1-2 s per clip.

## What our measurement jobs should change

- Do not alternate arms whose schedules exceed 128 rows together. Run each arm as a block and drop
  its first clip, or set `MINIMAX_H3_ADALN_PRECOMPUTE_ROWS` to hold every arm when DRAM allows.
- Report set-up (first step end minus one forward) apart from the per-forward time.
- For the decode, report device time and `blend` apart, drop the first two decodes of a process, and
  do not time the decode while the host is loaded (scoring, builds); record host load and free memory
  with each clip.

## Also seen, not part of the two costs

The `preamble` of every served ref2va request is 0.9-1.2 s (446 of 637 served requests), against
0.1-0.3 s for fl2va, at every clip length. The ref2va-only work in it is the upload of the condition
video and audio rows and `prepare_static_sources` with them (pipeline 3472-3513). It is not timed in
parts; a follow-up should split it with plain timers.

## Files

- table-808.md: per clip and stage of #808's jobs 804 and 820 (table.py)
- table-served.md: per served request (served.py)
- table-decode.md: per decode of jobs 804, 820 and 834 (decode_phases.py)
- blend_bench.py, blend-bench.txt: host-only timing of the clip assembly
