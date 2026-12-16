# Task 1951: ErosMax plain fast first + last clip on serving's ladder, block-table floor off against on

Times are PST. Head c43101b15110 (ltx-rt at the start of the run).

## PASS LINE (written 01:37 PST 12-16, before the job; never rewritten)

The floor lands for ErosMax only if all of these hold, both arms in one job on one box, same noise,
seeds 42-44:

1. Speed: floor on saves 0.05 s a clip or more (mean of the timed clips of the arm against the mean
   of the timed clips of the floor-off arm).
2. Picture rows not worse than the floor-off arm by the lines Flash's floor landing used
   (tasks 1713 and 1738: `tt-project/t1713/judge1713w.py` lines 3 to 6, applied by
   `tt-project/t1738/judge1738.py`), per seed, arm against floor off (as served):
   - still-pixel flicker at most 110% of floor off;
   - background stability: ratio to floor off at most 1.10 (a cell that swims or repaints the
     background does not land);
   - against the start picture at frames 0, 8, 24, 120: luma within 2.0 grey levels of floor off,
     detail at least 90% of floor off;
   - last-frame PSNR against the last picture at least floor off minus 1.0 dB.
3. Sound: level within 0.5 dB of the floor-off arm, no new clipping.

The estimate to compare against: 0.25-0.3 s a clip (task 1950, unproven) and 0.31-0.42 s a clip
(Flash's 155-210 ms a forward x 2 full forwards, unscaled).

## What the code says before the job (read 01:40 PST)

ErosMax runs `MINIMAX_H3_AGMM_MODE=balanced` on the bucketed path. There Blackhole has pins for the
(5376, 5376) and (5376, 7168) matmuls; only (7168, 1344) (attention to_out) has no pin, so only that
layer reads the length-keyed block table and its floor. The floor-rung SDPA tables name only 14208
rows a device, so at 9728 (rung 77824) and 9984 (rung 79872) the floor changes no SDPA chunks. The
gain on ErosMax may then be smaller than Flash's 155 ms a forward. The job measures it.

## Job design

One broker job, two plain processes one after the other (the floor is read at build):
A floor off (as served), B floor on for rungs 77824 and 79872 (`_table_floor_rungs` overridden in
the driver copy). Both get serving's 2048-row ladder (`_serve_ladder`).

Blocks per process, each 1 untimed clip (seed 41) then timed seeds 42, 43, 44, shifted pictures so
nothing is reused, same shifts in both processes:
- `long`: kit prompt plus a tail so the full forward packs to about 77910-77925 rows -> rung 79872.
- `short`: kit prompt (77722 rows -> rung 77824). If room.
- `fine` (process B's ladder also gets a 256-row step, last, if room): long prompt -> rung 78080.

Kit: `/home/smarton/fasth3/data/t1951/job` (copied from t1942's, read only there). Tracked copy:
`tt-project/t1951/`.

## Boxes

- blx04: at 01:36 PST task 1949's job running, an `ltx-host` job queued, task 1947 waiting.
- yyz2-c21u08 (broker box, tt-buddy's broker, send.sh only): staging of task 1946 at
  `/mnt/raid/smarton/fasth3-c21u08` (tree-c43101b15110, build-91b739f8f40b, t1946/in, env/c21.env).
  At 01:36 PST task 1946's job 234 running. Kernel cache `t1946/cache/jit-91b739f8f40b` 353 MB.

## Orders that changed the plan (01:36 PST)

- Order 6516 (the owner's word via the owner's agent): jobs go to yyz2-c21u08 first; blx04 only
  while c21u08's broker has a job running or waiting (blx04's worker reloads until about 03:30 PST).
- The kernel cache there is cold for my driver: one warm-up job first (both processes, untimed clips
  only), then the timed job with floor off and floor on in the same job (`BROKER_BOX_QUIET=1`).
  If both arms do not fit 600 s: each off/on pair in one job, further seeds in further jobs.
- Obligation o973 (order 6511: do not serialize speed work on blx04): this task owes progress
  (`ttp obligation progress o973 "<evidence>"`) and a receipt once my rows are in. The staging is
  task 1946's; I only add `/mnt/raid/smarton/fasth3-c21u08/t1951` (keep /mnt/raid at 150 G free).

## c21u08 body plan

`job1951c.sh` modelled on `tt-project/t1946/c21/job1946c.sh` (same env -i launch, stop path, checks):
Q=$T/t1951, inputs read from $T/t1946/in and $T/t1946/env/c21.env (read only), own kernel cache
$T/t1951/cache/jit-91b739f8f40b (seeded by a CPU copy of t1946's, 353 MB). Two processes in one
job: `off` (T1951_FLOOR=0) then `on` (T1951_FLOOR=1). Sent with
`templates/broker-box/send.sh run yyz2-c21u08 1951 <tag> 570 "<what>" -- bash $Q/job/job1951c.sh ...`.

## State

- 01:37 PST: kit copied and renamed, not yet edited. No job sent. No tree change.
- 01:42 PST: pass line committed (9eef787f1870). Kit files still to write; nothing on c21u08 yet.

## Next step

Edit `/home/smarton/fasth3/data/t1951/job/drive1951.py` (blocks, floor override, serve ladder for
plain, `packed sequence` in KEEP, key planes), write `job1951c.sh` and the sender, stage
`$T/t1951` on c21u08, run the body's `check` mode, send warm-up then timed job detached, hand off
waiting on the sender.
