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
- 01:52 PST: kit written: `drive1951.py` (driver), `job1951c.sh` (the job's command on c21u08, two
  processes in one job, modes check / warm / run), `send1951c.sh` (sender: warm-up tag w1, then timed
  tag t1 with BROKER_BOX_QUIET=1; a job that ends 7 is sent once more as w2 / t2). Tracked copies in
  `tt-project/t1951/`; the copies that run are in `/home/smarton/fasth3/data/t1951/job`.
- Design change against "Job design" above: `fine` (rung 78080) runs in the floor-OFF process, last,
  with `long`'s pictures and seeds (same noise as `long`, another rung). Off: long, short, fine.
  On: long, and short when off got through it.
- Box facts 01:50 PST (yyz2-c21u08): /mnt/raid 172 G free; staged leaf
  `cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln` 39.5 G (never let a second leaf
  be written: the body refuses when it is missing); t1946's kernel cache 748 MB; 1-minute load 18.5
  from other accounts (the QUIET row will likely read not clean: post both loads).

## Paths this task writes on yyz2-c21u08 (for the hand-off)

`/mnt/raid/smarton/fasth3-c21u08/t1951/`: `job.env`, `job/`, `cache/jit-91b739f8f40b` (copy of
t1946's kernel cache), `home`, `tmp`, `cwd`, `jobs/<tag>`, `out/<tag>/{off,on}`, `job.lock`, and what
send.sh writes there (`job.sh`, `rc/<tag>`). Nothing else on the box.

## State after the send (written 01:57 PST; the clock times "01:52 PST: kit written" and "Box facts 01:50 PST" above were about 4 min fast)

- Staged on yyz2-c21u08 under `/mnt/raid/smarton/fasth3-c21u08/t1951` (about 01:47 PST): `job.env`, `job/drive1951.py`,
  `job/job1951c.sh`, `cache/jit-91b739f8f40b` (private 748 MB copy of task 1946's warm kernel cache, same build; the
  how-to `/home/smarton/fasth3/data/t1946/job/c21u08-staging.txt` lets jobs of this build share task 1946's, a private
  copy keeps it unwritten). `job1951c.sh x check`: all files there, 32 of 32 chips. Collect-only import check passed.
  /mnt/raid 171-173 G free.
- Sender detached about 01:50 PST: `ttp detach t1951-c21 ... send1951c.sh send`, pid 661139, log
  `/home/smarton/fasth3/tt-metal/tt-project/state/runs/7821/t1951-c21.log`, rc file `.../runs/7821/t1951-c21.rc`.
  retry_when: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7821/t1951-c21.rc`
  It sends warm-up `w1` (broker job 236), then the timed job `t1` (`BROKER_BOX_QUIET=1`); a job that ends 7 goes once
  more as `w2` / `t2`. Steps in `/home/smarton/fasth3/data/t1951/chain-steps.log`, send log `.../t1951/c21-send.log`.
- `ttp obligation progress o973` recorded about 01:50 PST (commit 42f12a76f4f3, the staging). The receipt
  (`ttp obligation receipt o973 "<evidence>"`) is owed once the rows are in and checked.
- Measure script written: `/home/smarton/fasth3/data/t1951/job/rows1951.py` (tracked copy `tt-project/t1951/`), not yet
  run on data. Start picture for it: `/home/smarton/fasth3/data/t1912/in/home.png`.
- No tree change yet. No rows yet.

- 01:56 PST: warm-up job 236 had not started (no `jobs/w1` on the box): it waits behind another project's job 235.
- 01:58 PST: table step detached behind the sender: `ttp detach t1951-rows ... after-send.sh` (waits for the sender's
  rc file, at most 70 min, then runs `rows1951.py` on the folder in `timed.final` through fasth3-cpu; output in
  `/home/smarton/fasth3/data/t1951/rows-table.log`, table in `<folder>/table.json`). Log
  `.../runs/7821/t1951-rows.log`. **retry_when of the hand-off**:
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7821/t1951-rows.rc`
  If `rows-table.log` is missing or the step ended 3, 4 or 5: read `.../runs/7821/t1951-c21.log` and
  `chain-steps.log` tails first, then step 1 below.
- `rows1951.py` checked on a made-up folder (runs end to end); flicker 1 s and background pair 11 s a clip pair on
  an earlier clip, so the whole table takes about 3 min.
- Coordinator 01:57 PST: task 1950's corrected notes are at 53d0f83956ec; 77953 and 78150 rows are voice clips, not
  plain prompts; told in chat: rows likely by 03:16 PST (a note with a new time before 03:16 PST if later).

## Next step

1. When the sender has ended: `cat /home/smarton/fasth3/data/t1951/timed.final` (the folder of the timed job),
   `cat <folder>/RESULT <folder>/QUIET`, `tail /home/smarton/fasth3/data/t1951/chain-steps.log`.
   If the timed job did not give `long` in both arms: read `out/<tag>/{off,on}/run.log` tails, fix, send again
   (c21u08 first; blx04 only while c21u08's broker is busy, until the coordinator says serving's fix is on blx04).
2. `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python
   /home/smarton/fasth3/data/t1951/job/rows1951.py <folder>` -> `<folder>/table.json` and the LOAD / SEC / PACKED /
   SAVED / PIC / PAIR / JUDGE / FAILS lines (seconds by stage and forward, luma / hair / edge at frames 0, 8, 24, 120,
   last-frame PSNR, on-against-off PSNR and PCC, still flicker, background pair, sound).
3. `ttp note "ROWS ..."`: box yyz2-c21u08, 1-minute load, chip clock, QUIET row as it reads, seconds a clip and by
   stage per arm with packed rows and rung, saving against 0.25-0.3 s and 0.31-0.42 s, the picture, background and
   sound rows. Head line of the luma table: 'luma lines are read on raw clips; the serving host corrects them for users'.
4. Pass line holds: land branch from origin/ltx-rt; ErosMax floor rungs (only the rungs measured passing) on by
   default with an env off switch (pattern: `pipeline_minimax_h3_flash.py` FLASH_TABLE_FLOOR_RUNGS and
   `MINIMAX_H3_AGMM_TABLE_FLOOR`; hook `_table_floor_rungs` in `pipeline_minimax_h3.py:2179-2212`); one no-device test
   that fails on base; update `test_flash_minimax_h3.py:784-798` (only Flash reads the floor) and
   `test_minimax_h3_agmm_pins.py:99-107`; `ttp checks`, review, `ttp push`, `ttp note "landed: ..."`,
   `ttp note --to sulphur`. Does not hold: no tree change, the rows, and a proposal only if still worth it.
5. `ttp obligation receipt o973`; hand-off with the spec's lines (conclusion, reconcile, gap, ab-check, verdict,
   background) and the paths written on c21u08.

## RESULT (02:25 PST 12-16): the floor fails the pass line; no tree change

Timed job t1 = tt-buddy broker job 241 on yyz2-c21u08 (rc 0, 343 s), after warm-up w1 = broker job 236 (rc 0, 473 s).
Files: `/home/smarton/fasth3/data/t1951/out/t1/` (clips, rows.jsonl, run.log per arm; RESULT; QUIET; table.json),
`/home/smarton/fasth3/data/t1951/rows-table.log`; copies in `tt-project/t1951/` (rows-table-t1.txt, table-t1.json,
QUIET-t1.txt). ROWS note posted 02:24 PST.

QUIET: `clean: no`, load 7.68 at start, 8.14 at end, chip clock 1350 MHz x32 at start and end, 7 of 15 clips clean
(all six at rung 79872: off 1-3, on 10-12; plus on short s42).

| rung (packed rows, rows a device) | arm | clip s | denoise | full forwards | load1 |
|---|---|---|---|---|---|
| 79872 (77893, 9984) | floor off | 8.581 | 6.650 | 2.449 / 1.906 | 7.1-7.7 |
| 79872 | floor on | 8.571 | 6.647 | 2.423 / 1.905 | 7.0-7.4 |
| 77824 (77722, 9728) | floor off | 8.538 | 6.632 | 2.425 / 1.893 | 6.2-11.0 |
| 77824 | floor on | 8.537 | 6.627 | 2.428 / 1.874 | 6.2-8.6 |
| 78080 (77893, 9760), 256-row step | floor off | 8.635 | 6.722 | 2.467 / 1.914 | 8.4-10.4 |

Stages at 79872 off: text encode 0.342, picture encode 0.280, denoise 6.650 (forwards 0.899 / 0.741 / 0.651 / 2.449 /
1.906 = 6.646), audio 0.062, decode 1.194, residue 0.053 = 8.581 s.

Saved by the floor: 0.010 s a clip at 79872, 0.001 s at 77824. Pass line item 1 (0.05 s) fails. Items 2 and 3 hold
trivially: the 6 floor-on clips are byte-identical to their floor-off twins (6 pairs; background ratio 1.00, sound
equal). Exact savings before rounding the means: 0.009 s and 0.002 s. The first full forward's time includes the
learned upscale.

Why (CPU check `tt-project/t1951/floorcheck.py`, build 91b739f8f40b, 02:23 PST): the job ran
MINIMAX_H3_AGMM_MODE=balanced (task 1946's staged env, `tt-project/t1946/c21/stage.sh:39` in the project root, commit 6f7150a00d8f) on the bucketed path.
There to_qkv and ff1 have BALANCED pins ((8,7,12) and (8,6,16)) and never read the table; only to_out (7168,1344)
does. At 9728, 9760 and 9984 rows the floor moves to_out from (2,8,6) to (6,8,8): same K block, so the same bits,
and it is the small matmul. Flash (ACCURATE, no bucketed pins) reads the table for all three; its 155-210 ms a
forward came from to_qkv and ff1 going from M block 2 to 4. That the on process ran with the floor is read from its
load row (`floor_rows [9728, 9984]` from the built pipeline) and the code path, not from a device-side program dump.

Left on yyz2-c21u08 by this task (not removed): `/mnt/raid/smarton/fasth3-c21u08/t1951/` (job.env, job/,
cache/jit-91b739f8f40b 748 MB at the copy, 3.6 G after the two jobs, home, tmp, cwd, jobs/, out/, job.lock, job.sh, rc/):
3.8 G in all, /mnt/raid 164 G free at 02:31 PST. Left in place, in the box's change ledger as entry 10952 (undo:
`ssh yyz2-c21u08 rm -rf --one-file-system /mnt/raid/smarton/fasth3-c21u08/t1951`; ends 2026-12-19 02:31 PST).
Next step: none but the hand-off (result.json in the run folder); nothing is running.

Next step: none for the measurement. Hand-off: done, no_push.

Self-check 02:31 PST: a fresh-context opus pass over the diff and the RESULT claims found one wrong line ("12
floor-on clips"; fixed above: 6 pairs) and confirmed the table numbers and the floor's reach (to_out only).
