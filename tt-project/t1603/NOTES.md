# Task 1603: Flash text rung 109568, seeds 42 and 43 of four shapes, three-seed means

Times EST (America/Toronto). Run 6055 started 01:40 EST 2026-12-09.

## What it is
Seeds 42 and 43 of 14 s 1344x768, 14 s 768x1344, 15 s 768x1344, 15 s 1536x672 (prompt mo, 89 tokens, 6 forwards),
rung on (served keys) and off (`MINIMAX_H3_AGMM_TABLE_FLOOR=0` at load), same start noise per seed in both arms, on
ltx-rt 632e733c6260. Seed 44 is task 1584's (blx04). Verdict per shape by the first-written lines on three-seed means.

## Done
- 01:47 step 6: four commit lines added to `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt`.
- Drivers: copies of task 1584's with only seeds, names and the lane read changed (`tmp/mkchain.py` holds the edits).
- No lane had its READY file (read 01:44 and by the chain before each pair), so the renders go to blx04 through
  `blx04-submit.sh` (my copy of the template) with `FASTH3_BLX04_REASON`. blx04 change ledger #8490 (the out folders).
- Chain launched detached 01:46: `ttp detach chain1603 --idle-ok ... -- bash tt-project/t1603/chain1603.sh 632e733c6260`.
  rc file: `tt-project/state/runs/6055/chain1603.rc`. First job (on15) is broker job 378, submitted 01:49.
- Updates of 01:50 acked (order o639 changes nothing here; o569 progress and receipt are owed from this task).

## Chain
- Arms: on15/off15 (labels flashon-t1603-15 / flashoff-t1603-15: 15 s 768x1344 and 15 s 1536x672), then on14/off14
  (flashon-t1603-14 / flashoff-t1603-14: 14 s 1344x768 and 14 s 768x1344). One load a job, 1 warm-up + 2 row clips a
  shape, 600 s jobs. Before each on/off pair it reads the lanes' READY files; when one is there it submits nothing
  more on blx04 and writes `chain1603.lane` (summary `...=lane-ready`).
- Outputs: `/home/smarton/fasth3/data/t1526/out/<label>/`; result `/home/smarton/fasth3/data/t1526/RESULT-1603.txt`
  (last line `CHAIN1603 DONE`); state and log `tt-project/t1603/chain1603.{state,log,results}`.

## CPU route (not blx04): yyz2-c31u02
- Tools there: `/mnt/raid/smarton/fasth3-checks/venv/bin/python` (numpy 1.26.4, PIL 12.3.0, cv2 4.8.1, as blx04's
  python_env), `/mnt/raid/smarton/ttproject-cache/ffmpeg/bin/{ffmpeg,ffprobe}` (blx04's own 4.4.2 build), DejaVu font.
- `look1603.sh` and `pair1603.sh` take their paths from the environment (LOOK_T, LOOK_PY, LOOK_CPU, LOOK_CHAT,
  LOOK_FR, LOOK_OUT, LOOK_DST; T1603_T, T1603_PY, T1603_CPU, T1603_ROOT).
- `cpu1603.sh` (local driver) stages tools and clips to `/mnt/raid/smarton/fasth3-t1603`, runs the remote job at
  nice 19 on 8 CPUs, copies results back to `/home/smarton/fasth3/private/flash/text-rung-shapes/` (my log in
  `look/log-1603/`, never over task 1584's files).
- Parity: one seed-44 pair of task 1584 measured again there against its blx04-made `look-<tok>.txt`.

## State 02:00 EST
- on15 (broker job 378) completed exit 0 at 01:57. off15 waits on blx04's broker (held by another job).
- CPU route files written: `cpu/cpu19`, `cpu/job1603.sh` (runs on the host), `eye1603.py` (by-eye sheets), `cpu1603.sh`
  (local driver: `ttp detach cpu1603-<name> --idle-ok "waits on the CPU host" -- bash tt-project/t1603/cpu1603.sh
  <ON label> <OFF label> <tok>...`; env CPU1603_RES, CPU1603_DST, CPU1603_KEEP). Every batch under
  `ttp lock --shared yyz2-c31u02`.
- Parity run planned first: `CPU1603_RES=res-parity CPU1603_DST=tt-project/t1603/tmp/parity` on
  flashon-t1584-14 / flashoff-t1584-14, token mos-n345-f6-t-s44, compared with blx04's look-mos-n345-f6-t-s44.txt.

## Next step
1. When the chain ends (`ttp detach --check tt-project/state/runs/6055/chain1603.rc`): `rows1603.py` for 15 and 14
   (seconds, load, noise sha on = off per seed).
2. `cpu1603.sh` for the four tokens x seeds 42, 43: look rows, pairs, stills; line 9 by eye on every pair.
3. Three-seed means with seed 44 (`/home/smarton/fasth3/private/flash/text-rung-shapes/look-*.txt`), verdict per
   shape, new section in TABLE.txt, `ttp note "ROWS ..."` per shape, note to sulphur, obligation receipt o569.
4. If `chain1603.lane` exists: the remaining pair goes to that lane (driver staged there, `ttp lock <lock name>`,
   600 s, seed 44 again there unless the lane's proof clip matched blx04 byte for byte).

## State 02:04 EST (after the 5th compaction)
- Lock syntax fixed in `cpu1603.sh`: `ttp lock --shared yyz2-c31u02 -- <cmd>` (options before the resource). The first
  parity job failed on that (rc 127) and was stopped by its own pids; `cpu1603-parity2` runs (log and rc in
  `tt-project/state/runs/6055/cpu1603-parity2.{log,rc}`, results to `tt-project/t1603/tmp/parity/`).
- `means1603.py [<folder>] [--json]`: three-seed means and HOLD/MISS per line from the `look-<tok>.txt` tables of
  seeds 42, 43, 44 (tested on seed 44 alone).
- on15 seconds read with `rows1603.py flashon-t1603-15 flashoff-t1584-15` (on arm only so far): 15 s 1536x672
  26.440 / 26.416 s (6 x 3.992 / 3.993), 15 s 768x1344 27.622 / 27.378 s (6 x 3.984 / 3.982), host load1 34-42.
- off15 still waits on blx04's broker (held by another job since 01:57).
- yyz2-c31u02 change ledger #8494 (own folder `/mnt/raid/smarton/fasth3-t1603`, 7 d).
- Order: parity compare -> when off15 ends `rows1603.py flashon-t1603-15 flashoff-t1603-15` and
  `ttp detach cpu1603-15 --idle-ok "waits on the CPU host" -- bash tt-project/t1603/cpu1603.sh flashon-t1603-15
  flashoff-t1603-15 mos-z768x1344-n362-f6-t-s42 mos-z768x1344-n362-f6-t-s43 mos-z1536x672-n362-f6-t-s42
  mos-z1536x672-n362-f6-t-s43`; the same for 14 (`mos-n345-f6-t-s42 mos-n345-f6-t-s43 mos-z768x1344-n345-f6-t-s42
  mos-z768x1344-n345-f6-t-s43`) -> eye read of `look/eye-1603` -> `means1603.py` -> TABLE.txt section, ROWS notes,
  sulphur note, o569 receipt.
