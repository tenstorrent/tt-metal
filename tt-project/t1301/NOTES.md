# Task #1301 notes (read this file alone after a compact or at a wake)

State at 01:58 PST 12-04 (run 4726, hand-off `done`): nothing left to do.

- blx04 broker job 609 (`run1297.sh refill 570 refill 915bba64fe7a`, task 1297's chain c1297refill): status
  completed, exit 0, ended 01:48 PST 12-04. Log /var/log/tt-device-broker/2026-12-04_091416_609.log: `1 passed`,
  `T1297 refill: ok`, no Traceback, KeyError or FAILED line; the broker's post-job health gate passed. No resubmit.
- What ran: ltx-rt 915bba64fe7a (tree copy data/t1297/tree-915bba64fe7a) with `hotswap.h3_task_swap` from
  data/t1297/ltx-server-92c215187 (its hotswap.py has the same sha256 as sulphur's commit 92c215187). ErosMax v1t,
  start picture -> reference picture -> start picture, one 5 s 1344x768 clip each, seed 44, 6 forwards.
- That the refill ran: the switch records of job 609 (data/t1297/out/refill/switches.jsonl) show the audio encoder
  built at the switch and the residency table at 8 entries with the ref2v video encoder in it, no stale key or
  evict; job 604 (no refill, out/seq/switches.jsonl) shows 6 entries and no audio encoder at the same point.
- Rows (rows-refill.txt here, made with ../t1297/rows1297.py through fasth3-cpu; identical to the file task 1297's
  detached script made, data/t1297/out/refill/rows-refill.txt): all 3 pairs bit-equal (PSNR inf, PCC 1.0, max diff 0).
  1. reference clip after the switch to ref2va = clip of a pipeline built as ref2va (job 604), crc 25702f90
  2. start-picture clip after the switch back = fresh clip of the same process, crc e771c80c
  3. that fresh clip = fresh clip of job 604 (no refill), crc e771c80c
- Note to sulphur: already sent by task 1297's detached refill-report.sh at 01:49 PST as 68520f0dac4ebed7 (reply to
  their c3dc6e4911d72e1d; `ttp note --status` says sulphur's daemon read it). Its text holds the job id and these
  3 rows (data/t1297/out/refill/refill-report.txt). No second note sent: it would repeat it.
- Not covered: the weights switch was not run again with the 92c215187 copy (between 9c22d25fa and 92c215187 the
  refill commits 4c053ab99 and 01470d813 change only `_h3_task_device`; job 604's weights rows stand); 5 s clips,
  one seed, one file (v1t); the reference request uses the start picture as its one reference; on a tree with the
  table sulphur's code keeps the vision tower, so the dropped-tower case is covered only by the tree's own device
  test (job 606).
- Machine change 7258 on blx04 (data/t1297) is task 1297's and stays open: the clips are this row's evidence.
