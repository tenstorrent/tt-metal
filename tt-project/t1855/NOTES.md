# Task 1855: device-backend VBench scoring through the broker on yyz2-c21u08

State at 23:25 PST 12-13 (run 7243, after its 3rd compaction): design final, no edit made yet, no job sent.

## Design
- templates/broker-box/send.sh: optional BROKER_BOX_Q (a folder under the lane folder, used instead of <lane>/t<task>),
  for a shared tool whose job folder is not the calling task's (the scorer lives in <lane>/t1758).
- bin/fasth3-score-device: the off lines (93-94) go; device-lint before the first copy; the job goes out with
  send.sh run (BROKER_BOX_STATE=$D/broker, BROKER_BOX_Q=$M, tag <name>-<k>, budget 570); the job's own lines are read
  from the broker log (never its header: it prints environment variables); rc 0/7 go on, 75/255/1 pause, others fail.
- tt-project/t1758/box1758.sh (tracked in the project root; on the box at $M/drv/box1758.sh): job.lock and the soak
  look out, the name-based holder look out of the device path, the chip clock in the start and end lines.
- bin/fasth3-score: the note of lines 38-43 says the route is open through the broker.
- bin/tests/test_fasth3_broker_boxes.py: the closed-route test becomes an open-route test; a BROKER_BOX_Q test.

## Box (read-only looks, 23:13-23:20 PST)
- $M=/mnt/raid/smarton/fasth3-c21u08/t1758 has no job.env, rc or cwd yet: stage job.env (TT_METAL_HOME=$M/build).
- $M/in has a.mp4 b.mp4 c.mp4 d.mp4, $M/out has cpu-run1.json tt-run1.json tt-run2.json (the 12-13 trial).
- Broker log form: `[HH:MM:SS] [stdout] <line>`; `tt-device-mcp logs <id>`; `tt-device-mcp status -j <id>`.

## Next step
Edit the four scripts and the test, run the tests, commit (harness repo; tp-commit for t1758/box1758.sh and t1855/),
copy box1758.sh to the box (temp name, mv), stage job.env, ledger entry, then one trial list through
`fasth3-score --device --list` under `ttp detach` with TTP_TASK_ID=1855.

## State 23:35 PST 12-13 (after the 4th compaction)
Done, not yet committed in the harness repo: templates/broker-box/send.sh takes BROKER_BOX_Q (a job folder under
the lane folder that is not the task's own; checked).
Done, edited in the project root (tp-commit with this note): t1758/box1758.sh: its own job.lock, the soak look
(exit 76) and the name look at other accounts are out of the device path; a device job runs only with
BROKER_JOB_DEADLINE set (the kit's job.sh), else 75 and nothing opened; the chip clock (AICLK) is read at the start
and written in the start and end lines beside the seconds and the load. Not yet copied to the box.
Order 5677 (d30u08 last): acked; the trial goes to c21u08 only.
Next, in order: (1) bin/fasth3-score-device: remove lines 93-94, lint before the copy, stage $M/job.env, send with
BROKER_BOX_STATE=$D/broker BROKER_BOX_Q=$M send.sh run ... 570 ... -- bash $M/drv/box1758.sh folder 1 $IN 570,
append the job's own [stdout] lines of the broker log to the send log, header; (2) the note in bin/fasth3-score
lines 38-43; (3) bin/tests/test_fasth3_broker_boxes.py: open-route test, BROKER_BOX_Q test; (4) commit, copy
box1758.sh to the box (temp name, mv), ledger entry; (5) trial list (t1758 clips a-d) under ttp detach.

## State 23:45 PST 12-13 (after the 5th compaction)
- bin/fasth3-score-device is rewritten (not committed yet): off switch out, lint before the copy, job.env staged,
  the job goes out with templates/broker-box/send.sh (BROKER_BOX_Q=$M, BROKER_BOX_STATE=$D/broker), the job's own
  lines of the broker log are added to send-<k>.log.
- Next: the note in bin/fasth3-score (lines 38-43), the tests in bin/tests/test_fasth3_broker_boxes.py, the harness
  commit, the copy of t1758/box1758.sh to the box ($M/drv, temp name then mv) with a ledger entry, the trial list.

## State 23:50 PST 12-13 (after the 8th compaction): route committed, box staged, trial sent

- Harness commits: dbc90fac (send.sh takes BROKER_BOX_Q), dbfaa3d2 (fasth3-score-device open again through the kit;
  lint test fixed to the set -e form). `53 passed` (test_fasth3_broker_boxes.py, test_fasth3_score.py).
- Box script: `tt-project/t1758/box1758.sh` (tp-commit a796fedb72d0) staged on yyz2-c21u08 at 23:41 PST, sha256
  prefix cbb74be40c0af567; the old one kept as `drv/box1758.sh.pre1855`. Ledger entry #10260 (the change stays: the
  route needs it).
- Trial: `tt-project/t1855/t1855-trial.list` (clips a-d of task 1758's trial, copied to
  `state/fasth3-score/t1855-clips`), driver `tt-project/t1855/trial1855.sh`, sent 23:43 PST as
  `ttp detach t1855-trial` (log and rc: `state/runs/7243/t1855-trial.log`, `.rc`). At the start `ttp detach` waited on
  `ttp occupancy` for blx04 (its source could not tell); it goes on by itself.
- When it ends the driver writes `tt-project/t1855/trial-table.txt` (script `rows1855.py`): each dimension beside the
  CPU and device columns of `tt-project/t1758/table.txt`, with its tolerance, then the job's lines (broker job id,
  RC and SECONDS, chips, clock at the start and at the end, load). Raw: `state/fasth3-score/device/t1855-trial*/`
  (`send-<k>.log`, `tt-run1.json`), row logs `state/fasth3-score/t1855-clips/logs/<clip>.log`.
- Harness checks: `ttp detach t1855-checks` (`state/runs/7243/t1855-checks.rc`, `.log`).
- Next step: read `trial-table.txt` and `t1855-trial.rc`; tp-commit the table; write the hand-off with the cells
  route-open and device-vs-cpu. If the trial ended 75 (nothing opened: occupancy, a hold, no route), run
  `ttp detach t1855-trial2 --idle-ok "waits on the yyz2-c21u08 broker" -- bash tt-project/t1855/trial1855.sh` once
  more (it adopts a sent job) and wait on it; no loop.
- Order 5677 (yyz2-d30u08 last): nothing changed for it; the scorer is staged only on yyz2-c21u08.

## State 00:25 PST 12-14 (run 7268): trial read, route open

- Trial ended rc 0: broker job 033 on yyz2-c21u08, RC 0, 180 s for 4 clips (about 45 s a clip with the model load),
  32 chips at 800 MHz at the start and at the end, load 36.9 at the start and 43.4 at the end. `trial-table.txt`:
  all 20 lines inside their tolerance against the CPU rows of task 1758; the new device rows equal the direct device
  rows of 12-13 to six decimals. Largest device minus CPU: imaging +0.00058 (clip d), subject +0.00036 (clip d).
- The host-load report of 23:58 PST (three fasth3-score-clip.py processes of task 1855 on blx04 under the switch
  "test") was the stubs of bin/tests/test_fasth3_score.py during this task's own pytest run, not scoring: no VBench
  process of this task ran on blx04 (the device route starts none). Harness commit 101d9780: fasth3-hostload-check
  does not count a scoring stub started inside a pytest run; fasth3-checks-stage asks the withdrawn-box guard before
  its python_env look, which is what failed `ttp checks --purpose harness` on dbfaa3d2 in a checks copy
  (test_fasth3_checks_spill.py::test_pre_hook_refuses_a_box_its_owner_asked_back).
- Harness checks on 101d9780: `ttp checks --purpose harness --detach`, result in `state/runs/7268/checks.rc`.
