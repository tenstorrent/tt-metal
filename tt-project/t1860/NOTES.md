# Task 1860: Flash two-thirds keys, device check of the guard on a reference voice job

Times in PST. Run 7261 began 23:58 PST 12-13.

## Orders that bind
- Spec: one job on one box, seed 42, 10 s 1344x768, 4 forwards, reference voice, once with the three keys
  (MINIMAX_H3_FLASH_STEPS_JOB=4 + MINIMAX_H3_LOWRES_STEPS=1 + MINIMAX_H3_LOWRES_SCALE=2/3) and once with
  MINIMAX_H3_FLASH_STEPS_JOB=4 only. Read sha256 of frames and sound. Equal: guard of 33060df8d39f holds on a device.
- Coordinator update 00:01 PST: send only once /home/smarton/fasth3/data/broker-sender-proof.txt says PASSED;
  remove NOTHING on the boxes (task 1847's kit folders and ledger entries 10238, 10248 stay open; removal is a
  follow-up); only task 1847's land worktree on blx04 goes (tt-project/worktrees/t1847-land).
- Broker only (send.sh kit), preemptable, 570 s body, never 1200. No reset by us.

## Facts read (00:04-00:09 PST)
- Why the guard matters here: at 33060df8d39f the base pipeline's ref2va path runs a low-res first stage when
  LOWRES_STEPS is set and the request has a soundtrack and its other references are anchored pictures
  (pipeline_minimax_h3.py about line 3142). Flash's _lowres_stage returns None unless 4 forwards and a text job
  (pipeline_minimax_h3_flash.py 415-429), so a voice job with the keys must run one pass at full size.
- yyz2-d30u08 lane T=/mnt/raid/smarton/fasth3-d30u08: build-a29b7b89691c, venv, models/minimax-h3, cache/jit, cache/dit,
  tree of the commit t1847/tree-33060df8d39f (read only). Flash weights /mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16,
  voice inputs /mnt/raid/smarton/fasth3-t1793/in/voice/{first.png,last.png,prompt.txt,voice.wav}.
- yyz2-c21u08 has the tree but no ref2va_bf16 (27.9 GB) and no voice inputs.
- Picker 00:04:52 PST: c21u08 wait 0 s; d30u08 606 s; d35u02 serving worker busy.
- Box choice: yyz2-d30u08. Reason: it holds the staged tree of the commit, the Flash reference weights and the voice
  inputs; a 27.9 GB copy to yyz2-c21u08 takes as long as d30u08's queue (message id 5677).
- Proof file present at 00:08 PST (written by task 1857).

## Plan / state
- [ ] drive1860.py, job1860.sh, job.env in tt-project/t1860 (from tt-project/t1842/drive1842.py and job1842.sh)
- [ ] stage to /mnt/raid/smarton/fasth3-d30u08/t1860, ledger entry
- [ ] picker + fasth3-warm-cover, send detached: send.sh run yyz2-d30u08 1860 gv 570 ...
- [ ] read rows, ROWS note, remove land worktree, result.json

## Next step
Write the three files, then stage.

## State 00:18 PST 12-14 (after the 4th compaction)
- Sender proof gate met: /home/smarton/fasth3/data/broker-sender-proof.txt says PASSED (task 1857, 00:08 PST).
- Written: drive1860.py (clips warm1, warm2 at seed 41; twin, keys, twin2 at seed 42; rows.json with the sha256 of
  frames and sound, what `_lowres_stage` answered and what the base would have, the stages), job1860.sh (box job,
  codes 0 / 7 / 75 / 6), job.env (TT_METAL_HOME of the box build).
- Order 5718 (tasks 1843, 1862) does not touch this task.
- Next: stage to yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1860 (bin/, job.env), ledger entry, picker,
  fasth3-warm-cover, then `ttp detach t1860-send ... send.sh run yyz2-d30u08 1860 gv 570 ... -- bash
  /mnt/raid/smarton/fasth3-d30u08/t1860/bin/job1860.sh`; wait on `send.sh probe yyz2-d30u08 1860 gv`; read
  out/gv/rows.json; ROWS note; remove only the land worktree of task 1847 on blx04 (nothing on the boxes).

## State 00:19 PST 12-14: staged, sender started detached
- Staged on yyz2-d30u08: /mnt/raid/smarton/fasth3-d30u08/t1860 (bin/drive1860.py, bin/job1860.sh, job.env); sha256 on
  the box equals the copies here. Ledger entry 10273 (ends in 2 days; undo is the rm -rf of that folder).
- Picker at 00:17 PST: c21u08 0 s, d35u02 660 s (serving worker busy), d30u08 636 s (FastH3 job 068 of task 1857
  running, Quad's job 062 queued). Box reason: d30u08 holds the tree of 33060df8d39f, the Flash reference weights and
  the voice inputs; a 27.9 GB copy to c21u08 takes longer than d30u08's queue (message id 5677).
  d30u08 recovered at 23:51 PST (broker row 064: device RECOVERED, hold ended), 32 chips.
- fasth3-warm-cover yyz2-d30u08: rc 0 right before the send.
- Sender: `ttp detach t1860-send ... send.sh run yyz2-d30u08 1860 gv 570 ... -- bash .../t1860/bin/job1860.sh`
  (pid 3812086 at 00:17 PST). Log tt-project/state/runs/7261/t1860-send.log, rc file t1860-send.rc beside it.
  ttp detach first waits for blx04's occupancy line (unknown at 00:17 PST); then send.sh submits, looks every 20 s
  and collects (box-hours row, `RC <code> SECONDS <s>`). Broker job id: tt-project/t1860/broker/gv.job once submitted.
- Wait: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7261/t1860-send.rc`.
- On the wake: read the tail of t1860-send.log (RC line), then one ssh for
  /mnt/raid/smarton/fasth3-d30u08/t1860/out/gv/rows.json (equal_frames, equal_sound, control_equal, the hashes,
  lowres, stages) and `tt-device-mcp status -j <id>` for the times. rc 7 with no rows.json: the job stopped on time
  before the keys clip; send again with a new tag (kept clips resume only under the same tag: use tag gv again after
  removing rc/gv? no: send.sh keeps state per tag, so use tag gv2 and accept a fresh run). rc 75: nothing opened,
  read the reason in the log and send again. rc 6: quote the last 20 log lines and the first error line.
- Then: ROWS note; commit tt-project/t1860/broker/*; `git worktree remove tt-project/worktrees/t1847-land` (task 1847
  done); nothing of task 1847's on the boxes is removed (entries 10238, 10248 stay; follow-up). Own folder on the box:
  remove under the removal rule and close 10273 if equal; keep it if not equal.

## State 00:21 PST 12-14: submitted, broker job 069 on yyz2-d30u08

- The detached sender (pid 3812086) passed blx04's occupancy wait and device-lint and submitted: `JOB 069` (tag gv).
- Hand-off of run 7261: waiting on `ttp detach --check tt-project/state/runs/7261/t1860-send.rc`.
- On the wake: tail of `tt-project/state/runs/7261/t1860-send.log` (the `RC <code> SECONDS <s>` line), then one ssh for
  `/mnt/raid/smarton/fasth3-d30u08/t1860/out/gv/rows.json` and `tt-device-mcp status -j 069` for the times.
  Then the ROWS note, the land worktree removal, the final hand-off (see the section above).

## Result 00:25 PST 12-14 (run 7275): EQUAL, task finished

- Broker job 069 on yyz2-d30u08 (tag gv): 00:19:50-00:22:52 PST 12-14, 182 s, exit 0, sender `RC 0 SECONDS 182`.
- Frames sha256 709c9583bf877b5d85488e86a134d21693e403af35e0da6cd2fb1448a140d798 on twin, keys and twin2.
- Sound sha256 050552f2dd202d67633cebc1431f2a44a1f754036a157109a34dd38d0c154321 on twin, keys and twin2.
- With the keys the base pipeline would have run 1 forward at 32x56 (`base_would` [1, 32, 56]); Flash's
  `_lowres_stage` answered None; every clip ran one pass of 4 forwards at 48x84 (sequence 78025, bucket 79872).
- Files of the job: out-gv/ here (rows.json, results.jsonl, setup.jsonl, the run log). The three clips were not kept
  (equal).
- ROWS note sent. Box-hours row written by the sender.
- Removed: task 1847's land worktree on blx04 (clean, head 33060df8d39f on origin/ltx-rt, no process in it); this
  task's own folder on the box /mnt/raid/smarton/fasth3-d30u08/t1860 (only our files, no symlink or mount point, no
  process, no job of ours running or queued), ledger entry 10273 closed.
- Left as ordered: task 1847's kit folders on yyz2-c21u08 and yyz2-d30u08, ledger entries 10238 and 10248 open
  (the serving project copies the built tree from them); their removal is a follow-up in the hand-off.
