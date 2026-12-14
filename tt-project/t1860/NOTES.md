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
