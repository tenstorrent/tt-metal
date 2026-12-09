# t1644: Flash first + last rungs, seeds 42 and 43 (continues task 1622)

Run 6254 started 07:38 EST 2026-12-09 (120 min wall). Order o569 (obligation: progress at least every 2 h,
last recorded 08:02 EST). no_push: renders, rows and notes only.

## What is asked (spec + coordinator updates of 07:47 and 08:02 EST, the updates win)
- Seeds 42 and 43, rung ON (as served) against OFF (`MINIMAX_H3_AGMM_TABLE_FLOOR=0` at load), same noise,
  same picture pair as task 1622's seed-44 clips, Flash 6 forwards, first + last picture (mode `e`), ex4.
- Order: 10 s 768x1344 FIRST. The moment its rows are read: one note `ROWS fl10-768x1344:` with per seed
  kept_min on / off, whether the background is repainted mid-clip in each arm, and how many of seeds
  44, 42, 43 repaint with the rung on while rung off holds. Then 15 s 768x1344, 10 s 1536x672, and
  15 s 1536x672 LAST (rung 113664 against 120320).
- Both 15 s shapes, per seed and arm: mean luma at frames 0, 60, 120, 240 and the last frame; whether
  the clip cuts to another scene (kept_min per arm). Seed 44, 1536x672, rung off: 130.8 at frame 0, 94.1 at 120.
- From records only: does any author-branch (pshah/hyperflow-flash) clip exist at the two 15 s shapes.
- Verdict per shape alone, each rule line per seed (never the three-seed mean). Rule file
  `tt-project/t1622/RULE-add-1622.txt` + addendum, no line changed.
- TABLE.txt (`/home/smarton/fasth3/private/flash/firstlast-rung-shapes/TABLE.txt`) extended in place, new section.
- Hand-off names every folder written to (data folder's tmp included). `message` for chat c3897f6.
- Update 08:02 EST: before the hand-off look once at pid 4033705 (`ps -o pid,etime,args -p 4033705`), a
  detached job left by task 1622; stop it with `ttp detach --stop <name>` if no open work reads it (not a
  fasth3-score process, not mine); one line in the hand-off.
- cells: render-10s-768x1344, render-10s-1536x672, render-15s-768x1344, render-15s-1536x672, rows, pairs,
  verdicts, both-arm-defects, note-serving.

## Done
- note-serving: reply to sulphur filed (note 346db8df3bbad024).
- Scripts (commit e5d89f106040 and later): `drive_flash1644.py`, `lane/job1644.sh`, `lane/t1644-{on,off}.env`,
  `lanehold1644.sh` (one hold = one cell, both arms, seeds 42 and 43 after a warm-up clip),
  `lane1644.sh` (render chain, 4 cells in the order above, fetches the small files, touches `<cell>.small`),
  `fetch1644.sh` (lossless frames, 4 streams, touches `<cell>.fetched`), `qual1644.sh <cell> <seed>` (seeded
  copy of task 1622's measures; people's files go to `.../firstlast-rung-shapes/s<seed>/`), `undo1644.sh`,
  `quick1644.py <cell> mp4|raw <outdir>` (first read: rung and noise check, bgkept, luma at 0/60/120/240/last,
  contact sheet a seed; tested on seed 44 raw: kept_min 0.634 off / 0.212 on, as task 1622 read).
- Staged on yyz2-c21u08 (`/mnt/raid/smarton/fasth3-c21u08`: `in/drive_flash1644.py`, `bin/job1644.sh`,
  `tasks/t1644-{on,off}.env`, fitted pictures `in/frames/ex4-{first,last}-z*.png`); change ledger entry 8643
  (undo: `tt-project/t1644/undo1644.sh yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08`, then
  `ttp machines change close 8643`).
- Route for the picture rows: neither yyz2-c21u08 nor yyz2-c31u02 has ffmpeg, so the measures run on blx04
  through `fasth3-cpu` on fetched frames, as task 1622 did (context gap for the hand-off).

## Running (detached from run 6254)
- lane1644: rc `tt-project/state/runs/6254/lane1644.rc`, log `lane1644.log` beside it. fl10-768x1344 rendered
  in one hold 08:00:04-08:04:37 EST (rc 0), small files here 08:07 EST. From 08:04 EST the lock of
  yyz2-c21u08 is held by task 1634 (detached job clips1634d); the chain waits for it, then fl15-768x1344,
  fl10-1536x672, fl15-1536x672. Last line when over: `LANE1644 DONE rc=<n>`.
- fetch1644: rc `tt-project/state/runs/6254/fetch1644.rc` (lossless frames, takes the lane's lock too).
  Last line: `FETCH1644 DONE rc=<n>`.
- post1644: rc `tt-project/state/runs/6254/post1644.rc`, log `post1644.log`. Quick read a cell when
  `<cell>.small` is there (`post/quick/<cell>/`), `qual1644.sh` a cell and seed when `<cell>.fetched` is
  there (`post/s<seed>/<cell>.qual`), then `sbs1644.sh`, the quick read on raw exports (`post/quickraw/`),
  one fasth3-score list (`post/vb1644.list`, logs `post/vb/`). Last line: `POST1644 DONE rc=<n>`.

## Results so far
- fl10-768x1344, first read on the driver mp4s (`/home/smarton/fasth3/data/t1644/post/quick/fl10-768x1344/QUICK.txt`),
  all three seeds valid (rung 82688 off / 77824 on, start noise equal across arms):

      seed arm  kept_50 kept_100 kept_min  call_s  luma at 0, 60, 120, 240, 242
      s44 off    0.645    0.991    0.633  17.651  125.1 117.1 121.9 123.2 124.4
      s44 on     0.212    0.991    0.212  16.558  124.8 115.1 123.3 123.3 124.9
      s42 off    0.753    0.991    0.735  17.606  125.0 121.6 117.5 123.2 123.8
      s42 on     0.747    0.991    0.747  16.507  125.0 118.5 117.4 123.2 123.7
      s43 off    0.719    0.991    0.719  17.324  125.1 122.2 118.5 122.7 124.4
      s43 on     0.752    0.991    0.741  15.861  125.1 122.6 117.2 122.4 124.5

  Host load (1 min) on the lane: s42 35.3 / 35.3, s43 32.3 off / 31.9 on, s44 43.2 off / 37.2 on.
  Stills by eye (`sheet-s42.png`, `sheet-s43.png` there; seed 44 `data/t1644/tmp/quicktest/sheet-s44.png`):
  seed 44 ON swaps the sign wall for flower shelves at frames 60-182, OFF keeps it; seeds 42 and 43 keep
  the sign wall in both arms (a different take in each arm: the rabbit comes in at another frame).
  Count: 1 of 3 seeds (44) repaints with the rung on while rung off holds.
  `ROWS fl10-768x1344:` note sent 08:10 EST.
- Records read (step 5, records only): no author-branch (pshah/hyperflow-flash) clip exists at 15 s 1536x672
  or 15 s 768x1344, nor at these two canvases at any length. All author-branch Flash clips on record are
  1344x768 (`/home/smarton/fasth3/private/flash/timings/ROWS-author.md` lines 24-26 for 15 s;
  `tt-project/t1624/NOTES.md:7`; `/home/smarton/fasth3/data/t1642/out/flasha-r1/`). No record of one tried
  and failed.
- pid 4033705 (update of 08:02 EST): looked at 08:07 EST. It is an ssh connection master to yyz2-c21u08
  (`ssh -o ControlMaster=auto ... -fN yyz2-c21u08`, ControlPersist 600), not a chain or watcher; the open
  chains to that lane go through it and it ends 10 min after its last session. Left alone.

## Folders this task writes to
- blx04: `tt-project/t1644/` (tracked), `/home/smarton/fasth3/data/t1644/out`, `.../post` (quick/, quickraw/, s42/, s43/, vb/), `.../tmp` (quicktest/),
  `/home/smarton/fasth3/private/flash/firstlast-rung-shapes/{s42,s43}/` and TABLE.txt there (new section).
- yyz2-c21u08: `/mnt/raid/smarton/fasth3-c21u08/{in,bin,tasks}` (the files above) and
  `out/flash{on,off}-t1644-fl1?-*`.

- 08:20 EST: fl15-768x1344 rendered (hold rc 0, 08:18 EST, small files here); fl10-768x1344 frames here
  08:15 EST, seed 42 lossless rows done 08:18 EST: 18 judged, 16 in, 1 tolerated, 1 OUT (bg swim ratio_own
  1.124 against the 1.10 line; kept_min 0.736 off / 0.747 on holds; held frames 21 % off / 23 % on in both
  arms). Seed 44 for comparison: 9 in, 2 tolerated, 7 OUT. To judge at the wake with seed 43 and by eye.
- Table for three seeds: `python_env/bin/python -I tt-project/t1644/table1644.py --out <file>` (commit
  6658cfdf6442): per shape validity, every rule line per seed (marks read from each seed's QUAL file, as
  table1622.py does; no mean judged), seconds with host load, kept and luma rows, VBench; prints
  `not there yet` for missing inputs; its seed-44 column matches `tt-project/t1622/TABLE-1622.txt` (120
  values and marks, 0 differ). Test outputs in `/home/smarton/fasth3/data/t1644/tmp/` (TABLE-test.txt,
  TABLE-now.txt, check1644.py, TABLE-fake3.txt, fake/).

## Run 6286 (started 09:11 EST 12-09, 120 min wall; third compaction at 09:27 EST)
- Update 08:20 EST: tenth cell `wide-10s-768x1344`: a second look at 10 s 768x1344 over nine seeds (44, 42, 43,
  45-50) by `RULE-fl10-768x1344-wide.txt` (commit 9271588fa09a, before any new clip); scripts `wide1644.sh`,
  `lanehold1644w.sh`, `quick1644.py` (commit 4b8ead98bf08). Note `ROWS fl10-768x1344-wide:` with the per-seed
  table, the two counts and the verdict by the rule; this task queues nothing from it.
- pid 4033705 (updates 08:02 and 09:14 EST): second look 09:17 EST, note sent. The harness's shared ssh
  connection master to yyz2-c21u08 (ControlPersist 600), not a `ttp detach` job; the lane chains need it; left running.
- Three-seed table complete (all 12 cell x seed pairs valid): `/home/smarton/fasth3/data/t1644/tmp/TABLE-3seed.txt`
  (393 lines, `python_env/bin/python -I tt-project/t1644/table1644.py --out <file>`). Rule lines OUT per seed (s44 | s42 | s43):
  - fl10-768x1344: 7 | 1 | 5 of 18. bg swim ratio 3.862 | 1.124 | 1.910 (line 1.10: OUT 3 of 3); kept_min off/on
    0.634/0.212 | 0.736/0.747 | 0.719/0.741 (repaint 1 of 3, seed 44). Seconds a call off/on 17.65/16.56, 17.61/16.51, 17.32/15.86.
  - fl10-1536x672: 1 | 2 | 0 of 18. swim ratio 1.223 | 1.149 | 1.100 (OUT 2 of 3); kept_min equal; PSNR 26-28.6 dB;
    seconds 16.89/15.58, 16.84/15.51, 16.50/15.28.
  - fl15-768x1344: 3 | 3 | 2 of 17; every background line in on 3 of 3; both arms cut to another scene on all three
    seeds (kept_min off/on 0.040/0.132, 0.048/0.037, 0.118/0.101); seconds 31.26/29.32, 31.67/29.81, 30.94/29.06.
  - fl15-1536x672: 2 | 7 | 5 of 17-18; swim ratio 1.028 | 1.134 | 0.951; kept_min 0.745-0.780 both arms (no cut);
    darkening f120 - f0 off/on -36.7/-37.4 | -2.3/-2.0 | -8.1/-5.3; seconds 30.29/28.31, 30.15/28.20, 29.74/27.81.
- The look rule A6 asks: `swimmap1644.py` / `swimmap1644.sh` (time-average of each arm's difference panel over each
  quarter of the clip; maps `/home/smarton/fasth3/data/t1644/post/swim/<cell>-s<seed>.png`). Read with the stills
  sheets `post/quickraw/<cell>/sheet-s<seed>.png` (two subagents, pictures only):
  - fl10-768x1344: s44 ON repaints (flower shelves at stills 60-182), OFF holds; s42 both alike, no background glow in
    either arm; s43 both alike in the stills, one faint lit band left of the hedgehog reaching the frame edge in ON's
    third quarter only (stills do not show what it is).
  - fl10-1536x672: all three seeds both alike, no background glow in either arm, no repaint.
  - fl15-768x1344: all three seeds both arms cut to another scene (about stills 90/135 to 316) and come back at 361.
  - fl15-1536x672: all three seeds both alike, no repaint; s44 middle stills darker in both arms; s42, s43 no darkening seen.
- Nine-seed chain: try 1 (`wide1644`, 09:13 EST) rc 6, no clip: my driver's seed list stopped at 45
  (`AssertionError: unknown clip ...-s46`); fixed in commit 679f12bb45bd, restaged on the lane (sha256 faf536dcd8d1ca7f).
  Try 2 (`wide1644b`, lock got 09:21 EST): ON job t1644-on-w142152 rendered warm-up, s45, s46, s47, then
  `Fatal Python error: Bus error` at forward 3 of 6 of seed 48 (09:24:32 EST, `pipeline_minimax_h3.py:5138 in _denoise`),
  hung until the timeout's kill (rc 137 after 330 s), chain rc 6. Lane read after it (read-only): 32 chips on lspci,
  33 device nodes, 362 G memory available, /dev/shm empty, host load (1 min) 283 at 09:27 EST (task 1542's CPU
  reference render at 19 cores and task 1634's packing on the same host). Kernel log not readable to us. Cause of the
  bus error not known. ON clips s45-s47 are on the lane (`out/flashon-t1644-fl10-768x1344/`); a rerun skips them.
- Try 3 (`wide1644c`, 09:29 EST): rc 6 in 0.5 s, no clip. First error line: `RuntimeError: Query mappings failed on
  device 0 (0000:01:00.0): No such device`. Task 1633's job d66-142844-1 (09:28 EST) failed there with the same line.
  So chip 0 of yyz2-c21u08 does not open since the bus error of try 2 (about 09:25 EST). Read-only look at 09:33 EST:
  lspci 32 chips, 33 device nodes, chip 0's link 32 GT/s x1, enable=1, driver bound. Nothing reset. Told: coordinator
  (high notify, 09:39 EST) and Quad, the box's recovery owner (note 5dbdfec43c56b0e1). A reboot would end task 1542's
  CPU render on that host: not asked by this task. No further try on yyz2-c21u08.
- Code read (origin/ltx-rt `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py`): `_request_ladder(self,
  keyframe_anchors, seq_len)` gives the floor rungs `FLASH_TABLE_FLOOR_RUNGS = {("t2va", 4, 8): (77824, 113664)}` to
  every first + last request whatever its canvas (comment: measured at 1344x768). Smallest change to name (not made):
  pass the request's canvas to `_request_ladder` and let a first + last request use a floor rung only on the canvases
  it was measured on. Cost = OFF - ON seconds a call: 10 s 768x1344 +1.09/+1.10/+1.46 (mean +1.22 s), 10 s 1536x672
  +1.32/+1.34/+1.22 (+1.29 s), 15 s 768x1344 about +1.89 s, 15 s 1536x672 about +1.96 s.
- Nine-seed look moves to lane yyz2-d30u08 (`/mnt/raid/smarton/fasth3-d30u08`, READY, tree-b3c81d4fdda5 with
  build-a29b7b89691c, Flash weights; cache leaves there were built for 10 s 1344x768 only): the scripts take
  `LANE1644_BOX` and `LANE1644_DIR`. Seeds 45-50 both arms are rendered afresh there (both arms of a seed on one box).

## Next step
1. Nine-seed chain on yyz2-d30u08: stage (`in/drive_flash1644.py`, `bin/job1644.sh`, `tasks/t1644-{on,off}.env`,
   `in/frames/ex4-{first,last}-z768x1344.png`), ledger entry for that box, then
   `LANE1644_BOX=yyz2-d30u08 LANE1644_DIR=/mnt/raid/smarton/fasth3-d30u08 ttp detach wide1644d --idle-ok "waits on
   the yyz2-d30u08 lock" -- bash tt-project/t1644/wide1644.sh` (rc file `tt-project/state/runs/<run>/wide1644d.rc`,
   last log line `WIDE1644 DONE rc=<n>`). When over: read `/home/smarton/fasth3/data/t1644/post/wide/QUICK.txt` and
   `sheet-s<seed>.png` there, check rung and noise, count repaints per arm by the committed rule, send
   `ROWS fl10-768x1344-wide:`. If it cannot run there in this run: hand off waiting on its rc file, or name the
   follow-up.
2. Three-seed verdicts per shape (draft in this file's results above), TABLE.txt new section in place
   (`/home/smarton/fasth3/private/flash/firstlast-rung-shapes/TABLE.txt`) + tracked copy `tt-project/t1644/TABLE-1644.txt`,
   final `ROWS` note (say plainly: the swim-ratio line is OUT on 3 of 3 seeds at 10 s 768x1344 and 2 of 3 at
   10 s 1536x672, which the 08:10 EST note did not count; the eye sees a repaint at seed 44 only).
3. Close-out after the chain: `tt-project/t1644/undo1644.sh yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08`,
   `ttp machines change close 8643` (and the same for yyz2-d30u08's entry), remove `/tmp/t1644-flash.py`,
   `ttp obligation receipt o569`, `tp-commit --check`, result.json (ten cells, message for chat c3897f6, no_push,
   every folder incl. `data/t1644/tmp` and `post/swim`, `post/wide`, the pid 4033705 line, context gaps: no ffmpeg on
   the spec's CPU route; first wide try lost to my seed list; the bus error and chip 0 of yyz2-c21u08).

## Run 6286, 09:40 EST 12-09: the nine-seed look moved to yyz2-d30u08 (try 4, chain `wide1644d`)

- Staged on yyz2-d30u08 `/mnt/raid/smarton/fasth3-d30u08`: `in/drive_flash1644.py` (faf536dcd8d1ca7f), `bin/job1644.sh`
  (9ee46d21d5d28023; it knows both hosts), `tasks/t1644-{on,off}.env`, `in/frames/ex4-{first,last}-z768x1344.png`
  (5d26437ea984cd91, 431974964a395c95; copies in `/home/smarton/fasth3/data/t1644/tmp/frames/`). Ledger entry 8699
  (undo: `undo1644.sh yyz2-d30u08 /mnt/raid/smarton/fasth3-d30u08` plus rm of the two pictures; then
  `ttp machines change close 8699`). Entry 8643 is yyz2-c21u08's.
- Launched 09:40 EST: `LANE1644_BOX=yyz2-d30u08 LANE1644_DIR=/mnt/raid/smarton/fasth3-d30u08 ttp detach wide1644d ...`;
  log and rc: `tt-project/state/runs/6286/wide1644d.{log,rc}`; last log line `WIDE1644 DONE rc=<n>`.
  Seeds 45-50 both arms render there; seeds 44, 42, 43 are on record from yyz2-c21u08.
  Risk: d30u08's cache leaves were built for 10 s 1344x768 only, so the first jobs may return rc 7 (resent, max 4).
- When rc 0: read `/home/smarton/fasth3/data/t1644/post/wide/QUICK.txt` and `sheet-s<seed>.png`, count repaints per arm
  by `RULE-fl10-768x1344-wide.txt`, send `ROWS fl10-768x1344-wide:`. Queue nothing.
- Wait check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/6286/wide1644d.rc`.
- Meanwhile: three-seed verdicts, TABLE.txt section, tracked copy `TABLE-1644.txt`, final ROWS note (Next step 2 above).

## Run 6286, 09:46 EST 12-09: state after the 6th compaction

Done and on disk:
- Three-seed section of TABLE.txt (in place, 665 lines; tracked copy `TABLE-1644.txt`): verdict per shape, the
  named code change with its seconds, both-arm defects, seconds split, the look, the rows.
- Seconds split: `/home/smarton/fasth3/data/t1644/tmp/RECONCILE.txt`.
- Coordinator update of 09:43 EST taken: yyz2-c21u08 is Quad's until its hand-back note (no job of ours there);
  the nine-seed look stays on yyz2-d30u08; past a 30-minute wait (10:10 EST) it moves to blx04's broker with an
  own copy of `tt-project/harness/templates/blx04-submit.sh` (FASTH3_BLX04_REASON set, one job, preemptable,
  at most 600 s), never holding one lane's lock while queueing on another.

Waiting:
- Chain `wide1644d` (run folder 6286) has not started its command: `ttp detach` waits at blx04's occupancy gate
  (a live stream of sulphur's holds blx04), then on yyz2-d30u08's lock (tasks #1648, #1633, #1649 queue there).

Exact next steps:
1. Final three-seed `ROWS` note with the per-shape verdicts; `ttp obligation progress o569`.
2. One look at `tt-project/state/runs/6286/wide1644d.log`; rc 0: read `post/wide/QUICK.txt` and the sheets,
   count repaints per arm by `RULE-fl10-768x1344-wide.txt`, send `ROWS fl10-768x1344-wide:`, add part F to TABLE.txt.
3. Close-out: ledger 8643 is Quad's box now: no ssh of ours there until the hand-back (leave the entry open,
   say so); ledger 8699 after the chain; delete `/tmp/t1644-flash.py`; `tp-commit --check`; result.json.

## Run 6286, 09:52 EST 12-09: state after the 7th compaction

- Three-seed work: done and reported (TABLE.txt section 2, ROWS note sent 09:45 EST, o569 progress recorded).
- Nine-seed look (update of 08:20 EST), moved to yyz2-d30u08 (update of 09:43 EST; yyz2-c21u08 is Quad's until its hand-back):
  - wide1644d (default step `test`) never started: it waited at blx04's occupancy gate. Stopped by name
    (`ttp detach --stop wide1644d`); it had started nothing.
  - wide1644e (09:47 EST): render + fetch only (`WIDE1644_QUICK=0`), `ttp detach --step none --idle-ok ... wide1644e -- ...`
    (options go BEFORE the job name). Got the lane hold about 09:47 EST: ON arm seeds 45-50 ended 09:50 EST after 173 s, rc 0;
    OFF arm started 09:50 EST in the same hold.
  - wide1644q (09:49 EST): `wideq1644.sh <wide1644e.rc>`: waits for that rc file, then for blx04's stream gate
    (`ttp occupancy blx04 --step test`, at most 45 min), then runs the quick read through fasth3-cpu to
    `/home/smarton/fasth3/data/t1644/post/wide/QUICK.txt` (+ quick.log, sheet-s<seed>.png). Last line `WIDEQ1644 DONE rc=<n>`.
  - Wait check for the hand-off: `tt-project/t1644/probe1644.sh` (commit 5f47cd432d86).
- Hand-off writer: `python3 -I /home/smarton/fasth3/data/t1644/tmp/mkresult.py <waiting|done> [wide.json]` writes
  `tt-project/state/runs/6286/result.json` (all ten cells, the chat message, folders, pid 4033705 line).
- Next steps, in order:
  1. wide1644q.rc 0: read `post/wide/QUICK.txt` (small) and the nine sheets (a subagent: per seed and arm, is the background
     another one than the start?); check rung 77824 on / 82688 off and equal noise sha256 per seed; count repaints per arm by
     `RULE-fl10-768x1344-wide.txt`; send `ROWS fl10-768x1344-wide:` (per-seed table with the box each seed ran on: 44, 42, 43 on
     yyz2-c21u08, 45-50 on yyz2-d30u08; the two counts; the verdict; queue nothing); fill part F of TABLE.txt and
     `TABLE-1644.txt` (tp-commit); undo and close ledger 8699; `ttp obligation receipt o569`; result.json `done`.
  2. wide1644q.rc 75: blx04's stream gate ran out: run `bash tt-project/t1644/wide1644.sh` (quick read only) when
     `ttp occupancy blx04 --step test` passes.
  3. Another rc: quote the first error line and the last 20 lines of wide1644e.log before naming a cause.
- Ledger: 8643 (yyz2-c21u08) stays open while Quad holds the box; 8699 (yyz2-d30u08) closes after the fetch.

## Run 6286, 10:00 EST 12-09: the nine-seed look is done; the task is finished

- Correction (coordinator's update of 09:55 EST, Quad's note 9d2ee4870e041b6f): the bus error and the unmapped chip 0 on
  yyz2-c21u08 came from three chip resets a Quad CPU test shard issued at 09:24-09:26 EST while my job held the chips; the
  host load of 283 noted above was not the cause, and it was not a box fault. The box is usable again since 09:46 EST.
- wide1644e: seeds 45-50 on yyz2-d30u08, both arms in one lock hold (on 173 s, off 179 s, rc 0, 09:47-09:53 EST), fetched.
  wide1644q: quick read done 09:55 EST (`/home/smarton/fasth3/data/t1644/post/wide/QUICK.txt`, quick.json, nine sheets).
- Result (all nine seeds valid): repaint (kept_min < 0.40 and another background on the sheet) with the rung on at seeds 44
  and 49 (2 of 9), with it off at seed 49 (1 of 9). Seed 49 cuts to another scene in both arms. By
  `RULE-fl10-768x1344-wide.txt` the rung stays at 10 s 768x1344. Nothing queued: the coordinator decides the key.
- Sent: `ROWS fl10-768x1344-wide:` at 09:57 EST. Table: part F of TABLE.txt and of `TABLE-1644.txt` (commit 8aff9fe3e485).
  Counting script `widerows1644.py` (commit 2404bae68368), looks in `/home/smarton/fasth3/data/t1644/tmp/looks-wide.json`.
- Clean-up: the ledger undos ran on both lanes (clips, driver, job script and env files removed; the two fitted pictures on
  yyz2-d30u08 too); entries 8699 and 8643 closed 09:59 EST. Left on the lanes: the small job logs under `jobs/t1644-*`.
- Nothing of this task runs anywhere now. Hand-off: result.json `done` through `tmp/mkresult.py done tmp/wide.json`.
