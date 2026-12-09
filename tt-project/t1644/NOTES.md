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

## Next step
Handed off `waiting` on post1644's end (`ttp detach --check tt-project/state/runs/6254/post1644.rc`).
On the wake:
1. Last lines and rc files of lane1644, fetch1644, post1644 (a failed job: last 20 log lines and first
   error line before any cause). Each cell valid only with the expected rung per arm and equal noise.
2. Rows per seed and shape by the rule file: `.../firstlast-rung-shapes/s<seed>/QUAL-<cell>.txt`; look at the
   pairs and difference videos (stills) before quoting numbers; 1280 px portrait pairs; VBench rows from
   `post/vb/`; seconds a call with host load, reconcile and gap lines.
3. Both 15 s shapes per seed and arm: luma at 0, 60, 120, 240, last and scene cut (kept_min, stills) from
   `post/quick/<cell>/QUICK.txt` and `post/quickraw/`.
4. Verdict per shape alone (2 of 3 seeds repaint or swim: name the smallest code change and its seconds,
   as a follow-up only). TABLE.txt new section in place + tracked copy here. Final `ROWS` note.
5. `undo1644.sh yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08`, `ttp machines change close 8643`,
   `ttp obligation receipt o569`, `tp-commit --check`, result.json (nine cells, message for chat c3897f6,
   no_push, every folder, the pid 4033705 line, context gap: no ffmpeg on the spec's CPU route).
