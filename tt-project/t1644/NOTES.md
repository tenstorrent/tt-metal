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
- lane1644: rc `tt-project/state/runs/6254/lane1644.rc`, log `lane1644.log` beside it. First job started
  08:00:04 EST; fl10-768x1344 ON done 08:02:17 EST (135 s, rc 0), OFF started 08:02:21 EST.
- fetch1644: rc `tt-project/state/runs/6254/fetch1644.rc`.
- post1644 (to launch): quick read a cell when `<cell>.small` is there, `qual1644.sh` a cell and seed when
  `<cell>.fetched` is there, then 1280 px pairs and one fasth3-score list.

## Folders this task writes to
- blx04: `tt-project/t1644/` (tracked), `/home/smarton/fasth3/data/t1644/{out,post,tmp}`,
  `/home/smarton/fasth3/private/flash/firstlast-rung-shapes/{s42,s43}/` and TABLE.txt there (new section).
- yyz2-c21u08: `/mnt/raid/smarton/fasth3-c21u08/{in,bin,tasks}` (the files above) and
  `out/flash{on,off}-t1644-fl1?-*`.

## Next step
1. When `/home/smarton/fasth3/data/t1644/out/fl10-768x1344.small` exists: quick read
   (`fasth3-cpu python -I tt-project/t1644/quick1644.py fl10-768x1344 mp4 /home/smarton/fasth3/data/t1644/post/quick/fl10-768x1344`),
   look at `sheet-s4{2,3,4}.png`, write the `ROWS fl10-768x1344:` note (mp4 basis; the lossless rows follow).
2. Write and launch `post1644.sh`; hand off `waiting` on its end (wake_tier standard).
3. On the wake: rows by the rule file per seed, pairs looked at, VBench, both-arm defects at 15 s, records
   read for author-branch clips, verdict per shape, TABLE.txt section, final ROWS note, undo + close 8643,
   pid 4033705 look, `ttp obligation receipt o569`, result.json.
