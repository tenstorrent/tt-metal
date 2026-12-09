# t1644: Flash first + last rungs, seeds 42 and 43 (continues task 1622)

Run 6254 started 07:38 EST 2026-12-09. Order o569. no_push: renders, rows and notes only.

## What is asked (spec + coordinator update of 07:47 EST, the update wins)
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
- cells: render-10s-768x1344, render-10s-1536x672, render-15s-768x1344, render-15s-1536x672, rows, pairs,
  verdicts, both-arm-defects, note-serving.

## Done
- 07:45 EST: read task 1622's result (`tt-project/state/runs/6243/result.json`) and the rule file.
- 07:47 EST: update acked (`ttp note "update: ..."`); reply to sulphur filed (note 346db8df3bbad024): cell note-serving done.
- `drive_flash1644.py`: copy of task 1622's driver; `@` in the picture paths stands for the canvas, so
  one job (one model load) renders several canvases. Compiles.
- `lane/job1644.sh`: box-side job (yyz2-c21u08 or yyz2-d30u08), any mix of z1536x672 / z768x1344 tokens.
  Call: `<T>/bin/job1644.sh flash <tag> <budget 150..570> <label> <plan> <env file under tasks/>`.
  Exits 0 done, 7 out of time (send again, done clips are skipped), 6 failed, 75 busy, 4 chips, 3 input, 2 call.
- `lane/t1644-on.env`, `lane/t1644-off.env` (tree-b3c81d4fdda5, build-a29b7b89691c; off adds the floor switch).

## Plan (chain lane1644.sh, lane yyz2-c21u08, labels flashon-t1644 / flashoff-t1644)
- Stage 1, one hold: ON job then OFF job, plan
  `wex4s-z768x1344-n243-f6-e-s42,ex4s-z768x1344-n243-f6-e-s42,ex4s-z768x1344-n243-f6-e-s43` (about 150 s an arm).
- Stage 2, one hold per arm (budget 570): 15 s 768x1344, 10 s 1536x672, 15 s 1536x672, seeds 42 and 43 each,
  a warm-up clip before each kind (about 360 s an arm).
- Fetch to `/home/smarton/fasth3/data/t1644/out/`. Measures: seeded copy of task 1622's qual script.
- Seed-44 timings on yyz2-c21u08 (load 37-47): model loaded 63 s after job start, warm-up clip 46 s,
  15 s clip about 31 s with save, 10 s clip about 18 s with save.

## State at 07:52 EST
- Nothing staged on a lane yet, no ledger entry, no chain launched.
- Lane locks at 07:50 EST: yyz2-c21u08 held by FastH3 task 1634 (0 waiting), d30u08 and d26u08 by Quad.
- On yyz2-c21u08 task 1622's staged driver, job script, env files and fitted frames are gone: stage
  `in/drive_flash1644.py`, `bin/job1644.sh` (+x), `tasks/t1644-{on,off}.env`,
  `in/frames/ex4-{first,last}-z{1536x672,768x1344}.png` (from `/home/smarton/fasth3/data/t1622/frames/`).

## Next step
Write `lane1644.sh` (+ hold script), `qual1644.sh`, `post1644.sh`; `bash -n`, `ttp killscan`; tp-commit; stage on
yyz2-c21u08 with a change-ledger entry; `ttp detach lane1644 ...`; `ttp obligation progress o569`; hand off waiting.
