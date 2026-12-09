# Task 1655 notes (Flash first + last: the author's branch at 768x1344 and 1536x672)

Times are EST (America/Toronto), 2026-12-09.

## Done
- 10:2x: first note to sulphur sent before any render: note id c1126ed2517bf35e.
- Card read (cell card-read): the Flash card names 5.2 to 15 s (124-362 frames) at 24 fps, "1344x768 by default", and
  first + last keyframes (`fl2va`). The author's README: height and width in multiples of 32, 768 on the short edge,
  the canvas follows the picture's ratio. Neither names portrait 768x1344 or 1536x672 for Flash; the author's tree
  tests Flash only at 768x1344 (H x W) and its policy.py allows any canvas in multiples of 32 up to that area, ratio
  1:4 to 4:1. So: length and first + last are named; these two canvases are inside the limits, not named, not tested.
- Rule: `RULE-author-shapes.txt`, commit f08d3c956644, before any new author clip. Never rewrite it.
- Found on record: task 1642's job 476 already rendered the author's branch at 15 s seed 44 on both canvases, valid,
  same noise (`tt-project/t1642/rows-fl15.txt`): 1536x672 author lowest mean Y 96.2 from 130.3 (fall 34.1; ours 37);
  768x1344 author kept_min 0.128 (ours 0.040 off, 0.132 on). By the rule: defects a and b at seed 44 are the model's
  own on this hardware. Those clips are reused, not rendered again. (The spec said no author clip existed there.)
- Lane route tried and dropped: yyz2-c21u08 and yyz2-d30u08 were both held at 10:3x; the author's tree needs 151 G of
  converted leaves and a 7 G kernel cache: no copy in 15 minutes. The job goes to blx04.
- Scripts written here: `drive_flash1655.py` (task 1642's driver, seed 49 allowed), `runfl1655.sh` (task 1642's run
  script, clips to `/home/smarton/fasth3/data/t1655/out/<label>/`), `blx04-submit.sh` (template), `chain1655.sh`.

## The job
- Plan, label `flasha-t1655`, one job of 600 s at most:
  `ex4s-z768x1344-n243-f6-e-s49,ex4s-z768x1344-n362-f6-e-s42,ex4s-z768x1344-n362-f6-e-s43,ex4s-z1536x672-n362-f6-e-s43,ex4s-z1536x672-n362-f6-e-s42`
- Launch: `ttp detach chain1655 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1655/chain1655.sh chain1655 flasha-t1655 <plan>`
- Chain log `/home/smarton/fasth3/data/t1655/chain/chain1655.log`; post log `.../chain1655.post.log`.
- Our noise (video sha256, first 16): s49 10 s 768x1344 cf778d647fa349fc; 15 s 768x1344 s42 cfa7c8d6e55dab39,
  s43 7e7523a4f1c3a9e6; 15 s 1536x672 s42 b11375938b06f5a8, s43 0c00fea7c7b461d8.
- Ours: json, mp4, lossless frames and raw exports exist for the 15 s clips of seeds 42 and 43 (both canvases, both
  arms). The 10 s seed 49 clips have json and mp4 only: that cell is read on the driver's mp4s on both sides.

## State
- 10:35: `post1655.sh` written and self-tested on one of our own clips posing as the author's (15 s 768x1344 seed 42:
  rows, stills and pairs came out; our rung-on kept_min 0.037, rung off 0.048).
- 10:35: input check ok, collect-only ok, lint rc 0, blx04 broker up, no live stream. Chain launched:
  `ttp detach --step none --idle-ok "waits on the blx04 broker" chain1655 -- bash tt-project/t1655/chain1655.sh chain1655 flasha-t1655 <plan>`
  rc file `tt-project/state/runs/6307/chain1655.rc`; the first submit was held by the harness's broker-update hold
  (180 s with no FastH3 job on blx04), chain_job tries again every 120 s.

## Next step
1. When the chain has ended (`ttp detach --check tt-project/state/runs/6307/chain1655.rc`; or read
   `/home/smarton/fasth3/data/t1655/chain/chain1655.log` and `chain1655.post.rc`): the clips are in
   `/home/smarton/fasth3/data/t1655/out/flasha-t1655/`, the rows in
   `/home/smarton/fasth3/private/flash/firstlast-rung-shapes/author/rows-author.txt` with stills and pairs beside it.
   If the post step did not run or failed: `FL_A=flasha-t1655 bash tt-project/t1655/post1655.sh <plan>`.
2. Look at each stills sheet BEFORE the numbers, then apply `RULE-author-shapes.txt` per defect and seed.
3. `ttp note "FIRST: ..."` when the first author clip is read.
4. Write `/home/smarton/fasth3/private/flash/firstlast-rung-shapes/AUTHOR-SHAPES.txt` (card read, the seed-44 rows of
   `tt-project/t1642/rows-fl15.txt`, the new rows, verdict per defect, shapes list), copy rows-author.txt into this
   folder and commit it.
5. Second note to sulphur (offer / offer with the known limit / do not offer per shape), `ttp obligation receipt o569`,
   result.json with the chat message, both note ids, `no_push`.
6. If a defect reads as ours: step 5 of the spec (first setup difference, a follow-up; no fix built here).
