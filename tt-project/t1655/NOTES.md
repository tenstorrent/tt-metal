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

## Done in run 6323 (all times EST, 12-09)
- Chain ended rc 0: blx04 broker job 480 (10:40-10:45), 5 of 5 clips valid, same noise sha256 as ours; `post1655.sh`
  rc 0 at 10:48. Stills read before the numbers on all five sheets; they agree with the rows.
- `FIRST:` note in the progress at 10:50.
- Verdict by RULE-author-shapes.txt (commit f08d3c956644):
  a 15 s 768x1344: the model's own on this hardware, 3 of 3 seeds (author kept_min 0.128 s44 from task 1642's
    job 476, 0.051 s42, 0.077 s43; ours 0.04-0.13). By eye the author's clip holds to frame 120 and has lost the
    sign wall at 240; ours has lost it at 120.
  b 15 s 1536x672: the model's own on this hardware at seed 44 (author fall 34.1, ours 39.1 / 39.9). Seeds 43, 42:
    author 5.0, 4.5; ours 10.0 / 7.8 and 4.8 / 4.8. Scene holds on 3 of 3 in both trees.
  c 10 s 768x1344 seed 49: OURS (author kept_min 0.673; ours 0.203 off, 0.095 on). One seed.
- Spec step 5 for c, records only: pictures (sha256 equal on blx04 and on yyz2-d30u08), noise, step grid, sigmas,
  shifts 12.0 / 3.0, forwards, canvas, latent shape, weights digest and form are equal. First difference: token
  handling. Author: dynamic_length true, encoder_dynamic_length true, bucket_denoise false, agmm_mode BALANCED.
  Ours as served: MINIMAX_H3_DYNAMIC_LENGTH=0, bucket_denoise true (bucket 82688 off / 77824 on), agmm_mode not set.
  Behind it: LTX_TRACED=1, H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0, the tree, the box. No arm rendered: which one
  tips seed 49 is not known. Follow-up proposed in result.json (one job, one switch at a time, first dynamic length).
- Table: /home/smarton/fasth3/private/flash/firstlast-rung-shapes/AUTHOR-SHAPES.txt (copy in this folder, with
  rows-author.txt). Pairs and stills: author/ beside the table.
- Notes to sulphur: first c1126ed2517bf35e; second 4b0463ce647f1b00 (reply to f8c53aaaeceec015, text in
  note2-sulphur.txt): 15 s 768x1344 do not offer; 15 s 1536x672 and 10 s 768x1344 offer with the known limit.
- blx04 change ledger entry #8720 for /home/smarton/fasth3/data/t1655 (2.9 G, ends 12-23).
- Nothing of this task runs or waits on the blx04 broker.

## Next step
None in this task. The cause search for seed 49 is the follow-up in result.json.
