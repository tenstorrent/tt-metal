# t1605 notes (one table: HyperFlow 8-step arms beside Flash and the Console LightX2V row)

## Done (run 6067, 02:05 EST 12-09)
- Step 1: records-only table /home/smarton/fasth3/private/sol-vs-flash/TABLE-first-records-only.txt, FIRST note sent,
  `ttp obligation progress o639` recorded.
- Sources: task 1586 (8-step arms, jobs 368/370, blx04, load 34-65), task 1574 (Flash served 14.73 s job 366, author's
  length 14.34 s job 371), task 1474 QUAL (Flash flicker seed 44), task 1577 (Flash camera slide), console-compare.

## State of boxes at 02:03 EST
- No lane has a READY file. yyz2-d30u08 lock held by Quad task 15399 since 01:13 EST, 1 waiting.
- blx04 resource paused for users' queued jobs until 02:20 EST or the serving project's note; host load 31-44, so no
  seconds row under load 16 can come from it.

## Missing cells (need device): batch plan
- HF8 arms S (as served), L (low-res 2), A (Sol): 1 warm + text `hmos` seeds 42,44 + start picture `hex4s` seeds 42,44.
- Flash served (76800) and author's length (73728, head d055588528e0 or T1488_LADDER=73728,75776 +
  MINIMAX_H3_AGMM_TABLE_FLOOR=0): same clips and seeds.
- 3-4 jobs of at most 600 s, about 30-40 box-minutes, both models on one box in one chain.
- Scripts to copy: tt-project/t1586/{run1586.sh,drive1586.py,spec-a.txt,chain1586.sh,blx04-submit.sh},
  tt-project/t1574/{run1574.sh,spec-x1.txt}, tt-project/t1526/drive_flash1526.py.

## Next step
See the end of this file (updated at each checkpoint).

## 02:10 EST: CPU measure job from clips on record (no device)
- `measure1605.py` runs detached (run 6067: log `tt-project/state/runs/6067/measure1605.log`, rc `.rc` beside it).
  It makes the one encode (crf 17) of the lossless frames of jobs 368/370 (8-step, tree 632e733c6260) and
  366/377 (Flash served / author's length, tree ba296b215de6), first.py rows, colour-over-difference clips,
  pairs against the 8-step as served and bgstab rows. Cache: `/home/smarton/fasth3/data/t1605/rows.json`;
  clips and pairs: `/home/smarton/fasth3/private/sol-vs-flash/{clips,pairs}`. A rerun skips what exists.
- Box state: no lane READY (yyz2-d30u08 held by Quad, set-up task 1588 unfinished); blx04 paused until 02:20 EST
  and at host load 31-44, so no seconds row under load 16 can be taken now.
- Next step: read rows.json, write `/home/smarton/fasth3/private/sol-vs-flash/TABLE.txt`, hand off done with the
  table as the chat message and a `continue:` follow-up for the quiet-box seconds batch on a READY lane.

## 02:14 EST 12-09 (run 6067)
- Fixed the author's-length mapping: Flash at the author's lengths is text 73728 (`flashon-x1574t`, job 371) and start
  picture 75776 (`flashld-t1574`, job 351). Job 377 (`flashld-s1574b2`, 74752 / 76288) is task 1574's spread arm; its rows
  stay in rows.json as `flash-spread/*`, its private files are renamed `flash-spread-*`. The step-1 table's "76288" is wrong.
- Detached, run 6067: `measure1605b` (phases 1-2 done, 8 pairs made; bgstab phase running), `vb1605` (12 text clips on
  yyz2-c31u02 through fasth3-score --list /home/smarton/fasth3/data/t1605/vb.list; VB lines in /home/smarton/fasth3/data/t1605/vb/*.log).
- Seconds with stage split: 8-step arms from /home/smarton/fasth3/private/h3-warm-seconds/SPLIT-hyperflow.txt (task 1586);
  Flash from /home/smarton/fasth3/data/t1526/tip1574/TIME-1574.txt (served text 14.73 = enc 0.07 + f1 2.19 + 5 x 2.11 +
  audio 0.06 + decode 1.79 + residue 0.09; 73728 text 14.34 = 0.07 + 2.13 + 5 x 2.04 + 0.06 + 1.79 + 0.08).
- No lane READY at 02:10 EST, blx04 paused and at load 33-43: no quiet-box seconds batch started.
- Next: read rows.json (flash-authorlen pic rows, bg), write /home/smarton/fasth3/private/sol-vs-flash/TABLE.txt, ROWS note,
  obligation receipt, result.json with the table as `message`; follow-up `continue:` for the quiet-box seconds batch.

## 02:20 EST 12-09 (run 6067, after the 6th compaction)
- `measure1605b` ended rc 0 (36 rows, 12 background rows in /home/smarton/fasth3/data/t1605/rows.json). `psnr1605`
  (psnr1605.py) ended rc 0: /home/smarton/fasth3/data/t1605/psnr.json. `vb1605` at 8 of 12 clips at 02:18 EST.
- Background against the 8-step as served (ratio, line 1.10), start picture seed 44, mask 72%: low-res 1.03, Sol 1.29,
  Flash served 1.07, Flash 75776 1.09. Text clip: weak (mask 4% and 1.3%); Flash against the 8-step does not fit there
  (no_fit 58/58, a different scene from the same noise).
- PSNR / PCC against the 8-step as served: start picture s44 low-res 25.8 dB / 0.949, Sol 27.6 dB / 0.969; text s42
  low-res 13.0 / 0.28, Sol 21.3 / 0.885; text s43 low-res 14.1 / 0.33, Sol 20.4 / 0.843.
- Flash at 75776 (job 351, tree 14036f3c9c2f) seed 43 cuts to a close-up of the rabbit after about frame 144; its flicker
  4.46 / 3.94 measures that cut. Flash served (76800) seed 43 keeps the framing. Length or old tree: not known.
- Pair frames at frame 120 viewed (tmp/sheet/pair-*.png): Sol's difference panel shows speckle in the still area (flowers,
  sign); Flash's still area is clean.
- Next: VBench lines into the table once `vb1605.rc` exists, write TABLE.txt in the private folder, ROWS note, obligation
  receipt o639, result.json (`message` = table + three sentences); follow-up `continue:` for the quiet-box seconds batch.

## 02:25 EST 12-09: table written, hand-off
- VBench of the 12 text clips is in (`vb1605` rc 0, yyz2-c31u02, 506 s): /home/smarton/fasth3/data/t1605/vb.json.
  Text clip, mean of seeds 42 and 43, subject / background / imaging: 8-step served 0.892 / 0.944 / 0.645, low-res
  0.855 / 0.910 / 0.699, Sol 0.894 / 0.932 / 0.645, Flash served 0.879 / 0.906 / 0.687, Flash 73728 0.879 / 0.914 / 0.689.
- The table is /home/smarton/fasth3/private/sol-vs-flash/TABLE.txt (the step-1 table beside it is marked superseded).
- Low-res text pair viewed (frames 30, 100, 170, 235, seed 42): another street from the same noise, both sharp.
- No device job ran in this task: at 02:18 EST yyz2-d30u08 was held by Quad, yyz2-c21u08 by ttproject, yyz2-d26u08 had
  no READY file, blx04 was at load 45-48. Every seconds row is from jobs 351, 366, 368, 370, 371 at host load 34-66.
- Next step (the `continue:` follow-up): the quiet-box batch on a READY lane, both models in one chain on one tree:
  text-clip seconds of the five rows at host load 16 or less (seeds 42, 44), the 8-step arms on start-picture seeds 42
  and 43, Flash at 75776 on the head with seed 43 (does the cut repeat), 3-4 jobs of at most 600 s.

## 02:35 EST 12-09: coordinator's 02:27 EST update: luma row in, device batch handed on

- Update (turn 6083.3): one more row from records only (Flash under the authors' code on CPU beside our device clip, luma fit of
  dark.py), then the missing cells on the first READY lane.
- Row done, from task 1446's recorded `dark.txt` (`/home/smarton/fasth3/data/t1446/post-yyz2-d30u08-s44/dark.txt`; no rerun, no
  render): seed 44, 107 frames, 1344x768, 6 forwards, same noise. Authors' code on CPU (float32, yyz2-d30u08 host CPUs, 12-07):
  mean luma f0/f8/f24/f96 123.9/121.3/120.2/119.3, still pixels bright end -4.2/-4.6/-4.8. Device twin (blx04 job 638, tree
  4bf18ea1f153): 123.1/121.5/120.2/119.3, bright end -2.6/-3.1/-3.2. Dark end -1.0 to -1.3 in both. The darkening is the model's own.
- Written into `/home/smarton/fasth3/private/sol-vs-flash/TABLE.txt` (section FLASH'S DARKENING), posted as a ROWS note at 02:33 EST,
  added to result.json (`message` sentence 3, not-known list, summary, metrics, artifacts).
- Device batch not started in this run: at 02:30 EST no lane folder had a READY file (checked by ssh on each lane host), locks
  yyz2-d30u08 (Quad task 15399), yyz2-c21u08 and yyz2-d26u08 (ttproject) all held, blx04 at load 29; the run was at its 8th
  compaction. It is follow-up 1 of result.json (`continue: quiet-box seconds, 8-step start-picture seeds 42 and 43 ...`), which
  carries the update's wording.
- Exact next step for whoever continues: that follow-up; nothing is running detached, nothing else is open here.
