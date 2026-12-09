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
