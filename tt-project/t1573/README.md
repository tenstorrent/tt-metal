# Task 1573: Flash 15 s first keyframe, rung 111360 with and without the block-table floor

Cell: HyperFlow Flash, 362 frames, 1344x768, 6 forwards, dense, start picture hedgehog ex4. Code under test: the one
commit of branch ttp/t1573-land (worktree `worktrees/t1573-land`). Data root: `/home/smarton/fasth3/data/t1526`.

| arm | label | environment | bucket |
|---|---|---|---|
| 1a | flashoff-f1a | MINIMAX_H3_AGMM_TABLE_FLOOR=0 | 111616 |
| 1b | flashld-f1b | MINIMAX_H3_AGMM_TABLE_FLOOR=0 T1488_LADDER=111360 | 111360 |
| 1c | flashon-f1c | the head as it is (flag unset) | 111360 |
| 1d | flashld-f1d | MINIMAX_H3_AGMM_TABLE_FLOOR=0 T1488_LADDER=111872 (the spread arm) | 111872 |

Plan of every arm: `wex4s-n362-f6-a-s44,ex4s-n362-f6-a-s44,ex4s-n362-f6-a-s42,ex4s-n362-f6-a-s43` (one untimed clip, three timed).
- `go1573.sh`: checks the land worktree, the build key and the box, makes the tree copy, detaches the chain.
- `chain1573.sh <commit>`: the four arm jobs in order 1a, 1b, 1c, 1d through chainlib's `chain_job`, then the CPU steps.
- `run1573.sh <commit> <label> <budget|check> <plan>`: one broker job (t1526/drive_flash1526.py); ends itself by 570 s.
  `blx04-submit.sh` (the harness template, names changed) lints it and submits it with `-t 600 --preemptable`.
- `time1573.py`: bucket and start-noise checks, timing per clip and arm, fasth3_ab table and reconcile, GAIN lines.
- `qual1573.sh <arm> <1a> [<1d>]`: picture and audio rows of one arm against 1a; pair and difference videos and crops
  for the eye under `/home/smarton/fasth3/data/t1526/out/pairs-1573/<arm>-vs-flashoff-f1a/look/`.
- `vb1573.py list|table`: the VBench list and table. `bytes1573.py`: the UNCHANGED check; the chain does not call it.

Jobs: 4 arm jobs, each at most 600 s (about 230 to 270 s expected). One byte job only if an arm gains and holds.
Start, from a worker run of task 1573: `bash tt-project/t1573/go1573.sh` (it rebases the land branch if ltx-rt moved).
Read after, here: `RESULT-1573.txt` (says why a chain stopped; last line `CHAIN1573 DONE`), `chain1573.done` (line 1: exit code).

Byte check: one extra head job, label `flashon-h1573` (`run1573.sh <head> flashon-h1573 570 <plan> -`), plan
`mos-n362-f6-t-s44,ex4s-n362-f6-e-s44,ex4s-n243-f6-a-s44,ex4s-n243-f6-e-s44,mos-n243-f6-t-s44,mos-n124-f6-t-s44`; a
short job on the head's parent, label `flashon-p1573`, plan `ex4s-n243-f6-a-s44` (no kept clip of that cell); then
`fasth3-cpu python -I tt-project/t1573/bytes1573.py`. Its header lists the kept reference clips.

## Round 2 (00:30 EST 12-09): arms 1a, 1c, 1d on the rebased head

ltx-rt moved to ba296b215de6 (the video decoder at HiFi4 except on first + last jobs), which changes this cell's
decode, so the landing comparison runs again on the rebased head 7e66a95317ac: 1a, 1c and the spread arm 1d. 1b is not
run again: on head fdc8e7f34cea (jobs 342 and 349) its forwards were +0.07 s against 1a, no gain, as the CPU read of the
blocks said. Round 1 is kept: chain state in `r1-fdc8/`, clips in `out/fdc8-flashoff-f1a` and `out/fdc8-flashld-f1b`,
picture rows of 1b against 1a in `out/pairs-1573-fdc8/`, timing records in `post-1573/ab-1573-fdc8.jsonl`
(all under /home/smarton/fasth3/data/t1526). `chain1573.sh` sets `T1573_ARMS` to the three arms; the FIRST line is
1c against 1a on seed 44. Start: `bash tt-project/t1573/go1573.sh` from a worker run, once
`tt-project/harness/bin/fasth3-blx04-turn` exists (one FastH3 job in the blx04 broker at a time).
