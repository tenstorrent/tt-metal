# t1810 notes (LightX2V, sheet + anchored start picture at two brightness levels)

- Rule: RULE-twolevel.txt, commit 04c9cbfc7197 (18:00:49 PST 12-13), before any clip. Not rewritten.
- Gain for arm (b): 0.685 on coded sRGB R, G, B (level 128.51 -> 88.03; about 0.40 in linear light).
- Scripts: drive1810.py (both arms in one process: warm 41, b 42-44, a 42-44), job1810.sh (box side),
  send1810.sh (under the box lock, END_BY 19:10 PST), run1810.sh (detached). Commit 36385fe02622.
- Box ledger entry 10124 (folder /mnt/raid/smarton/fasth3-d30u08/t1810, files only, expires in 7 days).
- Launched 18:05:59 PST 12-13: `ttp detach run1810`; log `tt-project/state/runs/7128/run1810.log`,
  job log `/home/smarton/fasth3/data/ref-cells-base/jobs/t1810-1.log`, rows and look frames come back to
  `/home/smarton/fasth3/data/ref-cells-base/out/twolevel-lx/{a,b}/` (frames.yuv stay on the box).
- Read: local, `tt-project/harness/bin/fasth3-cpu python tt-project/t1810/read1810.py` (rows, verdict, grids).
  Nothing of ours runs on yyz2-d30u08 after 19:10 PST.
- Next: read rows, apply the rule, section in /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md, notes ROWS and
  PATHS, result.json.

## 18:09 PST job t1810-1 over (rc 0, 143 s on the box, load1 6.99)
- Log /home/smarton/fasth3/data/ref-cells-base/jobs/t1810-1.log; rows and look frames pulled to
  /home/smarton/fasth3/data/ref-cells-base/out/twolevel-lx/{a,b}.
- Noise hashes of both arms equal task 1789's sheet + start rows (seeds 42-44, warm 41), from the log lines.
- Middles (levels): (b) picture 88.0: 76.8 / 80.1 / 79.6; (a) picture 128.5: 67.6 / 83.2 / 78.7.
  Ma - Mb = -9.2 / +3.1 / -0.9 -> rule: own level 3 of 3 (reader to confirm).
- Next: run read1810.py through fasth3-cpu, look at the grid page (ginger cat), write the CELLS-base.md section and
  fix line, ROWS and PATHS notes, tp-commit, result.json (done, no_push).
