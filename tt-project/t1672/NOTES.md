# Task 1672 notes (state of 16:30 EST 12-09)

Goal: Flash 10 s text, our ltx-rt tip (f45ee407c95d, build key a29b7b89691c) against the author's
branch (4bf18ea1f153 over main 87a83b29395d), both in one lock hold on one box. Table and notes only.

## Done
- Rule: RULE-1672.md (commit 24b95ec7e8a6), copy in /home/smarton/fasth3/private/flash/RULE-add-1672.txt.
- Box: yyz2-d30u08 (lane /mnt/raid/smarton/fasth3-d30u08). c21u08 is out (31 of 32 chips, coordinator
  16:28 EST), d26u08 not READY, f201 only if the d30u08 wait passes 45 min (160 W limit: say so on rows).
- Rows only from jobs that start after 15:46 EST 12-09 (Quad reset d30u08 about 15:41-15:45 EST).
- Files here: stage1672.sh (copies the trees to the lane), drive_ours1672.py (unchanged copy of task
  1652's drive_flash1652.py), drive_his1672.py (task 1642's driver + stop path of 610bb9728a6a, text
  clips with -rN repeats), abjob1672.sh (lane job body: arms h | o | oh | ho, budget <= 570 s).
- His kernel cache is NOT copied (lane connection gave 0.26 MiB/s): job 1 runs his tree alone and
  compiles on the lane (TT_METAL_CACHE=<lane>/t1672/jit).

## Running
- Staging, detached: log tt-project/state/runs/6392/stage1672.log, rc file .../stage1672.rc.
  Our tree and his tree are on the lane (16:18, 16:21 EST). His main (506 MB) rsync failed twice
  (rc 255, rc 12: the lane's one ssh connection drops); try 3 runs. Exit 3 = start it again with
  `ttp detach <new name> --idle-ok "copies over the lane's one slow connection" -- tt-project/t1672/stage1672.sh f45ee407c95dc6400ca714e15b36277108b3f2db`
  (--partial keeps what arrived). Done marker on the lane: t1672/DONE-stage1672.

## Next
1. chain1672.sh (project host, detached): wait for staging rc 0; copy abjob1672.sh to <lane>/bin and the
   two drivers + SHA256SUMS to <lane>/t1672/in; CPU collect check of each driver against its tree;
   `ttp occupancy yyz2-d30u08 --step test`; one `ttp lock yyz2-d30u08` hold with jobs
   t1672-j1 570 h 1, t1672-j2 570 oh 2, t1672-j3 570 ho 3; copy out/ss1672* and jobs/t1672-* to
   /home/smarton/fasth3/data/t1672/lane-yyz2-d30u08/; per job a file
   /home/smarton/fasth3/data/t1672/chain/job-<n>.result.
2. Hand off waiting on the chain. Next run: FIRST: note, the table
   /home/smarton/fasth3/private/flash/timings/GAP-1672-*.txt per the rule, beside task 1474's table and
   task 1652's base rows (13.935 s call_s, includes the text-encode section at 0.005 s with prompt reuse),
   then the differences per stage and follow-ups titled with measured seconds.
