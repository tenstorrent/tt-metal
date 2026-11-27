# Task #849 notes (final: run 3209, 15:25 PST 11-27)

Done and committed: steps 1, 2, 3 and 5, and the 10:05 / 10:44 PST updates (CPU-only scoring node).
- Run 3169: root 4c610ff0410, c8e26d32ac2, b825a078c9e, 656ef9e1418, 9213de32ea5; harness 52950f7a, 5c25a43e.
  Machine changes on exabox: #6435, #6437, #6438, #6439.
- Run 3194: root ec341314fb5 (fh-lib.sh FH_CPU_ONLY, fh-submit.sh, fh-move.sh), c5129de61ef (EXABOX.md, jobs_md.py);
  harness 3e0e085f (bin/tests/test_fh_yield.py, 7 passed with FH_REMOTE=<root>/tt-project/exabox/remote).
  Machine change on exabox: #6447 (bh-glx-120-a07u08 takes our CPU-only scoring jobs; undo in the entry).

Step 1: no node added. Pre-check jobs 241723 (b05u08), 241727 (b04u08), 241746 (bh-glx-110-a08u14), 241747
(bh-glx-110-c04u02): no free hugepages (1412 pages, 0 free: the cluster's standard setup). 241724 (a07u08): 8 chips
still read 0xffffffff. 241735 (a09u08): 5 G memory. a09u02: in another user's job 241657. No staging batch ran.
Device nodes: bh-glx-120-a07u02 and bh-glx-120-a06u08. Scoring (CPU-only) node: bh-glx-120-a07u08 (env check job
241787, 10:34:35-10:35:53 PST, CPU_CHECK=ok).

Scoring jobs moved to a07u08 while pending: 241679, 241680, 241684 (#828), 241720 (#789's list) at 10:38 PST, my
241748 at 10:46 PST (by hand: fh_unexclude, scontrol update ReqNodeList, fh_alloc, fh_yield). 241679 started 10:38:32 PST.

Step 4 is done (run 3209, 15:25 PST 11-27). One clip: /home/smarton/fasth3/data/t807/out/v1/eros8_f158/c@1.68/t2v_s0.mp4
| dimension | blx04 | exabox (job 241748) | difference |
| --- | --- | --- | --- |
| motion_smoothness | 0.9910504764653479 | 0.9910504764653479 | 0 (bit-equal) |
| dynamic_degree | 1.0 | 1.0 | 0 (same) |
- blx04 motion_smoothness: t807's log /home/smarton/fasth3/data/t807/vb/eros8_f158_c@1.68_s0.ms.log
- blx04 dynamic_degree: detached run score849c of run 3194 (tt-project/t849/blx04-dd.sh, one fasth3-score place,
  995 s), log tt-project/state/runs/3194/score849c.log. (score849b of run 3169 was stopped at 10:40 PST to leave
  blx04's 4 places to #807.)
- exabox both: Slurm job 241748 on bh-glx-120-a07u08 (CPU-only), 11:32:06-11:47:22 PST, COMPLETED, 15 min 16 s
  (motion_smoothness part 448 s, dynamic_degree part 908 s, run side by side); VB lines in
  /home/smarton/fasth3/data/t849/vb/exa_ms.log and exa_dd.log.
- The side-by-side file: /home/smarton/fasth3/data/t849/vb/compare.txt (written by tt-project/t849/compare.sh).

State at 15:25 PST 11-27 (squeue): nothing of this task is queued or running. FastH3's jobs: 242118 (#847 device,
pending on a07u02), 242056 (scoring, pending on a07u02 with `afterany:242118`: the yield rule at work), 242075
(scoring, pending on a06u08). bh-glx-120-a07u08 is held by another user's job 241932 (2 days 21 h left by its
limit), so new scoring jobs fall back to the device nodes and wait there behind our device jobs. No idle candidate
node: a09u02 is in another user's job 242115; the bh-glx-110-a10*/a09* nodes each run another user's job.
The task is finished; follow-ups are in run 3209's hand-off.
