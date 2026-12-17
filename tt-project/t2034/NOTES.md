# Task 2034: ErosMax web default first + last 10 s: Sol on full forwards 1-2, full forward 3 dense (arm sol12), against as served

Rows and a verdict only. Nothing lands (follow-up 24690 of task 1998, message id 6745 and 3131; coordinator's 18:12 PST 12-16).

## Rule
Task 1998's rule of 11:52 PST 12-16 (tt-project/t1998/NOTES.md, "Rule", commit 4acc745f0d97), every line, not rewritten, with the arm named sol12.
Counting of message id 6722 as there. Written before any clip of this task exists. Luma lines are read on raw clips; the serving host corrects them for users.

## Arm
H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=0 H3_SOL_SPARSE_STEPS=1-2 (the tree's own switch, policy.sol_sparse_steps) plus task 1998's process patch
_sol_on_refine (the tip keeps a refine pass's first_stage dense; a landing needs a tree switch). Small forwards 1-8 dense, full 1-2 sparse
(Sol tau 1.13, every block), full 3 dense. Job j5 = srv, sol12, srv2, sol12r (one load, seeds 42-44, 570 s). Expected saving about 0.86 s.

## Files
drive1998.py (+SOL12, job j5), run1998-box.sh, stage1998-box.sh, chain2034-box.sh, after1998.sh and readers copied from t1998.
Box lane folder: /mnt/raid/smarton/fasth3-c21u08/t2034. Data here: /home/smarton/fasth3/data/t2034. Look folder: /home/smarton/fasth3/private/web-default-beyond-list/sol12.

## State (append only)
- 12-17 (run 8226): files built, plan j5 = 4 cells, 12 timed clips, about 444 s in its processes, AdaLN rows 99. No job sent yet.
- 12-16 18:21 PST (run 8226): job j5-1 sent through the yyz2-c21u08 broker by chain2034-box.sh (detached t2034-box, state /home/smarton/fasth3/data/t2034/box-chain.state, rc file in run 8226). Next: when the chain ends read data/t2034/read/{sol12,secs-j5*.txt}, judge-sol12.txt, look at pairs in private/web-default-beyond-list/sol12, post ROWS web default sol12 + VERDICT, result.json.
- 12-16 18:35 PST (run 8234): j5 ran (rc 0, 293 s), seconds rows kept (secs-j5-joined). Its sol12 clips were NOT exported: drive1998.py's export test skipped arms whose name ends in 2 ("sol12"). Fixed (arm != "srv2"), job j6 = same cells, restaged (hashes equal), chain2034-box.sh now runs j6 (detached t2034-box2, rc /home/smarton/fasth3/tt-metal/tt-project/state/runs/8234/t2034-box2.rc, state data/t2034/box-chain.state). j5 secs: srv 13.439/13.351 s, sol12 12.574/12.568 s (saves ~0.82 s of 0.86 expected); full steps srv 2.36/1.91/1.91, sol12 1.93/1.49/1.90.
  Next: when the chain ends read data/t2034/read/{sol12/judge*,secs-j6*.txt}, look at pairs in private/web-default-beyond-list/sol12, post ROWS + VERDICT, result.json.
- 12-16 18:52 PST (run 8244): j6 reads: pairs, bgstab, crops, VBench (device backend) done; stage-pic/stage-flk had failed (c31u02 route was down, back at 18:50). Reread detached as t2034-reread (AFTER_PARTS=remote after1998.sh j6 sol12, rc in run 8244/t2034-reread.rc). Next: read data/t2034/read/sol12/judge-sol12.txt, read/secs-j6*.txt, look at pairs in private/web-default-beyond-list/sol12, post ROWS + VERDICT, ttp obligation receipt o1077.
