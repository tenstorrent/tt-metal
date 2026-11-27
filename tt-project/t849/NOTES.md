# Task #849 notes (run 3169, written 10:05 PST 11-27)

Done and committed: steps 1, 2, 3 and 5 (root: 4c610ff0410, c8e26d32ac2, b825a078c9e, 656ef9e1418, 9213de32ea5;
harness: 52950f7a, 5c25a43e). Machine changes on exabox: #6435, #6437, #6438, #6439.

Step 1: no node added. Pre-check jobs 241723 (b05u08), 241727 (b04u08), 241746 (bh-glx-110-a08u14), 241747
(bh-glx-110-c04u02): no free hugepages (1412 pages, 0 free: the cluster's standard setup). 241724 (a07u08): 8 chips
still read 0xffffffff. 241735 (a09u08): 5 G memory. a09u02: in another user's job 241657. No staging batch ran.
Device nodes: bh-glx-120-a07u02 and bh-glx-120-a06u08.

Step 4 is the only thing left. One clip: /home/smarton/fasth3/data/t807/out/v1/eros8_f158/c@1.68/t2v_s0.mp4
- blx04 motion_smoothness (t807's log /home/smarton/fasth3/data/t807/vb/eros8_f158_c@1.68_s0.ms.log): 0.9910504764653479
- blx04 dynamic_degree: detached run score849b, its `VB {json}` line in tt-project/state/runs/3169/score849b.log
- exabox both: detached run score849 (list /home/smarton/fasth3/data/t849/vb/exa.list), Slurm job 241748 on
  bh-glx-120-a06u08, 24 min; VB lines in /home/smarton/fasth3/data/t849/vb/exa_ms.log and exa_dd.log

Next step at the wake: read those three logs (`grep -h '^VB' ...`), put the two numbers per dimension side by
side (dynamic_degree is 0 or 1 per clip), read job 241748's start and end once (`fasth3-exabox-conn ssh 'sacct -j
241748 -X -n -o jobid,nodelist,start,end,state'`, with a timeout), `ttp note` the job record, check our queue has
nothing of this task left, write the final `done` hand-off.
