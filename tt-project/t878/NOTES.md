# Task #878 notes (run 3237, written 16:42 PST 11-27)

Order (coordinator update 16:02 PST): node pre-checks first, inode clean-up second.

## Running now
- `stage878` (detached, run 3237): `tt-project/t878/stage.sh` over 22 nodes, one at a time, in the charter's order:
  bh_wan_machines (bh-glx-120-a09u02, b05u08, b04u08, a09u08), then bh_110a_sc16 (bh-glx-110-a09u08, a08u20, a07u08),
  bh_sc36_6 (bh-glx-110-a02u14), bh_sc5_B2B9_D12 (bh-glx-120-b09u08), bh_sc36_5 (bh-glx-110-c02u08, c03u02, c03u08,
  c02u02, c04u08, c05u02, c05u08, c07u02, c09u08, c01u20, c07u08, c07u14, c07u20).
  Log `tt-project/state/runs/3237/stage878.log`; per node `check-<node>.run` and `stage-<node>.verdict` here.
  A node that is not idle in Slurm gets no job (SKIP). A node that passes the pre-check is staged (cold-start step,
  then the dense 6 s stage job); on a pass the driver writes nodes/<node>.ok, the ledger entry and the note itself.
  It stops adding after 2 passes (4 nodes at most with our 2). A relaunch with the same arguments adopts its runs.
- `count878` (detached, run 3237): one read-only ssh session counting inodes of the other folders under
  /data/smarton/fasth3/ (old task folders, trees, caches); result `tt-project/state/runs/3237/count1.txt`.

## Results so far
- bh-glx-120-a09u02: pre-check job 242200 (16:33 PST): unfit, HugePages_Total 1412, HugePages_Free 0. Left out.
- Inodes on /data (shared NFS, 400,602,352 in all): free 416,684 at 16:22 PST, 411,020 at 16:36, 374,146 at 16:38:35
  (right before the clean-up), 371,282 at 16:39:26 (right after). Other users' writes took about 45,000 in those
  17 minutes, so the free count fell although we freed 4,457.
- Clean-up 16:38-16:39 PST: 44 finished run folders deleted from /data/smarton/fasth3/runs (4,457 inodes; list in
  `deleted-runs.txt`). Each had run.rc, ended over 3 h before, no job in squeue, and every file `submit.sh fetch`
  takes was already in /home/smarton/fasth3/data/exabox/<run>/ with the same size. Kept: 36 folders (not fetched,
  under 3 h old, a running one, dead submits with no job). runs/ held only 4,962 inodes in all: the run folders
  are not where the inodes are.
- Machine changes (exabox): #6459 (candidate lists in fh-lib.sh), #6468 (the 44 deleted run folders).

## Next step (the wake after stage878 ends)
1. Read `stage878.log`'s last line and the verdict files; list each node's pre-check job and result.
2. A node with PASS: `tt-project/exabox/submit.sh move --dry <our pending job ids>`, then without `--dry` where it
   offers a shorter line; record the moves.
3. Read `count1.txt`; name the folders that could be freed next (old task folders, unused trees) in the hand-off.
4. Commit the state files with tp-commit, write result.json (inodes before/after, per node job and result, nodes
   added, jobs moved, change ids).
