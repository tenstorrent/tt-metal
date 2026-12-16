# Task 1939: remove task 1792's rig folder on yyz2-c21u08

State at 13:34 PST 12-16: all checks pass, nothing removed yet. The ssh route to the box was down at 13:32 PST
(the loopback forward refuses; f201, yyz2-c31u02 and yyz2-d26u08 too), before the unlink step connected.

- Folder: `yyz2-c21u08:/mnt/raid/smarton/fasth3-t1792` (FastH3's own, ledger entries 10053 and 10096, both end
  12-18 14:31 PST).
- Start check: task 1895 is done; no process of any account names the folder (13:28 PST).
- Step 1 (13:28 PST, `check1939.sh` -> `check-step1.out`): 0 processes, 0 own open files, 0 keep lists naming it;
  71,574 entries, 0 not owned by smarton, 0 mount points, 0 entries on another device, 9,359,929,046 apparent bytes;
  44,298 files have a second name elsewhere (rm drops only our names, so the space freed can be below 7.9 GB).
  df /mnt/raid before: 672G used, 209G free (223,392,100,352 bytes free).
- Step 2: ref-text-s42, ref-text4-s42, ref-fl-s42 and ref-fl4-s42 exist on the project host in
  /home/smarton/fasth3/data/flash-authors-ref (4 files each).
- 9 link names point outside the folder: 7 `model/*` and `weights` (to the lane's own
  `/mnt/raid/smarton/fasth3-c21u08/models/...`, kept weights) and `venv/bin/python` (to `/usr/bin/python3.10`).
  As task 1944 did for task 1841's folder: unlink those 9 names only (targets untouched), re-check, then remove.

## Next step (when `ssh -o BatchMode=yes -o ConnectTimeout=30 yyz2-c21u08 true` passes)

1. `cat tt-project/t1939/lib1939.sh tt-project/t1939/unlink1939.sh | ttp lock --cpu yyz2-c21u08 -- ssh -o BatchMode=yes
   -o ConnectTimeout=30 yyz2-c21u08 'nice -n 19 bash -s' > tt-project/t1939/unlink-step.out` (stops by itself on a
   use, a keep list, or links other than the 9 expected). Read it: unlinked=9, both outside counts 0.
2. Same with `remove1939.sh` -> `remove-step.out` (stops unless every check is 0). Read rm rc, folder gone, df after.
3. `ttp machines change close 10053` and `ttp machines change close 10096` (no undo is run).
4. Leave `/mnt/raid/smarton/fasth3-c21u08/t1847` (job.env, tree-bd5ff4ccf50e): ledger entry 10826 of task 1895 is
   still open (ends 12-22 00:00 PST).
5. `ttp note`, result.json, `tp-commit` of this folder.

## Done 14:59 PST
unlink 9 links, removed folder rm rc=0, free 216G. Ledger 10053, 10096 closed. t1847 left (entry 10826).
