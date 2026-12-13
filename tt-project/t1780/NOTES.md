# Task 1780: task 1762's files on yyz2-c21u08 settled (2026-12-13)

Done at 15:52 PST. Nothing is left to do.

## What was removed
- `/mnt/raid/smarton/fasth3-c21u08/t1762`: removed 15:51 PST. 20.8 G by du (21,788,860 KB, 15,391 files:
  17.9 G lossless frame files, 2.6 G row files, 0.4 G in 70 clips, a 0.27 G staged tree). 20.5 G came
  free (21,531,596 KB by df; /mnt/raid went from 58 G to 79 G free). The tree's 14,915 files were hard
  links of `t1757/tree-3dba04a274bc`, which stays, so they freed nothing.
- `/mnt/raid/smarton/fasth3-c21u08/t1758/in-t3dev.list-e09c0c18` and `.../t1758/out/in-t3dev.list-e09c0c18`:
  already gone at the 15:45 PST survey (entry 9980 was closed at 11:29 PST), nothing to remove.
- The rest of t1758 (the staged scorer, entry 9949) and every staged tree were not touched. Nothing on the
  project host was touched.

## Ledger
- 9954: closed 15:52 PST with the sizes above.
- 9980: was closed 11:29 PST 12-13, before this task; its two folders are confirmed absent.

## Checks before the removal
- Tasks 1762, 1779 (Flash keys proof) and 1781 (the second reader, update of 12:16 PST) are done.
- No script, driver, env file or task record of an open FastH3 task names one of the three paths (local
  folders and worktrees of tasks 1759, 1770, 1783, 1791, 1792, 1793, 1795, 1796, 1797, 1799, 1800; the
  box's bin/, tasks/, jobs/ and /mnt/raid/smarton/fasth3-t1792). Task 1791 uses task 1762's read scripts
  from the local tt-project/t1762, not the box folder.
- On the box (`survey-1545pst.txt`, and again inside the removal job, `remove-1550pst.log`): only our own
  files; 9 symlinks, all relative links of the staged tree that end inside it; no mount point; one file
  system; no process of any user names the folder on its command line; no process of ours has its
  directory, program or an open file inside. Limit: open files of other users' processes cannot be read
  without root (1,026 such processes, mostly kernel threads and system services).
- The 60 clip names listed from the box are all under /home/smarton/fasth3/data/flash-still or
  /home/smarton/fasth3/private/flash-still on the project host (121 clips of task 1762 there).
- Box lock free, nothing running or waiting on the box; the removal ran as one detached job under
  `ttp lock yyz2-c21u08`, nice 19, io class idle, 4 s.

## For a task that stages a tree on this box later
`t1762/tree-3dba04a274bc` is gone. Hard-link bases that remain: `t1757/tree-3dba04a274bc` and the lane's
`tree-a29b7b89691c` (build `build-a29b7b89691c`).

## Files
- `survey1780.sh`: read-only survey of the three folders (run over ssh under the CPU-shared lock).
- `remove1780.sh`: the checks of message 5106 and the removal, per folder (run over ssh under the box lock).
