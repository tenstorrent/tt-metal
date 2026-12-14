# Task 1800: settle machine changes on yyz2-d30u08 (9974, 10045, 9927, 9933) and yyz2-c21u08 (10084)

Ledger and clean-up only (no_push). Times PST, 2026-12-14.

## Scripts

- `guard-remote.sh`: runs on the box (fed over ssh stdin). Checks each path by the message-5106 rule
  (only our own files, no special files, one device, no mount point, every symlink resolves inside the
  path, no process of anyone names it, not a cwd, not in an fd or map of our processes, no lane script
  outside the removal set names it unless it matches the allow regex of finished tasks). Mode `check`
  removes nothing. Mode `remove` runs `nice -n 19 ionice -c3 rm -rf --one-file-system` on exactly the
  paths, checks they are gone and prints df before and after.
- `rm1800.sh <mode> <alias> <lane folder> <allow regex> <pattern>...`: sends the guard to the box.
- `rmd30-1800.sh <mode>`: the four d30u08 entries, one guarded call per entry.

## yyz2-c21u08, entry 10084 (task 1801's folder t1801): closed

- Checks 10:01 PST: tasks 1801, 1792, 1840, 1851 done; only t1840/setup1840.sh and t1851/stage1851.sh
  name it locally (hard-link copies, done tasks); no process on the box names it; broker queue empty.
- Removed 10:03 PST under `ttp lock --cpu yyz2-c21u08` (detached job rm1800-c21b, rc 0).
  df /mnt/raid before: 880G size, 834G used, 46G free (95%); after: 821G used, 60G free (94%).
  Freed 14517212 KiB = 13.8 GiB. Folder gone (ls: no such file). Entry 10084 closed 10:05 PST.

## yyz2-d30u08

Step 1 (10:06 PST): tasks 1783, 1755, 1761, 1771 done. Local task folders that name the paths belong
only to done tasks (1741, 1756, 1757, 1760, 1761, 1762, 1764, 1765, 1768, 1769, 1771, 1777, 1780, 1785,
1786, 1815, 1839; worktree t1755). Harness bin/, templates/ and exabox/ name none. On the box, files that
name a path outside the removal set: t1756/{job,boxread}{1756,1760}.sh (tree-3dba04a274bc; tasks 1756
and 1760, done) and bin/jobda1761.sh (jobda1755.sh; task 1761, done, entry 9940). No tasks/*.env names
any of the trees (the guard of entry 9974's undo). No process names the paths. Broker at 10:07 PST:
job 273 (task 1899) running, job 274 (task 1891) queued; neither job script names the paths.
Lock yyz2-d30u08 free, no HOLD file in the lane.

Step 2: t1755da/out (78 files) is on the project host at /home/smarton/fasth3/data/t1755/da/out:
same names and sizes, same sha256 over all files (non-npy set 7514893adcf8..., npy set 10deb915cadd...).
The rest of t1755da is cwd/generated (inspector and watcher logs of the jobs), needed by no record.

Already gone before this task: tasks/t1755-r.env (entry 9927) and tree-6c8126af8f31 (entry 9933).

Trees are hard-link copies: tree-3dba04a274bc has 14916 files, 3 with one link; tree-08102a75f145
14919 files, 9 with one link; tree-3ed8f129018b 14919 files, 12 with one link. Removing them frees
little and breaks no tree linked against them (tree-264031bf5552 of task 1783 keeps its own links).

Step 3: detached job rm1800-d30 (`ttp lock --cpu --timeout 300 yyz2-d30u08 -- rmd30-1800.sh remove`),
log and rc in tt-project/state/runs/7452/. Result: see below.

### Result (10:09-10:11 PST): all four entries closed

Job rm1800-d30 took the cpu lock at once, rc 0, each entry `REMOVED ok`:

| entry | paths removed | freed (df, KiB) | closed |
|---|---|---|---|
| 10045 | bin/jobda1755.sh, t1755da, jobs/jobda1755-* (4), jobs/t1755k* (8) | 288736 (0.28 GiB) | yes |
| 9927 | tree-08102a75f145 (tasks/t1755-r.env was already gone) | about 0 (hard links; df moved -840) | yes |
| 9933 | tree-3ed8f129018b (tree-6c8126af8f31 was already gone) | about 0 (df moved 3380) | yes |
| 9974 | tree-3dba04a274bc | about 0 (df moved -10636) | yes |

The small df moves on the trees are other jobs writing on the 21T disk while the removal ran (broker
job 273 of task 1899 was running); the trees held 3 to 12 files of their own.
df /mnt/raid before: 21T size, 3.2T used, 18T free (15%); after: the same at this precision
(3343424600 KiB used at 10:10 PST). Check after: none of the paths exists; tree-264031bf5552 and
tree-3eac3ce13fc9 (task 1783) still hold 14916 files each; bin/jobda1761.sh and t1756/ untouched.
Entry 8450's undo was not run; no sudo, no reset, no device job; nothing of another party touched.

Left as they are (their own entries cover them): bin/jobda1761.sh (entry 9940) and
t1756/{job,boxread}{1756,1760}.sh still name removed paths; both tasks are done and the scripts
would need a new tree or folder to run again.
