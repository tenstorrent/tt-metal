# Task 2013: room on yyz2-c21u08:/mnt/raid for the ErosMax lane

Goal: at least 244 GiB free on yyz2-c21u08:/mnt/raid by removing only done FastH3 tasks' folders from the
list (t924, t1757, t1686, t1712, t1700, out, cpu1917, builds a29b7b89691c and f1d42f712847), each after the
checks of message id 5106. Nothing beyond the list. `no_push`: box clean-up, notes only.

## State at 13:50 PST 12-16 (run 8096)

- **Nothing on the box was read, changed or removed.** The ssh route to yyz2-c21u08 refuses since about
  13:32 PST (`connect to host 127.0.0.1 port 2244: Connection refused`, "the loopback forward refused"); tried
  13:46, 13:47 and 13:49 PST. No tunnel, login or retry loop of my own: the task waits on
  `tt-project/t2013/route2013.sh` (exit 0 once the route answers).
- Last df known (task 1999's readings): 215.7 GiB free at 13:04, 210.6 at 13:17, 208 at 13:29 PST.
- Local check done: of the 109 open FastH3 tasks, only task 1999's own files name a candidate folder; the specs
  of the tasks that use the box (1939, 2001, 2003, 2011, 2012 and others) name none of them.
- Decided before any read: **`build-a29b7b89691c` stays**: task 1895's arm env file names it
  (`tt-project/t1895/stage1895c.sh` line 10), task 1895's folders stay until ltx-rt-mac's verdict, and
  `build-91b739f8f40b` was staged with `--link-dest` against it (so it would free little).
- `out` itself is never removed (open tasks write there): only its children that belong to done tasks.
  `t924-a`, `t924-b` are not on the list: named only as "what else" if the list does not reach 244 GiB.

## Tools (all in this folder; tested on a fake lane on the project host)

- `chk2013.sh`: read-only check on the box. Per path: own files only, symlinks pointing outside, mounts, open
  files and command lines of every visible process, files written in the last 30 minutes, the env/sh/py files
  outside it that name it, and sizes by `find -xdev` (allocated MiB, and `free_mib` = what a removal frees,
  counting a hard-linked inode only when every link is inside; t1757's tree is hard-linked into t1762, t1772,
  t1801). For `out` and `cpu1917` each child with size and age.
- `rm2013.sh`: accepts only the list's folders, refuses anything with 1895 in its path, repeats the checks
  right before each removal, unlinks symlinks that point outside by name first (targets untouched, as tasks
  1944 and 1939 did), `rm -rf --one-file-system` at nice 19, df before and after each, stops at the target.
- `run2013.sh check|keep|rm`: the driver on the project host (one ssh login a call; no sudo, broker or lock).
  `keep` copies the small rows, logs and notes (under 4 MiB each) to `/home/smarton/fasth3/data/c21u08-kept/<folder>/`.
- `first2013.sh`: the first check of all listed folders into `/home/smarton/fasth3/data/t2013/chk-first.txt`.
- Limits of the check without sudo: lsof and ps show every process's command line, but open files only of
  this account's processes. The broker's queue is not read (spec: nothing through the device broker); a
  queued FastH3 job is covered by the env and script files that name a folder (`by:` lines) and the open
  tasks' records on the project host.

## Next steps (when `tt-project/t2013/route2013.sh` exits 0)

1. `tt-project/t2013/first2013.sh` (unless `chk-first.txt` is newer than the route's return); read
   `/home/smarton/fasth3/data/t2013/chk-first.txt`: the DF line, each CHK line, `by:` and `proc:` lines, the
   `kid:` lines of `out`.
2. Drop every folder with REFUSE, with a `by:` file of an open task, or written recently. Map each `out` child
   to its task (`ttp task FastH3 show <id>`; open ids in the run's list) and keep the children of open tasks.
3. Order: largest `free_mib` first (the smallest set that reaches 244 GiB). For each chosen folder:
   `run2013.sh keep <path>` (look at `small=` first: copies cross a 250 KiB/s queue), then
   `run2013.sh rm 244 <paths in order>` (at most about 4 minutes a call; it stops by itself at 244 GiB).
4. Ledger: close the entry of each removed folder (`ttp machines change close <id>`): t924 8987 (only if
   out/t924l, out/t924v go too; t924-a, t924-b stay, so edit rather than close), t1757 9936 and 9937,
   t1686 8827 and 8861, t1712 9699 with task 1739's 9897 and 9913, t1700 9086, cpu1917 10678, 10720, 10727.
   A folder with no entry: one line here.
5. `ttp note "ROWS room c21u08: <GiB before> -> <after>; removed: ...; kept: ... and why"`, the same in the
   hand-off with the df lines. If 244 GiB is not reached: say how far, and name what else of FastH3's own is
   there with sizes (task 1999's list: t1823 862 MiB, t1693 652 MiB, ten older tree-* about 264 MiB each,
   t924-a, t924-b), removing none of it.

## Removed / kept (filled in as it happens)

- none yet.

## 14:55 PST 12-16 (run 8130)
- Coordinator's update said the route was back at 14:48; at 14:55 `ssh yyz2-c21u08` again says port 2244 refused (no listener on 127.0.0.1:2244; `ttp machines activity` says "route down"). Nothing read, changed or removed. Same next steps; wait on route2013.sh.

## 15:02 PST 12-16 (run 8131) DONE
- Route back. First check: all 8 folders ok (chk-first.txt). Kept small rows in /home/smarton/fasth3/data/c21u08-kept/.
- df before 222536 MiB free (207.7 GiB at 14:58). Removed in order, df after each: t924 -> 228729, t1757 -> 233994, t1686 -> 237567, t1712 -> 241197, cpu1917 -> 244549 (symlinks to models/minimax-h3 unlinked by name, targets untouched), t1700 -> 246853, build-f1d42f712847 -> 248600, out/t1612-flash -> 249269, out/t1713-l2 -> 249623, out/t1713-l3 -> 249978 MiB = 244.1 GiB (df -h: 245G). Stopped.
- Kept: build-a29b7b89691c (task 1895's env names it), rest of out, t924-a, t924-b, task 1895 folders.
- Ledger: closed 8827 8861 9086 9699 9897 9936 10678 10727; 8987 edited (t924l/t924v/t924-a/-b remain); 9913, 9937, 10720 already closed.
