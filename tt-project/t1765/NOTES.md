# Task 1765: ledger entries 9908 and 9974 on yyz2-d30u08 (notes at 15:13 PST 12-13; both entries settled)

Run 7084 (tt-project/state/runs/7084): read1.txt (box read 15:04 PST), pre1.txt (pre-removal check 15:07 PST),
rm9908.sh (guarded removal, run on the box), rm9908-run.sh (runner: ssh, then `ttp machines change close 9908`),
rm9908.log / rm9908.rc (detached job `rm9908`, queued behind the box lock that task 1789's chain held).

## Entry 9908 (task 1755's staged files) - removed 15:11 PST, entry closed
- Paths: tree-14215ad87d51, in/t1755, bin/job1755.sh, tasks/t1755-{d,o,p,r,s,x}.env, out/t1755-{d,o,p,r,s,x}
  under /mnt/raid/smarton/fasth3-d30u08; about 13.5 GB (the tree is hard-linked, 256 MB of its own).
- Not in use: no process of anyone names them; no open FastH3 task names them (running 1795, 1793, 1792, 1791,
  1789, 1783, 1781; queued 1796, 1780, 1770, 1759); on the box only task 1755's own scripts name them.
- Message-5106 checks pass: all files owned by smarton, one filesystem, no mount point under the lane folder,
  9 symlinks, all relative and resolving inside the tree itself, no process.
- `df -h /mnt/raid` before: /dev/md127 21T size, 1.9T used, 20T free, 9%.
- The detached job repeats the guards right before `nice -n 19 ionice -c3 rm -rf --one-file-system`, prints df
  before and after, exits 9 if anything is left, and closes entry 9908 only when the removal exits 0.

## Entry 9974 (tree-3dba04a274bc) - kept, done
- Running task 1783 uses it as the link-dest base of its staged tree (tt-project/t1783/go1783.sh, stage1783.sh;
  entry 10016). Left in place; end moved from 2026-12-16 10:37 PST to 2026-12-17 10:37 PST; text names task 1783.

## Not covered by entry 9908 (now entry 10045)
- Task 1755's files that entry 9908 did not name, left in place: bin/jobda1755.sh, folder t1755da (280 MB),
  jobs/jobda1755-{eros,lx}-1.{log,rc} and eight small jobs/t1755k* folders. All owned by smarton, no symlinks,
  no process names them; bin/jobda1761.sh (done task 1761, entry 9940) is the only other file naming t1755da.
- Recorded as entry 10045 at 15:18 PST, ends 2026-12-16 20:00 PST, with its undo. Not removed here: the spec
  limits removal to the paths entry 9908 names.

## Result (15:11 PST 12-13)
- The job got the box lock after 0.4 min, the guards passed again, rm rc 0, nothing left of the paths, READY and
  the other trees and builds in place. `ttp machines change close 9908` ran in the same job: entry closed.
- `df -h /mnt/raid` after: /dev/md127 21T size, 1.9T used, 20T free, 9% (same at this rounding).
  In 1K blocks: used 1992869656 before, 1979110696 after: 13758960 KiB (13.1 GiB) freed.
- Entry 8450 (the lane folder, user-ordered) untouched.

## Safety update of 15:10 PST (reached this run at about 15:13 PST, after the removal)
- Its checks were done before the removal (local grep of the task folders of 1783, 1789, 1793, 1795 and the
  other open tasks; box grep of bin, tasks, in) and repeated on the box at 15:16 PST (post1.txt): the only
  file in bin, tasks, jobs and the task folders that names the removed paths is bin/jobda1755.sh, finished
  task 1755's own; no process names them. Nothing of an open task was touched.

## Left for later
- Entry 9974: remove tree-3dba04a274bc by the message-5106 rule and close the entry once task 1783 has ended.
- Entry 10045: remove task 1755's leftovers by the same rule and close it (bin/jobda1755.sh names the removed
  tree and cannot run any more).
- Entry 9927 (task 1755's, not this task's) also names tasks/t1755-r.env, which entry 9908's glob covered:
  that file is gone; its tree-08102a75f145 is in place.
