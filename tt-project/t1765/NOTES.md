# Task 1765: ledger entries 9908 and 9974 on yyz2-d30u08 (notes at 15:17 PST 12-13)

Run 7084 (tt-project/state/runs/7084): read1.txt (box read 15:04 PST), pre1.txt (pre-removal check 15:07 PST),
rm9908.sh (guarded removal, run on the box), rm9908-run.sh (runner: ssh, then `ttp machines change close 9908`),
rm9908.log / rm9908.rc (detached job `rm9908`, queued behind the box lock that task 1789's chain held).

## Entry 9908 (task 1755's staged files) - removal queued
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

## Not covered by any entry
- bin/jobda1755.sh and folder t1755da (task 1755's) on the box: not named by entry 9908, not removed.

## Next step
1. `cut -c1-240 tt-project/state/runs/7084/rm9908.log | tail -30`; `cat tt-project/state/runs/7084/rm9908.rc`.
2. rc 0 and "left: 0": check `ttp machines change list yyz2-d30u08 | grep -c '^#9908'` is 0 (else close it).
   rc 75 or a REFUSE line: nothing was removed; read why, hand off by the spec (no further forms of a refused command).
3. Hand-off `done`: df before and after, both entries' states, follow-ups (settle 9974 after task 1783 ends;
   record or remove bin/jobda1755.sh and t1755da).
