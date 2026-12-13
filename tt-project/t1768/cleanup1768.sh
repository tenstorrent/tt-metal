#!/bin/bash
# t1768 clean-up: the undo of ledger entry 9967 on yyz2-d30u08 (the tip tree and t1768/ this task staged in the lane
# folder), under the box's shared lock, then the entry is closed. Exit 75 while the lock is held (the detach retries).
# Nothing else on the box is touched; the rows and d2.npz files were pulled to blx04 before.
set -u
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
ttp lock --cpu $BOX -- ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX \
  "rm -rf $T/tree-cbe00d7cae34 $T/t1768 && test ! -e $T/tree-cbe00d7cae34 && test ! -e $T/t1768 && echo cleanup1768 removed"
rc=$?
[ $rc = 0 ] || { echo "cleanup1768: not done, rc $rc at $(TZ=America/Los_Angeles date +%H:%M) PST"; exit $rc; }
ttp machines change close 9967
echo "cleanup1768: ledger entry 9967 closed at $(TZ=America/Los_Angeles date +%H:%M) PST"
