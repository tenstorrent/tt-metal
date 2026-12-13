#!/bin/bash
# t1783: job 3 (label sv3, the man scene): stage its small inputs under the box's shared CPU lock (so not while a
# device job holds the lock), then one device job through chain1783.sh. Launched detached; waits its turn.
cd "$(dirname "$0")/../.." || exit 3
BOX=yyz2-d30u08; TTP=${TTP:-ttp}
for k in 1 2 3 4 5 6 7 8; do
  $TTP lock --cpu --timeout 600 $BOX -- tt-project/t1783/stage3-1783.sh; rc=$?
  [ $rc = 75 ] || break
  echo "go3-1783: the box's lock is busy (75), try $k at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
done
[ $rc = 0 ] || { echo "go3-1783: stage failed rc=$rc"; exit $rc; }
tt-project/t1783/chain1783.sh $BOX sv3 tt-project/t1783/job3.procs; r3=$?
echo "go3-1783: job3 rc=$r3"
exit $r3
