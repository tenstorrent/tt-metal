#!/bin/bash
# t1783: jobs 5 and 6 (order of 15:10 PST 12-13: at most 2 more device jobs). Stage the tree of 3eac3ce13fc9 and the
# small inputs under the box's shared CPU lock (so not while a device job holds the lock), then job 5 (label sv5)
# through chain1783.sh, then job 6 (label sv6) only if job 5 gave clips: with job6b.procs when job 5's deadline
# dropped the card file's 3 + 2 rows of the woman scene, else job6.procs. Launched detached; waits its turn.
cd "$(dirname "$0")/../.." || exit 3
BOX=yyz2-d30u08; TTP=${TTP:-ttp}; D=/home/smarton/fasth3/data/split-voice
for k in 1 2 3 4 5 6 7 8; do
  $TTP lock --cpu --timeout 600 $BOX -- tt-project/t1783/stage5-1783.sh; rc=$?
  [ $rc = 75 ] || break
  echo "go5-1783: the box's lock is busy (75), try $k at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
done
[ $rc = 0 ] || { echo "go5-1783: stage failed rc=$rc"; exit $rc; }
T1783_SENDS=1 T1783_BUSY_TRIES=6 tt-project/t1783/chain1783.sh $BOX sv5 tt-project/t1783/job5.procs; r5=$?
echo "go5-1783: job5 rc=$r5 at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
ls $D/out/sv5/*.mp4 > /dev/null 2>&1 || { echo "go5-1783: job 5 gave no clip: job 6 is not sent"; exit ${r5:-6}; }
# 7: the deadline cut the plan (one send only: the order allows 2 jobs); job 6b takes the rows it names
[ $r5 = 0 ] || [ $r5 = 7 ] || { echo "go5-1783: job 5 ended rc=$r5: job 6 is not sent (read its log first)"; exit $r5; }
PF=job6.procs
for s in 42 43 44; do [ -s $D/out/sv5/ec-womfl-10-f3r2-2p-vb-s$s.mp4 ] || PF=job6b.procs; done
echo "go5-1783: job 6 runs $PF"
T1783_SENDS=1 T1783_BUSY_TRIES=6 tt-project/t1783/chain1783.sh $BOX sv6 tt-project/t1783/$PF; r6=$?
echo "go5-1783: job6 rc=$r6 at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $r6
