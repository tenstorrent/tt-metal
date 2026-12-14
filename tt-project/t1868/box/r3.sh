#!/bin/bash
# r3.sh <job name = label> <procs file under in/t1856>: task 1868, re-time R3: the ErosMax split recipe with a voice,
# steady and changed clips, the ltx-rt tip's rotary-table helper (tokens -ah) against its parent's table build (-at)
# in one process of task 1856's patched tree (its job1856.sh, driver and tree are not changed). Inside the broker job
# under quiet.sh: watch.sh calls the quiet gate after the first clip (untimed by the reader's rule) and marks each
# clip's end. Exit: job1856.sh's code goes to t1868/jobs/<name>.rc; for the broker 0 where nothing was opened
# (2 3 4); 7 and 75 stay (job.sh maps them); anything else is a failure.
set -u
T=/mnt/raid/smarton/fasth3-d30u08; K=$T/t1868
name=${1:?job name}; PROCS=${2:?procs file}
mkdir -p $K/jobs || exit 2
now=$(date +%s); left=$((${BROKER_JOB_DEADLINE:-$((now + 560))} - now - 8)); [ $left -le 560 ] || left=560
[ $left -ge 150 ] || { echo "r3: $left s left, under 150: nothing opened" > $K/jobs/$name.log; echo 75 > $K/jobs/$name.rc; exit 75; }
bash $T/bin/job1856.sh run $name $left $name $PROCS > $K/jobs/$name.log 2>&1 &
CH=$!
trap 'kill -TERM $CH 2> /dev/null' TERM INT HUP
bash $K/watch.sh $CH $T/jobs/$name/run-card.log 'A1783 kept ec-' 'A1783 kept ec-' $K/jobs/$name.clips &
WP=$!
while :; do
  sleep 5 > /dev/null 2>&1 < /dev/null &
  wait $!
  kill -0 $CH 2> /dev/null || break
  i=$((${i:-0} + 1)); [ $((i % 4)) != 0 ] || echo "hb $(($(date +%s) - now)) s load1 $(cut -d' ' -f1 /proc/loadavg): $(tail -n 1 $K/jobs/$name.log 2> /dev/null | cut -c1-120)"
done
wait $CH; rc=$?
wait $WP 2> /dev/null
echo $rc > $K/jobs/$name.rc
tail -n 6 $K/jobs/$name.log | cut -c1-260
case $rc in 2 | 3 | 4) exit 0 ;; esac
exit $rc
