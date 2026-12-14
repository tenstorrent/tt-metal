#!/bin/bash
# r2.sh <job name> <tree folder> <arm>...: task 1868, re-time R2: Flash with a reference voice beside its plain twin
# (arms a / c at 6 forwards, a4 / c4 at 4; first + last, 10 s 1344x768, 2 untimed clips then seeds 42-44; one model
# load per arm). It runs task 1842's job script from a copy whose folder is t1868/r2 (r2/bin/job1868r2.sh = its
# job1842.sh with Q=$T/t1868/r2, and its drive1842.py unchanged), so task 1842's and 1862's own jobs do not see these
# arms as done. Inside the broker job under quiet.sh: watch.sh calls the quiet gate after the first warm clip and
# marks each clip's end. Exit: the job script's code goes to t1868/jobs/<name>.rc; for the broker 0 where nothing was
# opened (2 3 4); 7 and 75 stay (job.sh maps them); anything else is a failure.
set -u
T=/mnt/raid/smarton/fasth3-d30u08; K=$T/t1868; R=$K/r2
name=${1:?job name}; TREE=${2:?tree folder}; shift 2
[ $# -ge 1 ] || { echo "r2: no arm"; exit 2; }
mkdir -p $K/jobs || exit 2
now=$(date +%s); left=$((${BROKER_JOB_DEADLINE:-$((now + 560))} - now - 8)); [ $left -le 560 ] || left=560
[ $left -ge 150 ] || { echo "r2: $left s left, under 150: nothing opened" > $K/jobs/$name.log; echo 75 > $K/jobs/$name.rc; exit 75; }
T1809_JOB=$name bash $R/bin/job1868r2.sh $TREE $left "$@" > $K/jobs/$name.log 2>&1 &
CH=$!
trap 'kill -TERM $CH 2> /dev/null' TERM INT HUP
bash $K/watch.sh $CH "$R/out/$TREE/*/run-*.log" 'T1809 ROW \{"kind": "warm"' 'T1809 ROW \{"kind": "' $K/jobs/$name.clips &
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
grep -E "^job1842 |T1809 ROW" $K/jobs/$name.log | cut -c1-260 | tail -n 14
case $rc in 2 | 3 | 4) exit 0 ;; esac
exit $rc
