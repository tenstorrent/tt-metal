#!/bin/bash
# r1.sh <job name> <label ending in -served> <plan> <gate token>: task 1868, re-time R1: Flash text and first + last
# at 4 and 6 forwards, every forward dense (arm sol5d1 of task 1847's kit; its job1847.sh and driver are not
# changed), on the ltx-rt tip's tree (t1847/tree-bd5ff4ccf50e, a hard-link copy of the lane's). It runs inside the
# broker job under quiet.sh (send.sh with BROKER_BOX_QUIET=1): watch.sh calls the quiet gate after the clip
# <label>-<gate token> (the last warm clip before the first timed one) and marks each clip's end.
# Exit: job1847.sh's code goes to t1868/jobs/<name>.rc. For the broker 0 where nothing was opened or the chips were
# closed cleanly (2 3 4 76, 6 with ROWS-FAILED); 7 and 75 stay (job.sh maps them); anything else is a failure.
set -u
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1847; K=$T/t1868
name=${1:?job name}; LABEL=${2:?label}; PLAN=${3:?plan}; GATE=${4:?gate token}
mkdir -p $K/jobs || exit 2
now=$(date +%s); left=$((${BROKER_JOB_DEADLINE:-$((now + 560))} - now - 8)); [ $left -le 560 ] || left=560
[ $left -ge 150 ] || { echo "r1: $left s left, under 150: nothing opened" > $K/jobs/$name.log; echo 75 > $K/jobs/$name.rc; exit 75; }
$Q/job1847.sh flash $name $left $LABEL $PLAN served-sol5d1-bd5ff4ccf50e-a29b7b89691c.env flash > $K/jobs/$name.log 2>&1 &
CH=$!
trap 'kill -TERM $CH 2> /dev/null' TERM INT HUP
bash $K/watch.sh $CH $Q/jobs/$name/flash.log "T1205 clip $LABEL-$GATE:" "T1205 clip $LABEL-" $K/jobs/$name.clips &
WP=$!
while :; do wait $CH; rc=$?; kill -0 $CH 2> /dev/null || break; done
wait $WP 2> /dev/null
echo $rc > $K/jobs/$name.rc
tail -n 4 $K/jobs/$name.log
case $rc in 2 | 3 | 4 | 76) exit 0 ;; esac
[ $rc = 6 ] && [ -f $Q/out/$LABEL/ROWS-FAILED ] && exit 0
exit $rc
