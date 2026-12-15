#!/bin/bash
# r1895c.sh: r1895.sh for the lane on yyz2-c21u08 (yyz2-d30u08 was lost, owner's word 2026-12-15, message id 6290). Two changes: the lane folder and its own name in the ident list.
# r1895.sh (task 1895: r1882.sh with the kit folder t1895, plus the .ident and .libs records; no quiet option:
# quality jobs, their seconds are not clean). Below, the text of r1882.sh <job name> <label ending in -served> <plan> <gate token>: task 1882, Flash with NVIDIA's Sol schedule
# (arm nvsched of job1882.sh: forwards 1-2 dense, the rest sparse, tau 1.25, blocks 0, 1, 45, 46 dense) on the
# ltx-rt tree t1847/tree-bd5ff4ccf50e. A copy of task 1868's r1.sh with the kit folder t1882. It runs inside the
# broker job under quiet.sh (send.sh with BROKER_BOX_QUIET=1): watch.sh calls the quiet gate after the clip
# <label>-<gate token> (the warm clip) and marks each clip's end with the load and the chip clock.
# Exit: job1882.sh's code goes to t1882/jobs/<name>.rc. For the broker 0 where nothing was opened or the chips were
# closed cleanly (2 3 4 76, 6 with ROWS-FAILED); 7 and 75 stay (job.sh maps them); anything else is a failure.
set -u
T=/mnt/raid/smarton/fasth3-c21u08; K=$T/t1895
name=${1:?job name}; LABEL=${2:?label}; PLAN=${3:?plan}; GATE=${4:?gate token}
mkdir -p $K/jobs || exit 2
now=$(date +%s); left=$((${BROKER_JOB_DEADLINE:-$((now + 560))} - now - 8)); [ $left -le 560 ] || left=560
[ $left -ge 150 ] || { echo "r1895: $left s left, under 150: nothing opened" > $K/jobs/$name.log; echo 75 > $K/jobs/$name.rc; exit 75; }
echo "clk at start: $(cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}') load $(cut -d' ' -f1 /proc/loadavg) $(date +%s)" > $K/jobs/$name.clk
$K/job1895.sh flash $name $left $LABEL $PLAN nvsched-bd5ff4ccf50e-a29b7b89691c.env flash > $K/jobs/$name.log 2>&1 &
CH=$!
# task 1895: what this job ran with (files of the kit, pictures, cases, the arm's keys) and what it loaded
sha256sum $K/drive1895.py $K/job1895.sh $K/r1895c.sh $K/cases1895.json $K/frames/*.png $K/tasks/*.env $T/t1847/tree-bd5ff4ccf50e/COMMIT > $K/jobs/$name.ident 2>&1
bash $K/libs1895.sh $CH $K/jobs/$name/flash.log "T1205 clip $LABEL-$GATE:" $K/jobs/$name.libs &
LP=$!
trap 'kill -TERM $CH 2> /dev/null' TERM INT HUP
bash $K/watch.sh $CH $K/jobs/$name/flash.log "T1205 clip $LABEL-$GATE:" "T1205 clip $LABEL-" $K/jobs/$name.clips &
WP=$!
while :; do wait $CH; rc=$?; kill -0 $CH 2> /dev/null || break; done
wait $WP 2> /dev/null
wait $LP 2> /dev/null
echo $rc > $K/jobs/$name.rc
tail -n 4 $K/jobs/$name.log
case $rc in 2 | 3 | 4 | 76) exit 0 ;; esac
[ $rc = 6 ] && [ -f $K/out/$LABEL/ROWS-FAILED ] && exit 0
exit $rc
