#!/bin/bash
# voice1886.sh <lx|eros> <before|after>
# Task 1886, box side (yyz2-d30u08): one device job = one cell on one side = one model load, with a reference voice.
# It is the command of the broker kit's job.sh (templates/broker-box/job.sh):
#   send.sh run yyz2-d30u08 1886 <tag> 570 "<what>" -- bash /mnt/raid/smarton/fasth3-d30u08/t1886/bin/voice1886.sh <cell> <side>
#   lx    LightX2V, 4 forwards, reference route (lx1886.sh, from tt-project/t1749/job1749.sh `lx <arm> ref`)
#   eros  ErosMax split recipe, two passes, the card's file (eros1886.sh, from the lane's bin/job1856.sh; in/voice.procs)
#   side  before = tree-cfce12888e58, after = tree-7fb3b2075fbd, both on build-a29b7b89691c
# The deadline is job.sh's BROKER_JOB_DEADLINE; the cell's script gets what is left of it less 8 s (560 s at most) as
# its budget and stops itself inside it. The tag is BROKER_JOB_TAG. The cell's script writes to
# t1886/out/<side>/<cell>.log (appended over resends); every 10 s a line with the 1-minute load and the chips' clock
# goes to that log and to this job's output. A SIGTERM (job.sh sends one at the budget) goes on to the cell's script,
# which stops its driver by its stop file and waits for the driver's own device close.
# Exit, as job.sh reads it: 0 done; 7 stopped on time, send again; 75 nothing opened (busy, or the cell's script ended
# 2 usage, 3 a file is missing or 4 chips: its own code is in t1886/out/<side>/<cell>.rc and in the log, fix it before
# the next send); anything else (6) a failure.
set -u
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1886
CELL=${1:-}; SIDE=${2:-}
case $CELL in lx | eros) ;; *) echo "voice1886: usage: voice1886.sh <lx|eros> <before|after>; nothing opened"; exit 75 ;; esac
case $SIDE in before | after) ;; *) echo "voice1886: usage: voice1886.sh <lx|eros> <before|after>; nothing opened"; exit 75 ;; esac
TAG=${BROKER_JOB_TAG:-manual}; TAG=${TAG//[!A-Za-z0-9_-]/-}
mkdir -p $Q/out/$SIDE || { echo "voice1886: no folder $Q/out/$SIDE; nothing opened"; exit 75; }
LOG=$Q/out/$SIDE/$CELL.log; RCF=$Q/out/$SIDE/$CELL.rc
now=$(date +%s); left=$((${BROKER_JOB_DEADLINE:-$((now + 568))} - now - 8)); [ $left -le 560 ] || left=560
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}'; }
both() { echo "$*"; echo "$*" >> $LOG; }
both "voice1886 $TAG: cell $CELL, side $SIDE, $left s for the cell's script, epoch $now, load1 $(cut -d' ' -f1 /proc/loadavg), clk $(clk)"
[ $left -ge 150 ] || { both "voice1886: $left s left, under 150: nothing opened"; echo 75 > $RCF; exit 75; }
case $CELL in
lx) bash $Q/bin/lx1886.sh $TAG $left $SIDE >> $LOG 2>&1 & ;;
eros) bash $Q/bin/eros1886.sh run $TAG $left $SIDE voice.procs >> $LOG 2>&1 & ;;
esac
CH=$!
trap 'kill -TERM $CH 2> /dev/null' TERM INT HUP
i=0
while :; do
  sleep 5 > /dev/null 2>&1 < /dev/null &
  wait $!
  kill -0 $CH 2> /dev/null || break
  i=$((i + 1)); [ $((i % 2)) != 0 ] || both "hb $(date +%s) $(($(date +%s) - now)) s load1 $(cut -d' ' -f1 /proc/loadavg) clk $(clk)"
done
wait $CH; rc=$?
echo $rc > $RCF
tail -n 12 $LOG | cut -c1-300
both "voice1886 $TAG: cell $CELL, side $SIDE: the cell's script ended $rc after $(($(date +%s) - now)) s, load1 $(cut -d' ' -f1 /proc/loadavg), clk $(clk)"
case $rc in
2 | 3 | 4) echo "voice1886: $rc is 2 usage, 3 a file is missing or 4 chips, nothing was opened: 75 for job.sh; fix it before the next send"; exit 75 ;;
esac
exit $rc
