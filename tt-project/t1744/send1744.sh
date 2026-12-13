#!/bin/bash
# t1744, host side: one job on yyz2-d30u08 under the lane lock (no broker there), one model's pair per job.
#   bash tt-project/t1744/send1744.sh <tag> <budget s, at most 570> <lx|eros> [warm rungs] [plan]
# Box side job1744.sh runs detached; its exit code is read every 20 s inside the lock hold. Log copy:
# /home/smarton/fasth3/data/t1744/jobs/<tag>.log; the box's out/ folder is copied back to data/t1744/out/.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1744; BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
if [ "${1:-}" != --held ]; then
  TAG=${1:?tag}; BUDGET=${2:?budget}
  [ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
  mkdir -p $D/jobs
  ttp occupancy $BOX --step test > $D/jobs/$TAG.gate 2>&1 || { echo "send1744: occupancy says not now: $(tail -n 1 $D/jobs/$TAG.gate | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
  exec ttp lock --timeout 600 $BOX -- bash $P/t1744/send1744.sh --held "$@"
fi
shift; TAG=$1; BUDGET=$2; M=$3; WARM=${4:-}; PLAN=${5:-}
t0=$(date +%s); rc=
timeout 40 $S $BOX "rm -f $T/jobs/job1744-$TAG.rc; setsid nohup bash -c 'bash $T/t1744/job1744.sh $TAG $BUDGET $M $WARM $PLAN > $T/jobs/job1744-$TAG.log 2>&1; echo \$? > $T/jobs/job1744-$TAG.rc' < /dev/null > /dev/null 2>&1 & echo started" > $D/jobs/$TAG.start 2>&1
grep -q started $D/jobs/$TAG.start || { echo "send1744: $TAG not started: $(head -n 2 $D/jobs/$TAG.start | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
while [ $(date +%s) -lt $((t0 + BUDGET + 60)) ]; do
  sleep 20
  rc=$(timeout 25 $S $BOX "cat $T/jobs/job1744-$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
  case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
done
timeout 40 $S $BOX "cat $T/jobs/job1744-$TAG.log" > $D/jobs/$TAG.log 2>&1
mkdir -p $D/out
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" --exclude '*-part-*' $BOX:$T/t1744/out/ $D/out/ >> $D/jobs/$TAG.log 2>&1
echo "send1744: $TAG rc ${rc:-none read} after $(($(date +%s) - t0)) s" >> $D/jobs/$TAG.log
tail -n 6 $D/jobs/$TAG.log | cut -c1-240
$P/harness/bin/fasth3-box-hours add $BOX 1744 $(($(date +%s) - t0)) "kept-encoder check $M pair (job $TAG)" > /dev/null 2>&1
exit ${rc:-255}
