#!/bin/bash
# send1749.sh <tag> <budget at most 570> <lx|eros|card> <tip|off|cut4> [both|ref]: one job1749.sh on yyz2-d30u08
# under the box's shared lock (the lane has no broker), from task 1744's send1744.sh. Brings back the logs and
# rows (no clips). Exit: the job's (0 done, 7 send again), 75 not now, 255 not started or no rc read.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1749; BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
if [ "${1:-}" != --held ]; then
  TAG=${1:?tag}; BUDGET=${2:?budget}
  [ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
  mkdir -p $D/jobs
  ttp occupancy $BOX --step test > $D/jobs/$TAG.gate 2>&1 || { echo "send1749: occupancy says not now: $(tail -n 1 $D/jobs/$TAG.gate | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
  exec ttp lock --timeout 600 $BOX -- bash $P/t1749/send1749.sh --held "$@"
fi
shift; TAG=$1; BUDGET=$2; M=$3; ARM=$4; PARTS=${5:-both}
$P/harness/bin/fasth3-warm-cover $BOX > $D/jobs/$TAG.cover 2>&1 || { echo "send1749: warm-cover says not now: $(tail -n 1 $D/jobs/$TAG.cover | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
t0=$(date +%s); rc=
timeout 40 $S $BOX "rm -f $T/jobs/job1749-$TAG.rc; setsid nohup bash -c 'bash $T/t1749/job1749.sh $TAG $BUDGET $M $ARM $PARTS > $T/jobs/job1749-$TAG.log 2>&1; echo \$? > $T/jobs/job1749-$TAG.rc' < /dev/null > /dev/null 2>&1 & echo started" > $D/jobs/$TAG.start 2>&1
grep -q started $D/jobs/$TAG.start || { echo "send1749: $TAG not started: $(tail -n 1 $D/jobs/$TAG.start | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
while [ $(date +%s) -lt $((t0 + BUDGET + 60)) ]; do
  sleep 20
  rc=$(timeout 25 $S $BOX "cat $T/jobs/job1749-$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
  case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
done
timeout 40 $S $BOX "cat $T/jobs/job1749-$TAG.log" > $D/jobs/$TAG.log 2>&1
mkdir -p $D/out
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" --exclude '*-part-*' --max-size=8m --exclude '*.mp4' --exclude '*.wav' $BOX:$T/t1749/out/ $D/out/ >> $D/jobs/$TAG.log 2>&1
echo "send1749: $TAG rc ${rc:-none read} after $(($(date +%s) - t0)) s" >> $D/jobs/$TAG.log
tail -n 6 $D/jobs/$TAG.log | cut -c1-240
$P/harness/bin/fasth3-box-hours add $BOX 1749 $(($(date +%s) - t0)) "voice overhead table $M $ARM (job $TAG)" > /dev/null 2>&1
exit ${rc:-255}
