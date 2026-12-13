#!/bin/bash
# send1756.sh <tag> <budget at most 570> <man|woman>: one job1756.sh on yyz2-d30u08 under the box's shared lock
# (the lane has no broker), from task 1749's send1749.sh. Brings back the logs and rows (the sound arrays and clips
# come with fetch1756.sh, outside the device lock). Exit: the job's (0 done, 7 send again), 75 not now,
# 255 not started or no rc read.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/voice-cardfile; BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
if [ "${1:-}" != --held ]; then
  TAG=${1:?tag}; BUDGET=${2:?budget}
  [ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
  mkdir -p $D/jobs
  ttp occupancy $BOX --step test > $D/jobs/$TAG.gate 2>&1 || { echo "send1756: occupancy says not now: $(tail -n 1 $D/jobs/$TAG.gate | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
  exec ttp lock --timeout 600 $BOX -- bash $P/t1756/send1756.sh --held "$@"
fi
shift; TAG=$1; BUDGET=$2; PIC=$3
$P/harness/bin/fasth3-warm-cover $BOX > $D/jobs/$TAG.cover 2>&1 || { echo "send1756: warm-cover says not now: $(tail -n 1 $D/jobs/$TAG.cover | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
t0=$(date +%s); rc=
timeout 40 $S $BOX "rm -f $T/jobs/job1756-$TAG.rc; setsid nohup bash -c 'bash $T/t1756/job1756.sh $TAG $BUDGET $PIC > $T/jobs/job1756-$TAG.log 2>&1; echo \$? > $T/jobs/job1756-$TAG.rc' < /dev/null > /dev/null 2>&1 & echo started" > $D/jobs/$TAG.start
grep -q started $D/jobs/$TAG.start || { echo "send1756: $TAG not started: $(tail -n 1 $D/jobs/$TAG.start | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
while [ $(date +%s) -lt $((t0 + BUDGET + 60)) ]; do
  sleep 20
  rc=$(timeout 25 $S $BOX "cat $T/jobs/job1756-$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
  case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
done
timeout 40 $S $BOX "cat $T/jobs/job1756-$TAG.log" > $D/jobs/$TAG.log 2>&1
mkdir -p $D/out
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" --exclude '*-part-*' --max-size=8m --exclude '*.mp4' --exclude '*.wav' --exclude 'wav/' $BOX:$T/t1756/out/ $D/out/ >> $D/jobs/$TAG.log 2>&1
echo "send1756: $TAG rc ${rc:-none read} after $(($(date +%s) - t0)) s" >> $D/jobs/$TAG.log
tail -n 6 $D/jobs/$TAG.log | cut -c1-240
$P/harness/bin/fasth3-box-hours add $BOX 1756 $(($(date +%s) - t0)) "ErosMax card file against v1t, reference jobs with sound, $PIC's picture (job $TAG)" > /dev/null 2>&1
exit ${rc:-255}
