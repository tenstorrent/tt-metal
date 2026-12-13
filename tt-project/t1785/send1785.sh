#!/bin/bash
# send1785.sh <tag> <budget at most 570> <lx|hf>: one job1785.sh on yyz2-d30u08 under the box's shared lock (the lane
# has no broker), from task 1761's sendda1761.sh. Lets a waiting job of task 1783 go first (the lock is taken in turn,
# and a holder or waiter seen at the probe is written to the gate file). Copies the driver and the job script first
# (small files, under the held lock, before the job starts), brings back logs and rows (clips and raw frames stay on
# the box). Exit: the job's (0 done, 7 send again, 6 failed), 75 not now, 255 not started or no rc read.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/ref-cells-base; BOX=yyz2-d30u08
HERE=$(cd "$(dirname "$0")" && pwd)
T=/mnt/raid/smarton/fasth3-d30u08; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
if [ "${1:-}" != --held ]; then
  TAG=${1:?tag}; BUDGET=${2:?budget}
  [ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
  mkdir -p $D/jobs
  ttp lock --probe $BOX > $D/jobs/$TAG.gate 2>&1
  ttp occupancy $BOX --step test >> $D/jobs/$TAG.gate 2>&1 || { echo "send1785: occupancy says not now: $(tail -n 1 $D/jobs/$TAG.gate | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
  exec ttp lock --timeout 600 $BOX -- bash $HERE/send1785.sh --held "$@"
fi
shift; TAG=$1; BUDGET=$2; M=$3
$P/harness/bin/fasth3-warm-cover $BOX > $D/jobs/$TAG.cover 2>&1 || { echo "send1785: warm-cover says not now: $(tail -n 1 $D/jobs/$TAG.cover | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
timeout 40 $S $BOX "mkdir -p $T/in/t1785" > $D/jobs/$TAG.stage 2>&1; timeout 60 rsync -a --timeout=40 -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $HERE/drive1785.py $HERE/prompt.txt $BOX:$T/in/t1785/ >> $D/jobs/$TAG.stage 2>&1 &&
  timeout 60 rsync -a --timeout=40 -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $HERE/job1785.sh $BOX:$T/bin/ >> $D/jobs/$TAG.stage 2>&1 ||
  { echo "send1785: copy failed: $(tail -n 1 $D/jobs/$TAG.stage | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
t0=$(date +%s); rc=
timeout 40 $S $BOX "rm -f $T/jobs/job1785-$TAG.rc; setsid nohup bash -c 'bash $T/bin/job1785.sh $TAG $BUDGET $M > $T/jobs/job1785-$TAG.log 2>&1; echo \$? > $T/jobs/job1785-$TAG.rc' < /dev/null > /dev/null 2>&1 & echo started" > $D/jobs/$TAG.start 2>&1
grep -q started $D/jobs/$TAG.start || { echo "send1785: $TAG not started: $(tail -n 1 $D/jobs/$TAG.start | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
while [ $(date +%s) -lt $((t0 + BUDGET + 60)) ]; do
  sleep 20
  rc=$(timeout 25 $S $BOX "cat $T/jobs/job1785-$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
  case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
done
timeout 40 $S $BOX "cat $T/jobs/job1785-$TAG.log" > $D/jobs/$TAG.log 2>&1
mkdir -p $D/out
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" --exclude 'raw/' --exclude '*.yuv' --exclude '*.mp4' --exclude '*.wav' --exclude '*.npy' --max-size=60m $BOX:$T/t1785/out/ $D/out/ >> $D/jobs/$TAG.log 2>&1
echo "send1785: $TAG rc ${rc:-none read} after $(($(date +%s) - t0)) s" >> $D/jobs/$TAG.log
tail -n 6 $D/jobs/$TAG.log | cut -c1-240
$P/harness/bin/fasth3-box-hours add $BOX 1785 $(($(date +%s) - t0)) "first + last with a reference, cell and twin, $M (job $TAG)" > /dev/null 2>&1
exit ${rc:-255}
