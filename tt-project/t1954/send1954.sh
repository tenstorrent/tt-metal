#!/bin/bash
# Task 1954: the yyz2-c21u08 route (order 6516: this box first). Only through tt-buddy's broker with
# templates/broker-box/send.sh (device-lint, ttp occupancy, -t 600 --preemptable, budget 570 s; never a direct run).
#   send1954.sh usable              exit 0: the box answers, the kit is staged there and no stream holds the box
#   send1954.sh prof <tag>          the warm-up and profile job (host timers, stack sampler; no seconds row from it)
#   send1954.sh ab <tag> <tree>     the A/B job with BROKER_BOX_QUIET=1: the noise draw in line against early, on <tree>
# One job a call. After it its rows, logs, clips, key planes and profile files come back to <data>/out/<tag> and, for
# the A/B job, the QUIET row to its QUIET file. Task 1946's staging on the box is only read.
set -uo pipefail
MODE=${1:?usable|prof|ab}; TAG=${2:-}; TREE=${3:-}
Q=/home/smarton/fasth3/data/t1954; H=/home/smarton/fasth3/tt-metal/tt-project/harness; BOX=yyz2-c21u08
T=/mnt/raid/smarton/fasth3-c21u08; RQ=$T/t1954
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
export BROKER_BOX_STATE=$Q/broker
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') c21: $*" | tee -a $Q/chain-steps.log; }
case $MODE in
usable)
  timeout 40 $SSH -n $BOX "test -s $RQ/job.env && bash $RQ/job/job1954.sh x check > /dev/null" || exit 1
  timeout 40 $H/bin/ttp occupancy $BOX --step test > /dev/null 2>&1 || exit 1
  exit 0 ;;
prof) QT=0; WHAT="t1954 prof: ErosMax plain first + last, warm-up and host timers" ;;
ab) QT=1; WHAT="t1954 ab: ErosMax plain first + last, LCM noise drawn in line against early"; : "${TREE:?ab needs the tree}" ;;
*) echo "send1954.sh usable | prof <tag> | ab <tag> <tree>" >&2; exit 2 ;;
esac
: "${TAG:?tag}"
mkdir -p $Q/broker $Q/out
O=$Q/out/$TAG; n=0
while :; do
  BROKER_BOX_QUIET=$QT bash $H/templates/broker-box/send.sh run $BOX 1954 $TAG 570 "$WHAT" -- \
    bash $RQ/job/job1954.sh $TAG $MODE $TREE >> $Q/c21-send.log 2>&1; c=$?
  # 75: nothing was sent or the look gave up (occupancy, a HOLD file, no route): the same tag again, a sent job is adopted.
  # A job that itself ended 75 (it opened nothing) is not sent again.
  [ $c = 75 ] && ! grep -qs '^RC 75 ' $Q/broker/$TAG.rec || break
  n=$((n + 1)); [ $n -le 20 ] || break
  sleep 60
done
mkdir -p $O
timeout 900 rsync -a --timeout=60 -e "$SSH" --include='*/' --include='rows.jsonl' --include='run.log' --include='*.mp4' --include='*.npy' --include='*.json' \
  --exclude='*' $BOX:$RQ/out/$TAG/ $O/ >> $Q/c21-send.log 2>&1 || say "$TAG: the copy back did not finish"
timeout 40 $SSH -n $BOX "cat $RQ/jobs/$TAG/RESULT; df -BG --output=avail /mnt/raid | tail -n 1" > $O/RESULT 2>> $Q/c21-send.log
if [ $QT = 1 ]; then
  timeout 40 $SSH -n $BOX "grep -F 't1954-$TAG' $T/quiet/rows.log | tail -n 1" > $O/QUIET.new 2>> $Q/c21-send.log && [ -s $O/QUIET.new ] && mv $O/QUIET.new $O/QUIET
fi
say "$TAG ($MODE): exit $c, $(cat $Q/broker/$TAG.rec 2> /dev/null | tr '\n' ' '), $(grep -c '"row": "clip"' $O/rows.jsonl 2> /dev/null) clip rows, $(tr '\n' ' ' < $O/RESULT 2> /dev/null)"
$H/bin/ttp progress report result --key c21-$TAG "yyz2-c21u08 job $TAG ($MODE): exit $c" > /dev/null 2>&1
exit $c
