#!/bin/bash
# t1725, blx04 side: one hold of yyz2-d30u08 (ttp lock) = one runbox1725.sh call there, body at most 570 s.
#   send1725.sh <tag> <budget s, at most 570> pair|srv <base tree> <head tree> [keepdone]
#   send1725.sh <tag> <budget s> case <head tree>
# Exit: the runner's (0 done, 7 out of time, 6 failed, 75 busy, 4 chips missing); 254 not started (nothing ran);
# 253 the runner is still alive at budget + 90 s (hung: no reset by us, a note to Quad); 252 the route went down.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1725
D=${T1725_L:-/home/smarton/fasth3/data/t1725/box}; S="ssh -o BatchMode=yes -o ConnectTimeout=12"; ME=$(readlink -f "$0")
if [ "${1:-}" != --held ]; then
  TAG=${1:?tag}; BUDGET=${2:?budget}
  [ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
  mkdir -p $D/jobs
  cd /home/smarton/fasth3/tt-metal && exec ttp lock --timeout ${T1725_LOCK_WAIT:-1500} $BOX -- bash $ME --held "$@"
fi
shift; TAG=$1; BUDGET=$2; shift 2
t0=$(date +%s); rc=
# a stop of this hold (urgent work wants the box) ends the body cleanly: TERM to the runner, which passes it on
trap 'timeout 25 $S $BOX "kill -TERM \$(cat $Q/jobs/run-$TAG.pid) 2> /dev/null"; STOPPED=1' TERM HUP INT
STOPPED=0
timeout 40 $S $BOX "rm -f $Q/jobs/run-$TAG.rc; setsid nohup $Q/runbox1725.sh $TAG $BUDGET $* > $Q/jobs/run-$TAG.log 2>&1 < /dev/null & echo started" > $D/jobs/$TAG.start 2>&1
grep -q started $D/jobs/$TAG.start || { echo "send1725: $TAG not started: $(head -n 2 $D/jobs/$TAG.start | tr '\n' ' ' | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 254; }
while [ $(date +%s) -lt $((t0 + BUDGET + 90)) ]; do
  sleep 20 & wait $!
  rc=$(timeout 25 $S $BOX "cat $Q/jobs/run-$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
  case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
done
timeout 40 $S $BOX "cat $Q/jobs/run-$TAG.log" > $D/jobs/$TAG.log 2>&1
el=$(($(date +%s) - t0))
if [ -z "$rc" ]; then
  alive=$(timeout 25 $S $BOX "kill -0 \$(cat $Q/jobs/run-$TAG.pid) 2> /dev/null && echo alive || echo gone" 2> /dev/null | head -n 1)
  case $alive in alive) rc=253 ;; gone) rc=6 ;; *) rc=252 ;; esac
  echo "send1725: $TAG no rc file after $el s; the runner is ${alive:-not reachable}" >> $D/jobs/$TAG.log
fi
echo "send1725: $TAG rc $rc after $el s (stop asked: $STOPPED)" >> $D/jobs/$TAG.log
$P/harness/bin/fasth3-box-hours add $BOX 1725 $el "audio ref cut 4, $1 (job $TAG)" > /dev/null 2>&1
grep -a 'job1725\|runbox1725\|PERF audio_encode\|send1725' $D/jobs/$TAG.log | tail -n 14 | cut -c1-260
exit $rc
