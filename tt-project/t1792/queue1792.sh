#!/bin/bash
# queue1792.sh (box side): the four authors' CPU renders of task 1792 one after the other, one render at a time:
# text 6 steps, first + last 6 steps, then the card's 4-step grid for both (update of 15:56 PST, message id 5511).
# A render that is DONE is skipped; the queue stops at the first render that does not end with rc 0 (75 = it yielded
# to a job of another owner: the saved forwards stay, start the queue again later).
# Start: send1792.sh queue. State: $T/detach/queue.log, queue.rc, queue.pid.
T=$(cd "$(dirname "$0")/.." && pwd); Q=$T/detach; mkdir -p $Q; echo $$ > $Q/queue.pid; rc=0
for j in ${JOBS:-text:6 fl:6 text:4 fl:4}; do
  c=${j%%:*}; n=${j##*:}
  echo "$(date -u +%FT%TZ) start $c f$n" >> $Q/queue.log
  STEPS=$n bash $T/bin/job1792.sh $c >> $Q/ref-$c-f$n.log 2>&1; rc=$?
  echo "$(date -u +%FT%TZ) end $c f$n rc $rc" >> $Q/queue.log
  [ $rc = 0 ] || break
done
echo $rc > $Q/queue.rc
