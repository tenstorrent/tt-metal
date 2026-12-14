#!/bin/bash
# mid1792.sh (box side, task 1792, run 7194): the order of 21:10 PST 12-13 (message id 5636) makes the cause of the
# drift against the authors the first priority, drops the 6-step bf16 control here (task 1843 runs it on yyz2-d30u08)
# and keeps the 4-step one. This script takes the place of tail1792.sh and after1792.sh: once the running queue has
# ended with rc 0 (text f4 in float32 is done), the authors' code runs the 4-step text request again in bfloat16 from
# the same noise; then the 6-step first + last render follows as before. One render at a time.
# The control must not cost the 6-step first + last rows their time: it is ended (its own render, by its pid) when
# after 20 minutes it has done under 12 blocks of forward 1 (over an hour a forward), or at CAP (00:30 PST 12-14).
# The forwards it saved stay and are compared. A file skip-bf16 puts it off; an empty file stop pauses a render
# (then nothing more starts; to go on: echo 0 > detach/queue.rc, then start this script again).
T=$(cd "$(dirname "$0")/.." && pwd); Q=$T/detach; P=$(cat $Q/queue.pid); CAP=${CAP:-1797237000}
echo $$ > $Q/tail.pid
log() { echo "$(date -u +%FT%TZ) mid: $*" >> $Q/queue.log; }
log "waits for the queue (pid $P), then text f4 bf16, then fl f6"
while [ -d /proc/$P ] && grep -qa queue1792.sh /proc/$P/cmdline 2> /dev/null; do sleep 20; done
rc=$(cat $Q/queue.rc 2> /dev/null || echo none)
if [ "$rc" != 0 ]; then log "the queue ended with rc $rc: nothing starts"; exit 0; fi
O=$T/ref-text-s42-f4-bf16
if [ -e $T/ref-text-s42-f4/DONE ] && [ ! -e $T/skip-bf16 ] && [ ! -e $O/DONE ]; then
  log "start text f4 bf16"
  DTYPE=bfloat16 STEPS=4 bash $T/bin/job1792.sh text >> $Q/ref-text-f4-bf16.log 2>&1 &
  J=$!; t0=$(date +%s); why=
  while [ -d /proc/$J ]; do
    sleep 30; now=$(date +%s); el=$((now - t0))
    if [ $now -ge $CAP ]; then why="the cap (00:30 PST 12-14) is reached"
    elif [ $el -ge 1200 ] && [ $el -lt 1260 ]; then
      n=$(grep -c '"forward": 1,' $O/progress.jsonl 2> /dev/null); [ "${n:-0}" -ge 3 ] || why="under 12 blocks of forward 1 in 20 minutes"
    fi
    [ -z "$why" ] || { log "text f4 bf16 is ended by this script: $why; saved forwards: $(ls $O/forward??.pt 2> /dev/null | wc -l)"; kill $J 2> /dev/null; break; }
  done
  wait $J; b=$?
  log "end text f4 bf16 rc $b"
  if [ $b = 75 ]; then log "paused: fl f6 is not started"; echo 75 > $Q/queue.rc; exit 0; fi
else
  log "text f4 bf16 does not start (float32 twin DONE: $(ls $T/ref-text-s42-f4/DONE 2> /dev/null | wc -l), skip-bf16: $(ls $T/skip-bf16 2> /dev/null | wc -l), already DONE: $(ls $O/DONE 2> /dev/null | wc -l))"
fi
rm -f $T/defer
log "fl f6 starts"
JOBS=fl:6 exec bash $T/bin/queue1792.sh
