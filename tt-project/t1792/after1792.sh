#!/bin/bash
# after1792.sh (box side, task 1792, run 7165): a control for the rows against the authors' float32 run. Once the
# ordered renders have all ended (text 6, text 4, first + last 4, first + last 6), the authors' own code runs the
# text request again in bfloat16, the format they ship and load, from the same noise: 4 steps, then 6. Their bf16
# run against their float32 run says how far number format alone moves the result.
# One render at a time: it starts nothing while the queue or its tail lives, and nothing unless ref-fl-s42/DONE
# is there. A file skip-bf16 in the folder puts it off; an empty file stop pauses a render between two forwards.
# State: detach/after.log, after.rc, after.pid.
T=$(cd "$(dirname "$0")/.." && pwd); Q=$T/detach
echo $$ > $Q/after.pid
log() { echo "$(date -u +%FT%TZ) after: $*" >> $Q/after.log; }
alive() { local p; p=$(cat "$1" 2> /dev/null) || return 1; [ -n "$p" ] && [ -d /proc/$p ] && grep -qaE 'queue1792|tail1792' /proc/$p/cmdline 2> /dev/null; }
log "waits for the queue and its tail, then text in bfloat16 at steps ${NS:-4 6}"
while alive $Q/queue.pid || alive $Q/tail.pid; do sleep 30; done
sleep 45; while alive $Q/queue.pid || alive $Q/tail.pid; do sleep 30; done
rc=0
if [ ! -e $T/ref-fl-s42/DONE ]; then log "ref-fl-s42/DONE is not there (queue rc $(cat $Q/queue.rc 2> /dev/null)): nothing starts"; echo 7 > $Q/after.rc; exit 0; fi
for n in ${NS:-4 6}; do
  if [ -e $T/skip-bf16 ]; then log "skip-bf16 is there: text f$n bf16 does not start"; rc=9; break; fi
  log "start text f$n bf16"
  DTYPE=bfloat16 STEPS=$n bash $T/bin/job1792.sh text >> $Q/ref-text-f$n-bf16.log 2>&1; rc=$?
  log "end text f$n bf16 rc $rc"
  [ $rc = 0 ] || break
done
echo $rc > $Q/after.rc
