#!/bin/bash
# queue2-1792.sh: the second authors' render queue of task 1792 (order o900, 20:07 PST 12-13), on yyz2-d35u02.
# JOBS2 is a list of case:steps:dtype (fl:4:float32 text:4:bfloat16); one render at a time through job1792.sh, which
# takes LANE, CPUS and THREADS from the environment. Stops at the first render that does not end with rc 0 (75 = a
# pause by the stop file or by the guard when another project's process takes a chip: the same call resumes it).
T=$(cd "$(dirname "$0")/.." && pwd); Q=$T/detach; mkdir -p $Q; echo $$ > $Q/queue.pid; rc=0; rm -f $Q/queue.rc
for j in ${JOBS2:?a list of case:steps:dtype}; do
  IFS=: read -r c n d <<< "$j"
  echo "$(date -u +%FT%TZ) start $c f$n $d" >> $Q/queue.log
  DTYPE=$d STEPS=$n bash $T/bin/job1792.sh $c >> $Q/ref-$c-f$n-$d.log 2>&1; rc=$?
  echo "$(date -u +%FT%TZ) end $c f$n $d rc $rc" >> $Q/queue.log
  [ $rc = 0 ] || break
done
echo $rc > $Q/queue.rc
