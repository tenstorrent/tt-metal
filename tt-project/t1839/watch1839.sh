#!/bin/bash
# watch1839.sh <chain pid>: update 21:20 PST 12-13 (tt-buddy's broker install takes the lock of yyz2-d30u08 after our
# job): the chain must not send job 1 again and queue on the lock behind the install. When job 1's line in $C/RCS
# shows a code other than 0, the chain (our own process, by its pid) gets TERM between jobs: its trap stops no job
# then (CUR is empty) and it exits 143. With code 0 the chain fetches and ends by itself. Never stops a device job.
C=/home/smarton/fasth3/data/flash-4step-twothirds/chain1839
pid=$1; n=0
while [ $n -lt 900 ]; do n=$((n+1))
  if [ -s $C/RCS ]; then
    rc=$(tail -n 1 $C/RCS | cut -d' ' -f2)
    if [ "$rc" != 0 ]; then
      kill -0 "$pid" 2>/dev/null && kill -TERM "$pid" && echo "WATCH1839 chain $pid told to end after rc $rc (no second send)"
    else echo "WATCH1839 rc 0: nothing to do"; fi
    echo "WATCH1839 DONE"; exit 0
  fi
  kill -0 "$pid" 2>/dev/null || { echo "WATCH1839 chain $pid is gone"; echo "WATCH1839 DONE"; exit 0; }
  sleep 1
done
echo "WATCH1839 DONE (time over)"; exit 0
