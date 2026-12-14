#!/bin/bash
# reads1882.sh: runs the flicker reads (flick1882.sh) and the background / sheets reads (look1882.sh) of every label
# as its clips arrive; both skip what is finished and what is not yet complete. One CPU process at a time (the
# scripts go through fasth3-cpu). Ends two rounds after the fetch has ended. Run under `ttp detach`.
cd /home/smarton/fasth3/tt-metal || exit 1
RC=tt-project/state/runs/7337/fetch1882.rc; n=0; after=0
while [ $n -lt 60 ]; do
  [ -e $RC ] && after=$((after + 1))
  for l in t1882at-served t1882bt-served t1882ct-served t1882bf-served t1882af-served; do
    bash tt-project/t1882/flick1882.sh $l > /dev/null 2>&1; echo "round $n flick $l rc $? $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
    bash tt-project/t1882/look1882.sh $l > /dev/null 2>&1; echo "round $n look $l rc $? $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
  done
  [ $after -ge 2 ] && break
  n=$((n + 1)); sleep 20
done
echo "reads ended $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
