#!/bin/bash
# Task 1916: takes this task's own two jobs that still wait in yyz2-d30u08's broker queue out of it (336 `sec`, 340
# `lxvs`). Both were sent for build-91b739f8f40b, whose kernel cache is cold on the box: job 334 ran out of its time
# limit there and the broker's post-job reset did not bring the mesh back. Only a job whose command names this task's
# folder and that still waits or runs is ended; nothing else on the box is touched.
BOX=yyz2-d30u08
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX '
for j in 336 340; do
  s=$(tt-device-mcp status -j $j 2>&1 | tr "\n" " ")
  case "$s" in
    *fasth3-d30u08/t1916/*) ;;
    *) echo "cancel-cold: job $j is not a job of task 1916 here: left alone"; continue ;;
  esac
  if echo "$s" | grep -qE "Status: +(queued|running)"; then
    tt-device-mcp kill -j $j 2>&1 | tail -1 | cut -c1-160
    echo "cancel-cold: job $j ended"
  else
    echo "cancel-cold: job $j: $(echo "$s" | grep -oE "Status: +[a-z]+")"
  fi
done'
echo "cancel-cold: rc $? at $(TZ=America/Los_Angeles date +%H:%M) PST"
