#!/bin/bash
# Task 1916: takes this task's own two jobs that still wait in yyz2-d30u08's broker queue out of it (336 `sec`, 340
# `lxvs`). Both were sent for build-91b739f8f40b, whose kernel cache is cold on the box: job 334 ran out of its time
# limit there and the broker's post-job reset did not bring the mesh back. Only a job whose command names this task's
# folder and that still waits is ended; a running one is left to end by itself (a kill mid-run can leave the mesh
# wedged); nothing else on the box is touched. A job that no longer waits or runs gives up its tag, so the next send
# of that tag is a new job (the kit adopts a tag's recorded job otherwise).
BOX=yyz2-d30u08
O=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1916/tt-project/t1916/broker
out=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX '
for j in 336 340; do
  s=$(tt-device-mcp status -j $j 2>&1 | tr "\n" " ")
  case "$s" in
    *fasth3-d30u08/t1916/*) ;;
    *) echo "cancel-cold: job $j is not a job of task 1916 here: left alone"; continue ;;
  esac
  if echo "$s" | grep -qE "Status: +queued"; then
    tt-device-mcp kill -j $j 2>&1 | tail -1 | cut -c1-160
    echo "cancel-cold: job $j ended"
  elif echo "$s" | grep -qE "Status: +running"; then
    echo "cancel-cold: job $j runs: left to end by itself"
  else
    echo "cancel-cold: job $j gone: $(echo "$s" | grep -oE "Status: +[a-z]+")"
  fi
done')
rc=$?
echo "$out"
for pair in 336:sec 340:lxvs; do
  j=${pair%%:*}; tag=${pair##*:}
  if echo "$out" | grep -qE "cancel-cold: job $j (ended|gone)" && [ "$(cat "$O/$tag.job" 2> /dev/null)" = "$j" ]; then
    mv "$O/$tag.job" "$O/$tag.job.cancelled" && echo "cancel-cold: tag $tag is free for a new send"
  fi
done
echo "cancel-cold: rc $rc at $(TZ=America/Los_Angeles date +%H:%M) PST"
