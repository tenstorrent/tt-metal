#!/bin/bash
# Task 1492 wait probe (read-only, model-free): passes once this task's lane (lane1492.sh) has no live process and
# none of its broker jobs is running or queued. No clock and no marker file: the lane's own pid and the broker's
# status of each job id the chains recorded.
D=/home/smarton/fasth3/tt-metal/tt-project/t1492
pid=$(head -c 12 $D/lane1492.pid 2>/dev/null | tr -cd 0-9)
if [ -n "$pid" ] && grep -qa lane1492.sh "/proc/$pid/cmdline" 2>/dev/null; then
  echo "waiting: task 1492's lane (P job, D job on the blx04 broker, then the CPU rows)"; exit 1
fi
for id in $(awk -F'\t' '$2 == "job" {print $3}' $D/p45.state $D/d45.state 2>/dev/null); do
  if tt-device-mcp status -j "$id" 2>/dev/null | grep -qiE 'running|queued'; then
    echo "waiting: task 1492's lane (P job, D job on the blx04 broker, then the CPU rows)"; exit 1
  fi
done
echo "wake: task 1492's lane has ended and no job of it is live at the broker"; exit 0
