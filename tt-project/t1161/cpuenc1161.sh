#!/bin/bash
# cpuenc1161.sh
# The enc-bf16 arm of cpurun1161.sh on its own (it waits for this task's CPU slot inside fasth3-cpu while
# cpuchain1161.sh runs an arm). Refused for host memory (exit 75): tried again every 10 min, 6 times.
# Launch: ttp detach --step none --idle-ok "waits for the task's CPU slot" cpu1161e ...
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1161
rc=0
for try in 1 2 3 4 5 6; do
  bash $T/t1161/cpurun1161.sh enc-bf16; rc=$?
  [ $rc -eq 75 ] || break
  sleep 600
done
echo "cpuenc1161 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): arm enc-bf16 rc $rc"
if [ -e $R/cpu-enc-bf16/forward00.pt ]; then
  $T/harness/bin/ttp progress report result --key cpu-enc-bf16 "$R/cpu-enc-bf16/forward00.pt on disk" || true
fi
exit $rc
