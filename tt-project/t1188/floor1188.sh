#!/bin/bash
# t1188: the memory floor of the CPU reference (coordinator update 2026-12-02 20:40 PST: "before a forward, if
# MemAvailable is under 60 GB, end your chain cleanly (resumable) and say so"). The reference was already running
# when the update came, so the floor is kept from outside: every 20 s this reads MemAvailable; under 60 GB it sends
# SIGTERM to this task's own reference process (the pid given, checked by its command line), writes floor.stopped
# beside this script and tells the task log. The reference keeps each finished forward and replays them on a rerun.
# Usage: floor1188.sh <pid of ref1188.py> <run dir of the reference job>. Ends when the reference's rc file exists.
set -u
PID=${1:?pid}; RUN=${2:?run dir}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1188
while [ ! -e "$RUN/ref1188.rc" ] && [ -d "/proc/$PID" ]; do
  a=$(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if [ "$a" -lt 60 ]; then
    if tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null | grep -q 't1188/ref1188\.py'; then
      msg="$(date '+%F %H:%M:%S %Z') MemAvailable $a GB, under the 60 GB floor: SIGTERM to the t1188 CPU reference (pid $PID); resumable, each finished forward is kept"
      echo "$msg" | tee -a "$D/floor.stopped"
      kill -TERM "$PID"
      "$P/harness/bin/ttp" note "t1188: $msg" || true
    fi
    break
  fi
  sleep 20
done
exit 0
