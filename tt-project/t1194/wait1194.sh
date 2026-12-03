#!/bin/bash
# wait1194.sh <lx|end> <chain rc file>   (run detached: ttp detach wait1194<mode> --resumable --idle-ok ...;
# model-free, reads /proc and files only). Task 1185's wait1185.sh with two modes:
#   lx   exits 0 the minute LightX2V's CPU clip exists and chain1194.sh's read of it alone has ended
#        ($D/between1194.done), or the chain's rc file exists (the chain ended before that);
#   end  exits 0 the minute the chain's rc file exists (whatever the chain's exit code).
# Both give up after 21 h (the chain's own cap is 20 h). Looks once a minute.
# Every 10 minutes it prints one line, and only when the chain really moved since its last line: the running arm's
# CPU time grew, a stage row was added to an arm's progress.jsonl, or a read's log grew. A chain that stands still
# prints nothing, so the daemon's wake gate still sees a stall.
# Why: the gate holds a wake model-free only for a plain `ttp detach --check <rc>` probe whose job's log advanced in
# the last 30 minutes (task 1185, runs 4352 and 4357).
set -u
MODE=${1:?lx or end}; RC=${2:?the chain rc file}
D=/home/smarton/fasth3/data/t1185
now() { TZ=America/Los_Angeles date '+%m-%d %H:%M PST'; }
state() {  # prints "<arm> <pid> <CPU jiffies> <stage rows + bytes of the reads' logs>" of the running arm, or "none 0 0 <...>"
  local arm pid j rows
  rows=$(cat "$D"/cpu-lx/progress.jsonl "$D"/cpu-hf/progress.jsonl 2>/dev/null | wc -l)
  rows=$(( rows + $(cat "$D"/between1194.log "$D"/post1194.log 2>/dev/null | wc -c) ))
  for arm in cpu-hf cpu-lx; do
    pid=$(cat "$D/$arm/pid" 2>/dev/null) || continue
    grep -q ref1194.py "/proc/$pid/cmdline" 2>/dev/null || continue
    j=$(awk '{ print $14 + $15 }' "/proc/$pid/stat" 2>/dev/null) || continue
    [ -n "$j" ] || continue
    echo "$arm $pid $j $rows"; return
  done
  echo "none 0 0 $rows"
}
end=$(( $(date +%s) + 75600 ))
last_j=-1; last_rows=-1; n=0
while :; do
  [ ! -e "$RC" ] || { echo "$(now) the wait is over: chain1194 ended with exit $(cat "$RC" 2>/dev/null)"; exit 0; }
  if [ "$MODE" = lx ] && [ -e "$D/between1194.done" ]; then
    echo "$(now) the wait is over: LightX2V's CPU clip exists and its read alone ended with exit $(cat "$D/between1194.done" 2>/dev/null)"; exit 0
  fi
  [ "$(date +%s)" -lt "$end" ] || { echo "$(now) 21 h reached, chain1194 has no exit code yet"; exit 0; }
  if [ $((n % 10)) -eq 0 ]; then
    read -r arm pid j rows <<< "$(state)"
    if [ "$j" != "$last_j" ] || [ "$rows" != "$last_rows" ]; then
      avail=$(awk '/^MemAvailable/ { printf "%.0f", $2 / 1048576 }' /proc/meminfo)
      echo "$(now) arm $arm pid $pid: CPU time $((j / 100)) s, $rows stage rows and bytes of read logs, MemAvailable $avail GB"
      last_j=$j; last_rows=$rows
    fi
  fi
  n=$((n + 1)); sleep 60
done
