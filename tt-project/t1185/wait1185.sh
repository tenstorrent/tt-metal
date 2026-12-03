#!/bin/bash
# wait1185.sh <chain rc file>   (run detached: ttp detach wait1185 --idle-ok ...; model-free, reads /proc and files only)
# Looks once a minute and exits 0 the minute the chain's rc file exists (whatever the chain's exit code), or after 16 h.
# Every 10 minutes it prints one line, and only when the pair really moved since its last line: the running arm's CPU
# time grew, or a stage row was added to an arm's progress.jsonl. A pair that stands still prints nothing, so the
# daemon's wake gate still sees a stall.
# Why: the gate holds a wake model-free only for a plain `ttp detach --check <rc>` probe whose job's log advanced in
# the last 30 minutes. chain1185 prints only at each arm's start, so the gate asked a model, and that model's timeout
# woke the task at standard tier with nothing to judge (runs 4352 and 4357).
set -u
RC=${1:?the chain rc file}
D=/home/smarton/fasth3/data/t1185
now() { TZ=America/Los_Angeles date '+%m-%d %H:%M PST'; }
state() {  # prints "<arm> <pid> <CPU jiffies> <stage rows>" of the running arm, or "none 0 0 <stage rows>"
  local arm pid j rows
  rows=$(cat "$D"/cpu-lx/progress.jsonl "$D"/cpu-hf/progress.jsonl 2>/dev/null | wc -l)
  for arm in cpu-hf cpu-lx; do
    pid=$(cat "$D/$arm/pid" 2>/dev/null) || continue
    grep -q ref1185.py "/proc/$pid/cmdline" 2>/dev/null || continue
    j=$(awk '{ print $14 + $15 }' "/proc/$pid/stat" 2>/dev/null) || continue
    [ -n "$j" ] || continue
    echo "$arm $pid $j $rows"; return
  done
  echo "none 0 0 $rows"
}
end=$(( $(date +%s) + 57600 ))
last_j=-1; last_rows=-1; n=0
while :; do
  [ ! -e "$RC" ] || { echo "$(now) the wait is over: chain1185 ended with exit $(cat "$RC" 2>/dev/null)"; exit 0; }
  [ "$(date +%s)" -lt "$end" ] || { echo "$(now) 16 h reached, chain1185 has no exit code yet"; exit 0; }
  if [ $((n % 10)) -eq 0 ]; then
    read -r arm pid j rows <<< "$(state)"
    if [ "$j" != "$last_j" ] || [ "$rows" != "$last_rows" ]; then
      avail=$(awk '/^MemAvailable/ { printf "%.0f", $2 / 1048576 }' /proc/meminfo)
      echo "$(now) arm $arm pid $pid: CPU time $((j / 100)) s, $rows stage rows in the progress files, MemAvailable $avail GB"
      last_j=$j; last_rows=$rows
    fi
  fi
  n=$((n + 1)); sleep 60
done
