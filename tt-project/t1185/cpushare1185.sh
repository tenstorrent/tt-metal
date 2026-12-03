#!/bin/bash
# cpushare1185.sh <chain rc file>: once a minute, one row for each running arm of task 1185's CPU pair in
# /home/smarton/fasth3/data/t1185/cpushare.tsv:
#   unix  arm  pid  the arm's CPU jiffies (utime + stime)  busy jiffies of CPUs 16-23 together  MemAvailable kB
# Why: fasth3-cpu puts every task's CPU batch on CPUs 16-23, and from about 19:19 PST 12-02 task 1190's fp32 forward
# shares them (run 4352 measured 2.75 of the arm's 4 threads over 10 s at 19:31 PST). The sizing's forward time is wall
# time: with these rows the wake can say how many cores a forward really had. Reads /proc only, signals nothing; ends
# once the chain's rc file exists or after 16 h.
# Launch: ttp detach cpushare1185 --idle-ok "one /proc read a minute" -- tt-project/t1185/cpushare1185.sh <rc file>
set -u
RC=$1
D=/home/smarton/fasth3/data/t1185
OUT=$D/cpushare.tsv
end=$(( $(date +%s) + 57600 ))
while [ ! -e "$RC" ] && [ "$(date +%s)" -lt "$end" ]; do
  busy=$(awk '$1 ~ /^cpu(1[6-9]|2[0-3])$/ { s += $2 + $3 + $4 + $7 + $8 } END { print s + 0 }' /proc/stat)
  avail=$(awk '/^MemAvailable/ { print $2 }' /proc/meminfo)
  for arm in cpu-lx cpu-hf; do
    pid=$(cat "$D/$arm/pid" 2>/dev/null) || continue
    j=$(awk '{ print $14 + $15 }' "/proc/$pid/stat" 2>/dev/null) || continue
    [ -n "$j" ] || continue
    grep -q ref1185.py "/proc/$pid/cmdline" 2>/dev/null || continue
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$arm" "$pid" "$j" "$busy" "$avail" >> "$OUT"
  done
  sleep 60
done
