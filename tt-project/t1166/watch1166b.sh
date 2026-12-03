#!/bin/bash
# t1166: model-free progress reporter for the wait (obligation o426 wants evidence at least every 2 h).
# Usage: watch1166.sh <run dir of the reference job>
# Every 15 min it reads the CPU reference's last recorded forward (its log) and the two chains' last log line. A change
# is reported with `ttp progress report result`; every 90 min one `ttp obligation progress o426` line names the files.
# It ends when the reference's rc file and both chains' done files exist, or after 8 h. It starts and stops nothing.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/harness/bin/ttp; D=$P/t1166
RUN=${1:?run dir}; LOG=$RUN/ref1166.log
START=$(date -d "$(date -u +%F) $(sed -n '1s/^\[\([0-9:]*\) UTC.*/\1/p' "$LOG") UTC" +%s)
end=$(( $(date +%s) + 8 * 3600 )); last=; lastob=0
while [ "$(date +%s)" -lt "$end" ]; do
  line=$(grep -a 'forward [0-9]*/49 recorded' "$LOG" 2>/dev/null | tail -1)
  n=$(printf '%s' "$line" | sed -n 's/.*forward \([0-9]*\)\/49 recorded.*/\1/p')
  secs=$(printf '%s' "$line" | sed -n 's/^\[[0-9:]* UTC + *\([0-9]*\)s\].*/\1/p')
  ref="forward ${n:-0}/49 after ${secs:-0} s"
  [ -e "$RUN/ref1166.rc" ] && ref="ended, rc $(cat "$RUN/ref1166.rc"), $(grep -ac 'REF1166 ok' "$LOG") end marker(s)"
  last_line() { tail -1 "$1" 2>/dev/null | sed -E 's/^\[chain\] [0-9-]+ [0-9:]+ //; s/\(try [0-9]+\)/(try)/' | cut -c1-140; }
  tw=$(last_line "$D/twin2.log"); y=$(last_line "$D/y2.log")
  state="CPU reference $ref ($LOG); twin chain: $tw; yardstick chain: $y"
  if [ "$state" != "$last" ]; then
    if [ -n "$n" ] && [ "$n" -gt 0 ] && [ ! -e "$RUN/ref1166.rc" ]; then
      eta=$(( START + secs * 49 / n + 420 ))
      "$T" progress report result --key t1166-wait "$state" --eta "$eta" --eta-basis "forward $n of 49 after $secs s, plus 7 min for the decode"
    else
      "$T" progress report result --key t1166-wait "$state"
    fi
    last=$state
  fi
  now=$(date +%s)
  if [ $(( now - lastob )) -ge 5400 ]; then
    "$T" obligation progress o426 "task 1166: CPU reference $ref, log $LOG; device chains' logs $D/twin2.log and $D/y2.log; rule file /home/smarton/fasth3/private/erosmax-full-ref/RULE-V1N-REF.txt"
    lastob=$now
  fi
  [ -e "$RUN/ref1166.rc" ] && [ -e "$D/twin2.done" ] && [ -e "$D/y2.done" ] && break
  sleep 900
done
exit 0
