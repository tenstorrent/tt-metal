#!/bin/bash
# t1188: model-free progress reporter for the wait (obligation o426 wants evidence at least every 2 h).
# Usage: watch1188.sh <run dir of the reference job>
# Every 15 min it reads the CPU reference's last recorded forward (its log) and the twin chain's last log line. A change
# is reported with `ttp progress report result`; every 90 min one `ttp obligation progress o426` line names the files.
# It ends when the reference's rc file and the chain's done file exist, or after 8 h. It starts and stops nothing.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/harness/bin/ttp; D=$P/t1188
RUN=${1:?run dir}; LOG=$RUN/ref1188.log
START=$(stat -c %Y "$RUN/ref1188.started")
end=$(( $(date +%s) + 8 * 3600 )); last=; lastob=$(date +%s)
while [ "$(date +%s)" -lt "$end" ]; do
  line=$(grep -a 'forward [0-9]*/49 recorded' "$LOG" 2>/dev/null | tail -1)
  n=$(printf '%s' "$line" | sed -n 's/.*forward \([0-9]*\)\/49 recorded.*/\1/p')
  secs=$(printf '%s' "$line" | sed -n 's/^\[[0-9:]* UTC + *\([0-9]*\)s\].*/\1/p')
  ref="forward ${n:-0}/49 after ${secs:-0} s"
  [ -e "$RUN/ref1188.rc" ] && ref="ended, rc $(cat "$RUN/ref1188.rc"), $(grep -ac 'REF1188 ok' "$LOG") end marker(s)"
  tw=$(tail -1 "$D/twin.log" 2>/dev/null | sed -E 's/^\[chain\] [0-9-]+ [0-9:]+ //; s/\(try [0-9]+\)/(try)/' | cut -c1-140)
  [ -e "$D/twin.done" ] && tw="ended, exit $(cat "$D/twin.done")"
  state="CPU reference $ref ($LOG); twin chain: ${tw:-not started}"
  if [ "$state" != "$last" ]; then
    if [ -n "$n" ] && [ "$n" -gt 0 ] && [ ! -e "$RUN/ref1188.rc" ]; then
      eta=$(( START + secs * 49 / n + 420 ))
      "$T" progress report result --key t1188-wait "$state" --eta "$eta" --eta-basis "forward $n of 49 after $secs s, plus 7 min for the decode"
    else
      "$T" progress report result --key t1188-wait "$state"
    fi
    last=$state
  fi
  now=$(date +%s)
  if [ $(( now - lastob )) -ge 5400 ]; then
    "$T" obligation progress o426 "task 1188: CPU reference $ref, log $LOG; twin chain: ${tw:-not started}, log $D/twin.log; rule file /home/smarton/fasth3/private/sulphur3/cpu-full/RULE.txt"
    lastob=$now
  fi
  [ -e "$RUN/ref1188.rc" ] && [ -e "$D/twin.done" ] && break
  sleep 900
done
exit 0
