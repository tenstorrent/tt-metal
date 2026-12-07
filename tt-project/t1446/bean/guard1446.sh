#!/bin/bash
# task 1446, on a Beanfield box: make room when the box is wanted (the Beanfield rules of 12-07), as task 1436's guard.
# guard1446.sh SEED PID   (started by job1446.sh; PID is the render). It only reads /proc and ends with the render.
# Every 30 s it looks for processes outside our folder that are not the weka client and were not there at its start:
# one that holds more than 6 GB of memory, or one that has a chip's device file open.
#   yyz2-c28u02 (a reserve serving box): either kind is taken for a warmed serving worker when the same pid is seen in two
#     looks (a short tool is none): the render is stopped at once by its own pid; its forwards on disk are kept.
#   other boxes: a chip-file holder seen in 3 looks in a row (90 s; a telemetry read lasts seconds) is taken for a tray
#     test: $T/stop is written and the render leaves before its next forward (ref1446.py --yield-cmd). Memory alone only
#     leaves a line in the guard's log (other projects render on host CPUs with this account too).
T=$(cd "$(dirname "$0")/.." && pwd); SEED=${1:?seed}; P=${2:?render pid}
case $(hostname) in *c28u02* | *c28u08*) HARD=1 ;; *) HARD=0 ;; esac
look() {
  for d in $(awk '/^VmRSS:/ && $2 > 6000000 {print FILENAME}' /proc/[0-9]*/status 2> /dev/null); do echo "${d%/status} memory"; done
  find /proc/[0-9]*/fd -maxdepth 1 -lname '/dev/tenstorrent*' 2> /dev/null | sed 's#/fd/.*# chip#' | sort -u
}
others() {
  look | while read -r d why; do
    c=$(tr '\0' ' ' < $d/cmdline 2> /dev/null | cut -c1-160)
    case "$c" in "" | *fasth3-ref1446* | *weka*) ;; *) echo "${d#/proc/} $why: $c" ;; esac
  done
}
others > $T/guard-s$SEED.base.txt
cut -d' ' -f1 $T/guard-s$SEED.base.txt | sort -u > $T/guard-s$SEED.base
new() { others | while read -r pid what; do grep -qx "$pid" $T/guard-s$SEED.base || echo "$pid $what"; done; }
echo "$(date -u +%FT%TZ) guard $$ on $(hostname -s) for render $P, hard=$HARD; there at its start: $(wc -l < $T/guard-s$SEED.base) processes"
seen=0; lastpid=""
while [ -d /proc/$P ] && grep -qa ref1446.py /proc/$P/cmdline 2> /dev/null; do
  all=$(new)
  if [ $HARD = 1 ]; then hit=$(echo "$all" | head -n 1); need=2; else hit=$(echo "$all" | grep ' chip: ' | head -n 1); need=3; fi
  mem=$(echo "$all" | grep ' memory: ' | head -n 1)
  [ -z "$mem" ] || [ "$mem" = "${lastmem:-}" ] || { echo "$(date -u +%FT%TZ) seen: $mem"; lastmem=$mem; }
  pid=${hit%% *}
  if [ -n "$hit" ] && [ "$pid" = "$lastpid" ]; then seen=$((seen + 1)); elif [ -n "$hit" ]; then seen=1; else seen=0; fi
  lastpid=$pid
  if [ $seen -ge $need ]; then
    if [ $HARD = 1 ]; then
      kill -TERM "$P"
      echo "$(date -u +%FT%TZ) YIELD: a process that is not ours ($hit) looks like a serving worker; render $P stopped, state kept per forward" | tee -a $T/yield.txt
      exit 0
    elif [ ! -e $T/stop ]; then
      echo "$(date -u +%FT%TZ) a process that is not ours holds a chip's device file for 90 s ($hit): taken for a tray test" > $T/stop
      echo "$(date -u +%FT%TZ) guard: stop written ($hit); the render leaves before its next forward" | tee -a $T/yield.txt
    fi
  fi
  sleep 30
done
echo "$(date -u +%FT%TZ) guard ends: render $P is gone"
