#!/bin/bash
# t1029 heartbeat for forward 3 from the device input (job tf3now of run 3833): one progress line at least
# every 10 minutes while it works (coordinator update of 09:33 PST 11-30). hb1029.sh of run 3824 covers the
# driver and forward 2 only. It reads pids only from our own pid files and signals nothing.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs
D=/home/smarton/fasth3/data/t1029
PIDF=$R/3833/tf3now.pid; LOG=$R/3833/tf3now.log
EVERY=${HB_EVERY:-540}
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
cpus() { sed 's/.*) //' /proc/$1/stat 2>/dev/null | awk '{print int(($12+$13)/100)}'; }
lastpid=; lastcpu=0
while :; do
  have="tf2.json $([ -e $D/tf2/tf2.json ] && echo yes || echo no), tf3.json $([ -e $D/tf3/tf3.json ] && echo yes || echo no), tf23.ready $([ -e $D/tf23.ready ] && echo yes || echo no)"
  t=$(cat $D/tf3/exabox.active 2>/dev/null)
  if [ -z "$t" ] || [ ! -d "/proc/$t" ]; then echo "$(now) heartbeat ends: tf3now is gone; $have"; exit 0; fi
  line=$(grep -a 'block [0-9]*/50' $LOG | tail -1 | cut -c1-70)
  p=$(cat $PIDF 2>/dev/null)
  if [ -n "$p" ] && [ -d "/proc/$p" ]; then
    c=$(cpus $p); c=${c:-0}; d=; word=
    if [ "$p" = "$lastpid" ]; then d=$((c - lastcpu)); [ "$d" -lt 60 ] && word=" STALL"; fi
    echo "$(now) tf3now alive; working pid $p, $c CPU-s${d:+ (+$d since the last line)}$word; last block line: ${line:-none}; $have; load $(cut -d' ' -f1 /proc/loadavg)"
    lastpid=$p; lastcpu=$c
  else
    echo "$(now) tf3now alive; no reference process now (the compare); last block line: ${line:-none}; $have; load $(cut -d' ' -f1 /proc/loadavg)"
    lastpid=
  fi
  sleep $EVERY
done
