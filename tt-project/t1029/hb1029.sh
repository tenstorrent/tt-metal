#!/bin/bash
# t1029 heartbeat (run 3824; coordinator update of 09:33 PST 11-30): one progress line at least every
# 10 minutes while the driver go1029n (run 3794) and the forward-2 check tf2now (run 3824) work. The
# driver's log is not opened in append mode, so the lines go to this job's own log; probe1029.sh reads the
# newest of the three logs. It reads pids only from our own pid files and signals nothing.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs
D=/home/smarton/fasth3/data/t1029
DRV=397477; DLOG=$R/3794/go1029n.log; TLOG=$R/3824/tf2now.log
EVERY=${HB_EVERY:-540}
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
cpus() { sed 's/.*) //' /proc/$1/stat 2>/dev/null | awk '{print int(($12+$13)/100)}'; }
lastpid=; lastcpu=0
while :; do
  alive=
  [ -d /proc/$DRV ] && alive=driver
  t=$(cat $D/tf2/exabox.active 2>/dev/null); [ -n "$t" ] && [ -d "/proc/$t" ] && alive="$alive tf2now"
  have="tf2.json $([ -e $D/tf2/tf2.json ] && echo yes || echo no), tf3.json $([ -e $D/tf3/tf3.json ] && echo yes || echo no), tf23.ready $([ -e $D/tf23.ready ] && echo yes || echo no)"
  if [ -z "$alive" ]; then echo "$(now) heartbeat ends: the driver and the forward-2 check are gone; $have"; exit 0; fi
  wp=
  for f in $R/3824/tf2now.pid $R/3794/ref1029.pid; do
    p=$(cat $f 2>/dev/null); [ -n "$p" ] && [ -d "/proc/$p" ] && { wp=$p; break; }
  done
  if [ "$DLOG" -nt "$TLOG" ]; then lf=$DLOG; else lf=$TLOG; fi
  line=$(grep -a 'block [0-9]*/50' $lf | tail -1 | cut -c1-70)
  if [ -n "$wp" ]; then
    c=$(cpus $wp); c=${c:-0}; d=; word=
    if [ "$wp" = "$lastpid" ]; then d=$((c - lastcpu)); [ "$d" -lt 60 ] && word=" STALL"; fi
    echo "$(now) alive:$alive; working pid $wp, $c CPU-s${d:+ (+$d since the last line)}$word; last block line: ${line:-none}; $have; load $(cut -d' ' -f1 /proc/loadavg)"
    lastpid=$wp; lastcpu=$c
  else
    echo "$(now) alive:$alive; no reference process now (a compare or the hand-over between steps); last block line: ${line:-none}; $have; load $(cut -d' ' -f1 /proc/loadavg)"
    lastpid=
  fi
  sleep $EVERY
done
