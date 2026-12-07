#!/bin/bash
# Task 1436, on a Beanfield box: make room when the box is wanted (the coordinator's Beanfield rules of 12-07).
# It looks every 30 s for processes outside our folder that are not the weka client and were not there when the guard
# started (job/guard.base): one that holds more than 6 GB of memory, or one that has a chip's device file open.
#   reserve serving boxes (yyz2-c28u02, yyz2-c28u08), as task 1417's guard: either kind is taken for a warmed serving worker and
#     the render driver is stopped at once by its recorded pid (its own process group); one YIELD row in results.txt.
#   other boxes: a chip-file holder seen in 3 looks in a row (90 s; a telemetry read lasts seconds) is taken for a tray test:
#     job/stop is written, the driver leaves before its next forward and writes the YIELD row itself. Memory alone does
#     nothing there but a line in job/guard.seen (other projects render on host CPUs with this account too).
# The clip's state is kept per forward. It only reads /proc; it ends when the folder is removed.
B=/home/smarton/fasth3-ref1436
echo $$ > $B/job/guard.pid
case $(hostname) in *c28u02* | *c28u08*) HARD=1 ;; *) HARD=0 ;; esac
look() {
  for d in $(awk '/^VmRSS:/ && $2 > 6000000 {print FILENAME}' /proc/[0-9]*/status 2> /dev/null); do echo "${d%/status} memory"; done
  find /proc/[0-9]*/fd -maxdepth 1 -lname '/dev/tenstorrent*' 2> /dev/null | sed 's#/fd/.*# chip#' | sort -u
}
others() {
  look | while read -r d why; do
    c=$(tr '\0' ' ' < $d/cmdline 2> /dev/null | cut -c1-160)
    case "$c" in "" | *fasth3-ref1436* | *weka*) ;; *) echo "${d#/proc/} $why: $c" ;; esac
  done
}
new() { others | while read -r pid what; do grep -qx "$pid" $B/job/guard.base || echo "$pid $what"; done; }
others > $B/job/guard.base.txt
cut -d' ' -f1 $B/job/guard.base.txt | sort -u > $B/job/guard.base
echo "$(date -u +%FT%TZ) guard $$ on $(hostname -s), hard=$HARD; there at its start: $(wc -l < $B/job/guard.base) processes"
seen=0; lastpid=""
while [ -d $B/job ]; do
  if [ $HARD = 1 ]; then
    hit=$(new | head -n 1)
    if [ -n "$hit" ]; then
      p=$(cat $B/job/driver.pid 2> /dev/null)
      if [ -n "$p" ] && grep -qa bf1436 /proc/$p/cmdline 2> /dev/null; then
        g=$(awk '{print $5}' /proc/$p/stat)
        if [ "$g" = "$p" ]; then kill -TERM -- -"$g"; else kill -TERM "$p"; fi
        echo "$(date -u +%FT%TZ) YIELD: a process that is not ours ($hit) looks like a serving worker; render driver $p stopped, state kept per forward" >> $B/results.txt
      fi
      [ -e $B/job/guard.hit ] || echo "$(date -u +%FT%TZ) $hit" > $B/job/guard.hit
    else
      rm -f $B/job/guard.hit
    fi
  else
    all=$(new)
    hit=$(echo "$all" | grep ' chip: ' | head -n 1)
    mem=$(echo "$all" | grep ' memory: ' | head -n 1)
    [ -z "$mem" ] || echo "$(date -u +%FT%TZ) $mem" > $B/job/guard.seen
    pid=${hit%% *}
    if [ -n "$hit" ] && [ "$pid" = "$lastpid" ]; then seen=$((seen + 1)); elif [ -n "$hit" ]; then seen=1; else seen=0; fi
    lastpid=$pid
    if [ $seen -ge 3 ] && [ ! -e $B/job/stop ]; then
      echo "$(date -u +%FT%TZ) a process that is not ours holds a chip's device file for 90 s ($hit): taken for a tray test" > $B/job/stop
      echo "$(date -u +%FT%TZ) guard: job/stop written ($hit)"
    fi
  fi
  sleep 30
done
