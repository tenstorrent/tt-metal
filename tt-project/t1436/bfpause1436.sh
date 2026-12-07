#!/bin/bash
# Task 1436, on a Beanfield box: pause or continue our render when Quad needs the box's cores for a while (a tray-test
# smoke). Signals go only to the driver's recorded pid (job/driver.pid) and to its own children whose command line is in
# our folder; never by name or pattern. Nothing computed is lost: the memory stays held, the saved forwards stay.
# usage: bfpause1436.sh show|stop|cont    (safe to run twice)
B=/home/smarton/fasth3-ref1436
d=$(cat $B/job/driver.pid 2> /dev/null)
if [ -z "$d" ] || ! grep -qa bf1436 /proc/$d/cmdline 2> /dev/null; then echo "no live driver by job/driver.pid (${d:-none})"; exit 3; fi
kids() { for c in $(ps -o pid= --ppid "$1"); do echo "$c"; kids "$c"; done; }
ours=""
for p in $(kids "$d"); do
  c=$(tr '\0' ' ' < /proc/$p/cmdline 2> /dev/null)
  case "$c" in *fasth3-ref1436*) ours="$ours $p" ;; "") ;; *) echo "child $p left alone: $(echo "$c" | cut -c1-120)" ;; esac
done
case ${1:-show} in
  stop) kill -STOP "$d"; for p in $ours; do kill -STOP "$p"; done
        echo "$(date -u +%FT%TZ) paused: driver $d, render$ours" >> $B/job/pause.log; echo "$ours" > $B/job/paused.pids ;;
  cont) # a job/stop the guard wrote for the tray test we paused for is over with it: without this the driver would leave
        # (YIELD) after its next forward although the box is free again; a later tray test makes the guard write a new one
        if grep -q 'taken for a tray test' $B/job/stop 2> /dev/null; then mv $B/job/stop "$B/job/stop.paused.$(date -u +%H%M%S)"; echo "job/stop of the guard (written during the pause) moved aside"; fi
        for p in $ours; do kill -CONT "$p"; done; kill -CONT "$d"
        echo "$(date -u +%FT%TZ) continued: driver $d, render$ours" >> $B/job/pause.log; rm -f $B/job/paused.pids ;;
  show) ;;
  *) echo "usage: show|stop|cont"; exit 2 ;;
esac
cpu() { awk '{s += $14 + $15} END {print s + 0}' $(for p in $d $ours; do echo /proc/$p/stat; done) 2> /dev/null; }
a=$(cpu); sleep 3; b=$(cpu)
echo "$(hostname -s) $(date -u +%FT%TZ) ${1:-show}: driver $d, render pids:$ours; cpu ticks used in 3 s: $((b - a))"
ps -o pid,ppid,stat,nlwp,rss,etimes,args -p "$(echo $d $ours | tr ' ' ',')" | cut -c1-150
for p in $ours; do echo "threads of $p by state: $(ps -L -o stat= -p "$p" | cut -c1 | sort | uniq -c | tr '\n' ' ')"; done
[ -e $B/job/stop ] && echo "job/stop: $(head -c 200 $B/job/stop)"
uptime
