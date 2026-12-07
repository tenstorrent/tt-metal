#!/bin/bash
# Task 1417, on a Beanfield reserve box (yyz2-c28u02, yyz2-c28u08): stop our render at once when a serving worker is warmed
# there (the coordinator's rule of 03:50 PST 12-07). A serving worker is taken to be any process outside our folder, not the
# weka client and not there when the guard started (job/guard.base), that holds more than 6 GB of memory or has a chip's
# device file open (other projects use this account too, so the user name tells nothing). It looks every 30 s, stops the render driver by its recorded pid (its own
# process group), writes one YIELD row to results.txt (which wakes the task's probe) and goes on looking, so a driver started
# while the worker is still there is stopped again. The clip's state is kept per forward. Ends when the folder is removed.
B=/home/smarton/fasth3-ref1417
echo $$ > $B/job/guard.pid
look() {
  for d in $(awk '/^VmRSS:/ && $2 > 6000000 {print FILENAME}' /proc/[0-9]*/status 2> /dev/null); do echo "${d%/status} memory"; done
  find /proc/[0-9]*/fd -maxdepth 1 -lname '/dev/tenstorrent*' 2> /dev/null | sed 's#/fd/.*# chip#' | sort -u
}
others() {
  look | while read -r d why; do
    c=$(tr '\0' ' ' < $d/cmdline 2> /dev/null | cut -c1-160)
    case "$c" in "" | *fasth3-ref1417* | *weka*) ;; *) echo "${d#/proc/} $why: $c" ;; esac
  done
}
others > $B/job/guard.base.txt
cut -d' ' -f1 $B/job/guard.base.txt | sort -u > $B/job/guard.base
while [ -d $B/job ]; do
  hit=$(others | while read -r pid what; do grep -qx "$pid" $B/job/guard.base || { echo "$pid $what"; break; }; done)
  if [ -n "$hit" ]; then
    p=$(cat $B/job/driver.pid 2> /dev/null)
    if [ -n "$p" ] && grep -qa bf1417 /proc/$p/cmdline 2> /dev/null; then
      g=$(awk '{print $5}' /proc/$p/stat)
      if [ "$g" = "$p" ]; then kill -TERM -- -"$g"; else kill -TERM "$p"; fi
      echo "$(date -u +%FT%TZ) YIELD: a process that is not ours ($hit) looks like a serving worker; render driver $p stopped, state kept per forward" >> $B/results.txt
    fi
    [ -e $B/job/guard.hit ] || echo "$(date -u +%FT%TZ) $hit" > $B/job/guard.hit
  else
    rm -f $B/job/guard.hit
  fi
  sleep 30
done
