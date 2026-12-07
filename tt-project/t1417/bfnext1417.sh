#!/bin/bash
# Task 1417, on yyz2-c28u02: when the render driver has ended with the served seed-44 clip done, link the published q7r file
# (its sha256 was checked at the fetch) and start the driver again on the arms of arms-later.txt (Jared's reference-picture
# shape). bf1417.sh reads arms.txt once at its start, so a line added later is not seen by a running driver.
# It starts nothing when the driver ended without done.json (a failure, or the guard's stop) or while the guard sees a worker.
B=/home/smarton/fasth3-ref1417
cd $B || exit 1
if [ "${1:-}" != run ]; then
  # called over ssh: leave one waiting copy behind and return
  if grep -qa bfnext1417 /proc/$(cat job/next.pid 2> /dev/null || echo 0)/cmdline 2> /dev/null; then echo "bfnext already waits"; exit 0; fi
  setsid nohup bash code/bfnext1417.sh run >> job/next.out 2>&1 < /dev/null &
  sleep 2
  echo "bfnext waits: pid $(cat job/next.pid)"
  exit 0
fi
echo $$ > job/next.pid
log() { echo "$(date -u +%FT%TZ) next: $*" >> job/driver.out; }
p=$(cat job/driver.pid)
while grep -qa bf1417 /proc/$p/cmdline 2> /dev/null; do sleep 20; done
[ -e ref/ex4-s44-f107-served4-olderos/done.json ] || { log "the driver ended without done.json; nothing started"; exit 0; }
[ -e job/guard.hit ] && { log "the guard sees a serving worker; nothing started"; exit 0; }
grep -qa guard1417 /proc/$(cat job/guard.pid 2> /dev/null || echo 0)/cmdline 2> /dev/null || { log "the guard does not run; nothing started"; exit 0; }
[ -s arms-later.txt ] ||{ log "arms-later.txt is empty; nothing started"; exit 0; }
f=dl/q7r/10Eros_Max_h3_ref2va_beta2_pruned.safetensors
if [ ! -e models/q7r.safetensors ]; then
  [ -e $f.sha256ok ] && ln $f models/q7r.safetensors || { log "no checked q7r file; nothing started"; exit 1; }
fi
{ grep '^#' arms.txt; cat arms-later.txt; } > arms.new && mv arms.txt arms-done.txt && mv arms.new arms.txt && : > arms-later.txt
log "driver started on $(grep -vc '^#' arms.txt) arm(s) from arms-later.txt"
BF1417_SMOKE=0 exec bash code/bf1417.sh >> job/driver.out 2>&1
