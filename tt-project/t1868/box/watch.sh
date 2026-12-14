#!/bin/bash
# watch.sh <pid> <log> <gate ERE> <clip ERE> <out file>: the quiet kit's hooks for a driver that is not changed
# (task 1868, re-times R1-R4). While <pid> lives: once a line of <log> matches <gate ERE> (the end of the last warm
# clip before the first timed one) it calls `quiet.sh gate` (the start mark); every line matching <clip ERE> (a
# clip's end) gets a row in <out file> (epoch, 1-minute load, chip clocks, the clip's name) and, after the gate,
# `quiet.sh mark end`. It reads only, and runs inside the job's own tree, so the quiet stop does not pick it.
# Without QUIET_SH (a job sent without BROKER_BOX_QUIET=1) it only writes the rows.
set -u
PID=$1 LOG=$2 GATE=$3 CLIP=$4 OUT=$5
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}'; }
gated= n=0
step() {
  local c
  if [ -z "$gated" ] && grep -a -q -E "$GATE" "$LOG" 2> /dev/null; then
    echo "gate $(date +%s) load $(cut -d' ' -f1-3 /proc/loadavg) clk $(clk)" >> "$OUT"
    [ -z "${QUIET_SH:-}" ] || bash "$QUIET_SH" gate >> "$OUT" 2>&1
    gated=1
  fi
  c=$(grep -a -c -E "$CLIP" "$LOG" 2> /dev/null)
  c=${c:-0}
  while [ "$n" -lt "$c" ]; do
    n=$((n + 1))
    echo "clip $n $(date +%s) load $(cut -d' ' -f1 /proc/loadavg) clk $(clk)$(grep -a -E "$CLIP" "$LOG" | sed -n "${n}p" | grep -o -E "$CLIP[A-Za-z0-9._/-]*" | head -n 1)" >> "$OUT"
    [ -z "$gated" ] || [ -z "${QUIET_SH:-}" ] || bash "$QUIET_SH" mark end >> "$OUT" 2>&1
  done
}
while kill -0 "$PID" 2> /dev/null; do
  step
  sleep 0.5
done
step
