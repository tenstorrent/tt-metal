#!/bin/bash
# watch.sh <pid> <log file or glob of log files> <gate ERE> <clip ERE> <out file>: the quiet kit's hooks for a driver
# that is not changed (task 1868, re-times R1-R4). While <pid> lives it reads the driver's log(s): the first new line
# matching <gate ERE> (the first warm clip's end) calls `quiet.sh gate` once, which sets the start mark when the load
# is under 8 or 150 s after the stop; each new line matching <clip ERE> (a clip's end) writes
# `clip <n> <epoch> load <1-minute load> clk <count>x<MHz> ...` to <out file> and, after the gate, calls
# `quiet.sh mark end`. Lines already in the logs at the start are not counted. It holds nothing and stops nothing.
set -u
PID=$1 LOG=$2 GATE=$3 CLIP=$4 OUT=$5
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}'; }
cnt() { local c; c=$(cat $LOG 2> /dev/null | grep -a -c -E "$1"); echo "${c:-0}"; } # $LOG unquoted: it may be a glob
g0=$(cnt "$GATE"); n=$(cnt "$CLIP"); gated=
step() {
  local c
  if [ -z "$gated" ] && [ "$(cnt "$GATE")" -gt "$g0" ]; then
    echo "gate $(date +%s) load $(cut -d' ' -f1-3 /proc/loadavg) clk $(clk)" >> "$OUT"
    [ -z "${QUIET_SH:-}" ] || bash "$QUIET_SH" gate >> "$OUT" 2>&1
    gated=1
  fi
  c=$(cnt "$CLIP")
  while [ "$n" -lt "$c" ]; do
    n=$((n + 1))
    echo "clip $n $(date +%s) load $(cut -d' ' -f1 /proc/loadavg) clk $(clk)" >> "$OUT"
    [ -z "$gated" ] || [ -z "${QUIET_SH:-}" ] || bash "$QUIET_SH" mark end >> "$OUT" 2>&1
  done
}
while kill -0 "$PID" 2> /dev/null; do
  step
  sleep 0.5
done
step
