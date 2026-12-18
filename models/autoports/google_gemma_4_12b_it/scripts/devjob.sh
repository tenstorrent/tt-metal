#!/bin/bash
# devjob.sh <timeout_s> <log> -- cmd...   : the one queue for device jobs on this run's chip.
# flock serializes jobs; a watchdog kills a job whose log is silent for STALL_S (default 600 s);
# an unclean exit (signal, timeout, nonzero rc with TT_THROW/TT_FATAL/hang) resets this run's card (both chips) and waits 60 s.
set -u
TO=$1; LOG=$2; shift 2; [ "${1:-}" = "--" ] && shift
W=/home/ttuser/bringup-gemma4-12b-p150/work
LOCK=$W/device.lock; JOBLOG=$W/logs/devjobs.tsv
STALL_S=${STALL_S:-600}
mkdir -p "$(dirname "$LOG")"
exec 9>"$LOCK"
# Priority: PRIO=1 jobs (the decode critical path) register in $W/prio; normal jobs that win the lock while a live
# priority job waits release it and retry, so the priority job gets the device next.
PD=$W/prio; mkdir -p "$PD"
if [ "${PRIO:-0}" = 1 ]; then
  touch "$PD/$$"; flock 9; rm -f "$PD/$$"
else
  while true; do
    flock 9
    LIVE=0
    for f in "$PD"/*; do [ -e "$f" ] || continue; p=$(basename "$f"); if kill -0 "$p" 2>/dev/null; then LIVE=1; else rm -f "$f"; fi; done
    [ $LIVE = 0 ] && break
    flock -u 9; sleep 3
  done
fi
START=$(date -u +%FT%TZ)
COMMIT=$(git -C /home/ttuser/bringup-gemma4-12b-p150/tt-metal rev-parse --short HEAD 2>/dev/null)
echo "== devjob start $START commit $COMMIT: $*" >> "$LOG"
setsid timeout --signal=TERM --kill-after=30 "$TO" "$@" >> "$LOG" 2>&1 &
PID=$!
STALLED=0
while kill -0 $PID 2>/dev/null; do
  sleep 20
  AGE=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
  if [ $AGE -gt $STALL_S ]; then
    echo "== devjob watchdog: log silent ${AGE}s, killing" >> "$LOG"; STALLED=1
    (TT_VISIBLE_DEVICES=2 timeout 120 tt-triage >> "$LOG" 2>&1 || true)
    kill -TERM -$PID 2>/dev/null; sleep 15; kill -KILL -$PID 2>/dev/null
    break
  fi
done
wait $PID; RC=$?
END=$(date -u +%FT%TZ)
UNCLEAN=0
[ $STALLED = 1 ] && UNCLEAN=1
[ $RC -ge 124 ] && UNCLEAN=1
if [ $RC -ne 0 ] && tail -c 200000 "$LOG" | grep -q -E "TT_THROW|TT_FATAL|Timeout waiting|hang"; then UNCLEAN=1; fi
if [ $UNCLEAN = 1 ]; then
  echo "== devjob unclean exit rc=$RC: resetting card 2,3" >> "$LOG"
  TT_VISIBLE_DEVICES=2,3 tt-smi -r >> "$LOG" 2>&1
  sleep 60
fi
printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$START" "$END" "$RC" "$COMMIT" "$LOG" "$*" >> "$JOBLOG"
echo "== devjob end $END rc=$RC unclean=$UNCLEAN" >> "$LOG"
exit $RC
