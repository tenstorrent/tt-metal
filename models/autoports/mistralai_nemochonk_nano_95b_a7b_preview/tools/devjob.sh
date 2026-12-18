#!/bin/bash
# devjob.sh NAME TIMEOUT_S STALL_S -- CMD...
# Runs one device job at a time on the QB2 (global flock), with a timeout and a hang watchdog
# (no new output for STALL_S seconds -> tt-triage dump, kill). After an unclean exit
# (signal, timeout, stall, or TT_THROW/TT_FATAL in the log) resets the boards (tt-smi -r) and waits 60 s.
# Every job appends one line to $JOBLOG (name, commit, start, end, rc, log path).
# Output goes to $LOGDIR/NAME.<ts>.log and is also tee'd to stdout.
set -u
NAME=$1; TMO=$2; STALL=$3; shift 3; [ "${1:-}" = "--" ] && shift
RUNDIR=/home/ttuser/bringup-nemochonk-claude/runs/nemochonk-claude
LOCK=$RUNDIR/devjob.lock
JOBLOG=${JOBLOG:-$RUNDIR/devjobs.log}
LOGDIR=${LOGDIR:-$RUNDIR/joblogs}
mkdir -p "$LOGDIR"
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$LOGDIR/$NAME.$TS.log
COMMIT=$(git -C /home/ttuser/bringup-nemochonk-claude/tt-metal rev-parse --short HEAD 2>/dev/null)
exec 9>"$LOCK"
echo "[devjob] waiting for device lock ($NAME)" >&2
flock 9
START=$(date -u +%FT%TZ)
echo "[devjob] start $NAME at $START commit $COMMIT log $LOG" >&2
# never start on busy boards (someone else's process)
if lsof /dev/tenstorrent/* >/dev/null 2>&1; then
  echo "[devjob] boards busy:" >&2; lsof /dev/tenstorrent/* >&2
  echo "$NAME $COMMIT $START $(date -u +%FT%TZ) rc=BUSY $LOG" >> "$JOBLOG"; exit 75
fi
PYTHONUNBUFFERED=1 setsid bash -c "$(printf '%q ' "$@")" > "$LOG" 2>&1 &
PID=$!
tail -n +1 -f "$LOG" --pid=$PID &
TAILPID=$!
RC=; WHY=
T0=$(date +%s)
while kill -0 $PID 2>/dev/null; do
  sleep 5
  NOW=$(date +%s)
  LAST=$(stat -c %Y "$LOG")
  if [ $((NOW-T0)) -gt "$TMO" ]; then WHY=timeout; break; fi
  if [ $((NOW-LAST)) -gt "$STALL" ]; then WHY=stall; break; fi
done
if [ -n "$WHY" ]; then
  echo "[devjob] $WHY: triage + kill" | tee -a "$LOG" >&2
  timeout 300 tt-triage >> "$LOG.triage" 2>&1 || true
  kill -TERM -- -$PID 2>/dev/null; sleep 10; kill -KILL -- -$PID 2>/dev/null
  wait $PID 2>/dev/null; RC=$WHY
else
  wait $PID; RC=$?
fi
kill $TAILPID 2>/dev/null
UNCLEAN=0
[ "$RC" != "0" ] && UNCLEAN=1
grep -q "TT_THROW\|TT_FATAL\|Segmentation fault\|core dumped" "$LOG" && UNCLEAN=1
if [ "$UNCLEAN" = 1 ]; then
  # wait for our processes to release the boards
  for i in $(seq 1 30); do lsof -u "$USER" /dev/tenstorrent/* >/dev/null 2>&1 || break; sleep 2; done
  if [ "$RC" != "0" ] || grep -q "TT_THROW\|TT_FATAL" "$LOG"; then
    echo "[devjob] unclean exit (rc=$RC): tt-smi -r, wait 60 s" | tee -a "$LOG" >&2
    tt-smi -r >> "$LOG" 2>&1; sleep 60
  fi
fi
END=$(date -u +%FT%TZ)
echo "$NAME $COMMIT $START $END rc=$RC $LOG" >> "$JOBLOG"
echo "[devjob] end $NAME rc=$RC" >&2
[ "$RC" = "0" ] && exit 0 || exit 1
