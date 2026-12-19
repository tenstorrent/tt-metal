#!/usr/bin/env bash
# Device job runner for the p300 target (chips 0,1 of one card).
# Usage: devjob.sh <timeout_s> <hang_s> <logfile> -- <command...>
#  - one device job at a time (flock on $LOCK, waits for it)
#  - per-job timeout, hang watchdog (no log growth for hang_s seconds -> kill); 0 turns either off
#  - on unclean exit (signal / timeout / nonzero with TT_THROW|TT_FATAL in the log) resets OUR card only and waits 60 s
#  - one line per job in $JOBLOG (command, start, end, rc, commit)
set -u
LOCK=/home/ttuser/bringup-gemma4-12b-p300/devjob.lock
JOBLOG=/home/ttuser/bringup-gemma4-12b-p300/tt-metal/models/autoports/google_gemma_4_12b_it/doc/jobs.log
TO=$1; HANG=$2; LOG=$3; shift 3; [ "$1" = "--" ] && shift
export TT_VISIBLE_DEVICES=${TT_VISIBLE_DEVICES:-0,1}
export TT_MESH_GRAPH_DESC_PATH=${TT_MESH_GRAPH_DESC_PATH:-/home/ttuser/bringup-gemma4-12b-p300/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto}
mkdir -p "$(dirname "$LOG")" "$(dirname "$JOBLOG")"
exec 9>"$LOCK"
echo "[devjob] waiting for device lock..." >&2
flock 9
START=$(date -u +%FT%TZ)
COMMIT=$(git -C /home/ttuser/bringup-gemma4-12b-p300/tt-metal rev-parse --short HEAD 2>/dev/null)
: > "$LOG"
setsid "$@" >>"$LOG" 2>&1 9>&- &
PID=$!
T0=$(date +%s); LAST=$T0; LASTSZ=0; KILLED=""
while kill -0 $PID 2>/dev/null; do
  sleep 5
  NOW=$(date +%s); SZ=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  if [ "$SZ" != "$LASTSZ" ]; then LAST=$NOW; LASTSZ=$SZ; fi
  if [ "$TO" -gt 0 ] && [ $((NOW-T0)) -gt "$TO" ]; then KILLED=timeout; fi
  if [ "$HANG" -gt 0 ] && [ $((NOW-LAST)) -gt "$HANG" ]; then KILLED=hang; fi
  if [ -n "$KILLED" ]; then
    echo "[devjob] $KILLED after $((NOW-T0))s, killing" >>"$LOG"
    kill -TERM -$PID 2>/dev/null; sleep 10; kill -KILL -$PID 2>/dev/null
    break
  fi
done
wait $PID; RC=$?
[ -n "$KILLED" ] && RC=124
END=$(date -u +%FT%TZ)
UNCLEAN=""
if [ -n "$KILLED" ] || [ $RC -gt 128 ]; then UNCLEAN=1; fi
if [ $RC -ne 0 ] && grep -qE "TT_THROW|TT_FATAL|Segmentation|core dumped" "$LOG"; then UNCLEAN=1; fi
if [ -n "$UNCLEAN" ]; then
  echo "[devjob] unclean exit rc=$RC -> resetting card ($TT_VISIBLE_DEVICES)" >>"$LOG"
  TT_VISIBLE_DEVICES=0,1 tt-smi -r >>"$LOG" 2>&1
  sleep 60
fi
printf '%s\t%s\t%s\trc=%s\t%s\t%s\t%s\n' "$START" "$END" "$COMMIT" "$RC" "${KILLED:-}${UNCLEAN:+ reset}" "$LOG" "$*" >> "$JOBLOG"
echo "[devjob] rc=$RC log=$LOG" >&2
tail -n 30 "$LOG"
exit $RC
