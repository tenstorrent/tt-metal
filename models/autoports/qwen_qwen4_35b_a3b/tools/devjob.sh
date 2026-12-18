#!/bin/bash
# Device job runner: one job at a time (flock), timeout, hang watchdog (log silence),
# reset of OUR card only on unclean exit, 60 s wait after reset, one log line per job.
# usage: devjob.sh <timeout_s> <hang_s> <logfile> -- cmd args...
set -u
TMO=$1; HANG=$2; LOG=$3; shift 3; [ "$1" == "--" ] && shift
M=/home/vkovacevic/bringup-qwen4-p300/tt-metal/models/autoports/qwen_qwen4_35b_a3b
LOCK=/tmp/qwen4_p300_devjob.lock
JOBLOG=$M/logs/jobs.log
: "${TT_VISIBLE_DEVICES:?must be set}"; : "${TT_MESH_GRAPH_DESC_PATH:?must be set}"
mkdir -p "$(dirname "$LOG")"
exec 9>$LOCK
flock 9
START=$(date -u +%FT%TZ); COMMIT=$(git -C $M rev-parse --short HEAD)
( "$@" ) > "$LOG" 2>&1 &
PID=$!
T0=$(date +%s); RC=""
while kill -0 $PID 2>/dev/null; do
  sleep 10
  NOW=$(date +%s)
  LAST=$(stat -c %Y "$LOG" 2>/dev/null || echo $NOW)
  if (( NOW - T0 > TMO )); then echo "[devjob] TIMEOUT ${TMO}s" >> "$LOG"; RC=124; break; fi
  if (( NOW - LAST > HANG )); then echo "[devjob] HANG: no log output for ${HANG}s" >> "$LOG"; RC=125; break; fi
done
if [ -n "$RC" ]; then
  (timeout 180 python tools/tt-triage.py > "$LOG.triage" 2>&1 || true)
  pkill -TERM -P $PID 2>/dev/null; kill -TERM $PID 2>/dev/null; sleep 5
  pkill -KILL -P $PID 2>/dev/null; kill -KILL $PID 2>/dev/null
  wait $PID 2>/dev/null
else
  wait $PID; RC=$?
fi
END=$(date -u +%FT%TZ)
UNCLEAN=0
if [ "$RC" != "0" ]; then
  if [ "$RC" -ge 124 ] || grep -qE "TT_THROW|TT_FATAL|Segmentation|core dumped|Aborted" "$LOG"; then UNCLEAN=1; fi
fi
if [ $UNCLEAN == 1 ]; then
  echo "[devjob] unclean exit rc=$RC: resetting card ${TT_VISIBLE_DEVICES}" >> "$LOG"
  TT_VISIBLE_DEVICES=0,1 tt-smi -r >> "$LOG" 2>&1; sleep 60
  # a reset can come back without the chip-to-chip ethernet link (device open then fails with
  # "connected_eth_cores.size() >= ..."): check by opening the mesh, reset again (at most twice) if it fails
  HERE_DJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  for k in 1 2; do
    if timeout 180 python -u "$HERE_DJ/open_check.py" >> "$LOG" 2>&1; then break; fi
    echo "[devjob] post-reset open check failed: resetting card again ($k)" >> "$LOG"
    TT_VISIBLE_DEVICES=0,1 tt-smi -r >> "$LOG" 2>&1; sleep 60
  done
fi
echo -e "$START\t$END\trc=$RC\treset=$UNCLEAN\t$COMMIT\t$LOG\t$*" >> $JOBLOG
flock -u 9
exit $RC
