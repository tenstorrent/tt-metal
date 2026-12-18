#!/bin/bash
# Hang monitor for a served eval: vLLM's API process keeps logging stats while the engine is stuck, so the devjob
# silence watchdog cannot see a device hang. This watches the adapter's own decode-progress line ("host per decode
# call", every 256 decode calls) and stops the server (devjob then resets the card) when requests are running but
# no decode progress was logged for LIMIT seconds.
#   hang_monitor.sh --name NAME [--limit 900]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=; LIMIT=900
while [ $# -gt 0 ]; do
  case $1 in
    --name) NAME=$2; shift ;;
    --limit) LIMIT=$2; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
ENV=/home/ttuser/bringup-gemma4-12b-p150/work/serve/$NAME/server.env
[ -f "$ENV" ] || { echo "no $ENV" >&2; exit 2; }
. "$ENV"
LOG=$LOGDIR/server.log
last_progress=$(date +%s)
last_count=$(grep -c "host per decode call\|prefill calls" "$LOG" 2>/dev/null || echo 0)
while [ -f "$ENV" ]; do
  sleep 60
  now=$(date +%s)
  c=$(grep -c "host per decode call\|prefill calls" "$LOG" 2>/dev/null || echo 0)
  if [ "$c" != "$last_count" ]; then last_count=$c; last_progress=$now; continue; fi
  running=$(grep -o "Running: [0-9]* reqs" "$LOG" | tail -1 | grep -o "[0-9]*")
  if [ "${running:-0}" -gt 0 ] && [ $((now - last_progress)) -gt "$LIMIT" ]; then
    echo "$(date -u +%FT%TZ) hang: $running running requests, no decode progress for $((now - last_progress)) s; stopping $NAME" | tee -a "$LOGDIR/hang_monitor.log"
    "$HERE/serve.sh" stop --name "$NAME"
    exit 1
  fi
  [ "${running:-0}" -eq 0 ] && last_progress=$now
done
