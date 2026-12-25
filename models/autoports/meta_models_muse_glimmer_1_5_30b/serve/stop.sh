#!/bin/bash
# stop.sh [--port N]: stop the server launch.sh started on this port, and nothing else.
# SIGTERM to vLLM first (the worker closes the mesh, so the boards need no reset), SIGKILL to its own session after 180 s.
set -u
CK=$(cd "$(dirname "$0")/../../../.." && pwd); W=$(dirname "$CK"); PORT=${PORT:-8000}
[ "${1:-}" = --port ] && PORT=$2
RUN=${RUN:-$W/work/serve/run-$PORT}
P=$(cat "$RUN/pid" 2>/dev/null) || { echo "stop.sh: no server recorded in $RUN"; exit 0; }
tr '\0' ' ' < "/proc/$P/cmdline" 2>/dev/null | grep -qE "serve.*--port $PORT( |$)" || {
  echo "stop.sh: pid $P is not our server any more"; rm -f "$RUN/pid"; exit 0; }
S=$P # vLLM itself, or devjob.sh, whose child it is (in a session of its own)
grep -qa devjob.sh "/proc/$P/cmdline" && S=$(ps -o pid=,args= --ppid "$P" | awk '/vllm.entrypoints.cli.main serve/ {print $1; exit}')
[ -n "$S" ] || { echo "stop.sh: still waiting for the boards; cancelled"; kill -TERM -- "-$P"; rm -f "$RUN/pid"; exit 0; }
kill -TERM "$S"
for _ in $(seq 180); do kill -0 "$P" 2>/dev/null || break; sleep 1; done
if kill -0 "$P" 2>/dev/null; then echo "stop.sh: killing session $S"; kill -KILL -- "-$S"
  for _ in $(seq 120); do kill -0 "$P" 2>/dev/null || break; sleep 1; done; fi
rm -f "$RUN/pid"; echo "stopped the server on port $PORT"
