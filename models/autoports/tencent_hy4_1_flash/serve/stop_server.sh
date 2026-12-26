#!/bin/bash
# Stop the server launch_server.sh started on this port: SIGTERM to vLLM, so the plugin closes the mesh and djob.sh sees
# a clean exit; only if that takes over two minutes, SIGTERM to djob.sh, which kills the job and resets the boards.
#   stop_server.sh [--port N]
M=$(cd "$(dirname "$0")/.." && pwd); WORK=$(cd "$M/../../../.." && pwd)/work
PORT=8000; [ "${1:-}" = --port ] && PORT=$2
DIR=${HY41_SERVE_DIR:-$WORK/serve/$PORT}
L=$(cat "$DIR/launcher.pid" 2>/dev/null); S=$(cat "$DIR/server.pid" 2>/dev/null)
is_ours() { [ -n "$1" ] && ps -o args= -p "$1" | grep -q "tencent_hy4_1_flash"; }
is_ours "$L" || is_ours "$S" || { echo "no server on port $PORT"; exit 0; }
# vLLM finishes running requests before it stops, and kills the engine if that outlasts --shutdown-timeout: abort them first
is_ours "$S" && curl -s -m 20 -o /dev/null -X POST "http://127.0.0.1:$PORT/pause?mode=abort&clear_cache=false"
is_ours "$S" && kill -TERM "$S"
for ((i = 0; i < 120; i++)); do
  if ! is_ours "$L" && ! is_ours "$S"; then rm -f "$DIR/server.pid" "$DIR/launcher.pid"; echo "stopped after ${i}s"; exit 0; fi
  sleep 1
done
echo "still running after 120s, stopping the launcher"; is_ours "$L" && kill -TERM "$L"
for ((i = 0; i < 180; i++)); do  # djob.sh kills the job, then resets the boards
  is_ours "$L" || is_ours "$S" || { rm -f "$DIR/server.pid" "$DIR/launcher.pid"; echo "killed, boards reset"; exit 1; }
  sleep 1
done
echo "the launcher is still there"; exit 1
