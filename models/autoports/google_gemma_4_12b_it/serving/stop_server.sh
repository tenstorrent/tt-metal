#!/usr/bin/env bash
# Stop the server this run started, never other processes.
# Usage: stop_server.sh <pid of serve.sh> [port (default 8011)]
# Kills the serve.sh tree, then the vLLM API server listening on the port if (and only if) it runs from this
# checkout's python_env (vLLM's API server can outlive serve.sh, reparented to the user's init).
set -u
PID=${1:?pid of serve.sh}
PORT=${2:-8011}
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
pkill -TERM -P "$PID" 2>/dev/null
for c in $(pgrep -P "$PID"); do kill -TERM -- -"$c" 2>/dev/null; kill -TERM "$c" 2>/dev/null; done
for p in $(lsof -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null); do
  cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  if [[ "$cmd" == "$ROOT/python_env/bin/python"*"vllm.entrypoints.openai.api_server"*"--port $PORT"* ]]; then
    echo "stopping API server $p (port $PORT)"; kill -TERM "$p"
  fi
done
for i in $(seq 1 60); do
  lsof /dev/tenstorrent/0 /dev/tenstorrent/1 >/dev/null 2>&1 || break
  sleep 2
done
echo "lsof on chips:"; lsof /dev/tenstorrent/0 /dev/tenstorrent/1 2>/dev/null | head
