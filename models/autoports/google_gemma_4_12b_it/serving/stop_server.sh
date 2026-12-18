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
# listener pids from ss (lsof took minutes on this shared host)
for p in $(ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u); do
  cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  if [[ "$cmd" == "$ROOT/python_env/bin/python"*"vllm.entrypoints.openai.api_server"*"--port $PORT"* ]]; then
    echo "stopping API server $p (port $PORT)"; kill -TERM "$p"
  fi
done
for i in $(seq 1 60); do
  ls -l /proc/[0-9]*/fd 2>/dev/null | grep -q -E "/dev/tenstorrent/(0|1)$" || break
  sleep 2
done
# (a /proc scan: lsof took minutes on this shared host)
echo "processes on chips 0,1:"
for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q -E "/dev/tenstorrent/(0|1)$" && echo "  ${p#/proc/} $(tr '\0' ' ' < $p/cmdline | cut -c1-100)"; done
