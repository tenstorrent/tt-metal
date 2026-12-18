#!/usr/bin/env bash
# Stop the server this run started (by devjob.sh pid file or port), never other processes.
# Usage: stop_server.sh <pid of the serve.sh/devjob.sh process>
set -u
PID=${1:?pid of serve.sh}
PGID=$(ps -o pgid= -p "$PID" | tr -d ' ')
# children of devjob run in their own session (setsid); kill the python server tree under $PID
pkill -TERM -P "$PID" 2>/dev/null
for c in $(pgrep -P "$PID"); do kill -TERM -- -"$c" 2>/dev/null; kill -TERM "$c" 2>/dev/null; done
sleep 15
echo "lsof on chips:"; lsof /dev/tenstorrent/0 /dev/tenstorrent/1 2>/dev/null | head
