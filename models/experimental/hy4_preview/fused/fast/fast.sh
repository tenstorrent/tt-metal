#!/usr/bin/env bash
# fast.sh start | stop | status | prune [--dry]      the dispatcher of the Hy4 fast server (fastd.py), detached.
#   start   refuses when one already answers; survives the caller (setsid nohup), cwd /, a clean environment
#   stop    ONE SIGTERM: the request in the worker is finished, the device closed, the Galaxy lock released;
#           waits for fastd to go (no second signal, never a kill)
#   status  fastd's state as JSON
# HY4_MOCK=1 addresses the mock instance (its own socket directory; no board, no lock).
set -u
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mock=${HY4_MOCK:-0}
base=/run/user/$(id -u); [ -d "$base" ] || base=/tmp
# HY4_FAST_INSTANCE=<name>: a named instance (its own socket directory and logs): e.g. "tree", where client.py --tree
# sends the requests that need a window of their own tree (a model cell); the unnamed one is the kernel agent's.
run=${HY4_FAST_RUN:-$base/hy4-fast-$(id -u)$([ "$mock" = 1 ] && echo -mock)${HY4_FAST_INSTANCE:+-$HY4_FAST_INSTANCE}}
logs=${HY4_FAST_LOGS:-/mnt/data/zni/hy4/logs}
out=$HOME/zni/g50fast_fastd$([ "$mock" = 1 ] && echo _mock).out
case "${1:-status}" in
    start)
        if /usr/bin/python3 "$here/client.py" --status > /dev/null 2>&1; then
            echo "fastd already answers on $run/fastd.sock (pid $(cat "$run/fastd.pid" 2>/dev/null))"; exit 0
        fi
        mkdir -p "$run"
        pass=()
        while IFS='=' read -r k v; do case "$k" in HY4_FAST_*|HY4_KBUILD) pass+=("$k=$v") ;; esac; done < <(env)
        # a simple command in the background (fork + exec: no shell of this script stays behind as fastd's parent,
        # holding the caller's pipe and this file under /mnt/data)
        cd /
        setsid nohup env -i PATH="$PATH" HOME="$HOME" USER="$(id -un)" LANG=C.UTF-8 HY4_MOCK="$mock" \
            "${pass[@]}" /usr/bin/python3 "$here/fastd.py" >> "$out" 2>&1 < /dev/null &
        for _ in $(seq 50); do
            [ -S "$run/fastd.sock" ] && /usr/bin/python3 "$here/client.py" --status > /dev/null 2>&1 && break
            sleep 0.1
        done
        if [ -f "$run/fastd.pid" ]; then echo "fastd started: pid $(cat "$run/fastd.pid"), socket $run/fastd.sock, output $out, log $logs/g50fast$([ "$mock" = 1 ] && echo _mock)_d.log"
        else echo "fastd did not start; see $out"; exit 1; fi ;;
    stop)
        pid=$(cat "$run/fastd.pid" 2>/dev/null) || { echo "no fastd pid file in $run"; exit 0; }
        kill -0 "$pid" 2>/dev/null || { echo "fastd pid $pid is not running"; rm -f "$run/fastd.pid" "$run/fastd.sock"; exit 0; }
        kill -TERM "$pid"
        echo "SIGTERM to fastd pid $pid; waiting for it to close the window"
        while kill -0 "$pid" 2>/dev/null; do sleep 0.5; done
        echo "fastd is gone" ;;
    status)
        HY4_MOCK=$mock /usr/bin/python3 "$here/client.py" --status ;;
    prune)
        shift; /usr/bin/python3 "$here/prune.py" "$@" ;;
    *) echo "usage: fast.sh start|stop|status|prune [--dry]"; exit 2 ;;
esac
