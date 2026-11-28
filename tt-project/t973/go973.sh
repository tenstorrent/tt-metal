#!/bin/bash
# t973: ttp checks on the task worktree's head, then the go file land973.sh waits for, once this run's lean verdict
# (ponytail.json, pass) names that head.   go973.sh <run dir> <head>
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t973 || exit 3
[ "$(git rev-parse HEAD)" = "$2" ] || { echo "head is not $2"; exit 3; }
until [ -s "$1/checks.rc" ]; do sleep 20; done; [ "$(cat "$1/checks.rc")" = 0 ] || { echo "ttp checks did not pass (rc $(cat "$1/checks.rc"))"; exit 4; }
n=0; until [ -e "$1/ponytail.json" ]; do n=$((n + 1)); [ $n -le 60 ] || { echo "no lean verdict after 30 min"; exit 5; }; sleep 30; done
python3 -I -c "import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if d['verdict'] == 'pass' and d['head'] == sys.argv[2] else 5)" "$1/ponytail.json" "$2" || { echo "lean verdict is not a pass on $2"; exit 5; }
touch "$1/e2e/go-${2:0:12}"; echo "go-${2:0:12} written"
