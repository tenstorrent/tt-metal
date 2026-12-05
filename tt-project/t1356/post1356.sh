#!/usr/bin/env bash
# post1356.sh <label>: after a job of task #1356. measure1356.py post (exports, lossless frames 0-16 kept, the head
# and pose rows, the whole lossless dumps of the one-pass clips removed), then the table. Run it through
# harness/bin/fasth3-cpu (one process, nice 19, CPUs 16-23). Each step is skipped for a clip that has it.
# The FIRST: note (arm N's D per seed against the control, RULE-INPUT.txt's line) goes out once, from here.
set -u
L=${1:?label}
D=$(cd "$(dirname "$0")" && pwd)
R=/home/smarton/fasth3/data/t1356
T=/home/smarton/fasth3/private/head-dip-rate/input
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
O=$R/out/$L
[ -d "$O" ] || { echo "POST1356 no folder $O"; exit 3; }
first() {  # once, when arm N has its 10 rows
  [ -e "$D/first-note.sent" ] && return 0
  [ "$(ls "$T"/rows/v1t-ex4s-10-f8-sn-s*.json 2>/dev/null | grep -c .)" = 10 ] || return 0
  "$PY" -I "$D/measure1356.py" table > /dev/null || return 0
  body=$("$PY" -I "$D/measure1356.py" first 2>/dev/null | head -c 3000)
  if [ -n "$body" ] && ttp note "FIRST: [task #1356](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1356) $body Table: $T/table.txt"; then
    date -u +%FT%TZ > "$D/first-note.sent"
    echo "POST1356 FIRST note sent"
  fi
}
"$PY" -I "$D/measure1356.py" post "$O" sn || { echo "POST1356 post failed for $L (arm N)"; exit 1; }
first
"$PY" -I "$D/measure1356.py" post "$O" || { echo "POST1356 post failed for $L"; exit 1; }
"$PY" -I "$D/measure1356.py" table > /dev/null || { echo "POST1356 table failed"; exit 1; }
first
n=$(ls "$T"/rows/*.json 2>/dev/null | grep -c . || true)
echo "POST1356 ok $L: $n clips with rows, table $T/table.txt"
ttp progress report result --key "post-$L-$n" "task 1356 post step $L: $n clips measured, table $T/table.txt" > /dev/null 2>&1 || true
exit 0
