#!/bin/bash
# bg1513.sh (task 1513): background kept and swim rows of every clip, shown beside the rule's rows (they decide nothing).
# The measures are chat-run's bgkept.py and swim.py, read-only, as task 1437's post step ran them. CPU only, through fasth3-cpu.
ROOT=/home/smarton/fasth3/tt-metal; P=/home/smarton/fasth3/private/mystic-ref; CHAT=/home/smarton/chat-run
PY=$ROOT/python_env/bin/python; CPU=$ROOT/tt-project/harness/bin/fasth3-cpu; export TTP_TASK_ID=1513; rc=0
while IFS='|' read -r n _; do
  [ -n "$n" ] || continue; c=$P/clips/$n.mp4; [ -s "$c" ] || { echo "no clip $n"; continue; }
  "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" < /dev/null 2> /dev/null | tail -n 1 > "$P/rows/$n.bg.json" || { echo "FAILED bg $n"; rc=1; }
  "$CPU" "$PY" -I "$CHAT/swim.py" "$c" < /dev/null 2> /dev/null | tail -n 1 > "$P/rows/$n.swim.json" || { echo "FAILED swim $n"; rc=1; }
done < "$ROOT/tt-project/t1513/clips1513.lst"
echo "bg1513 over rc $rc"; exit $rc
