#!/bin/bash
# Task 1951: waits for the detached sender (at most 70 min), then makes the table of the timed job (CPU only).
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7821/t1951-c21.rc
D=/home/smarton/fasth3/data/t1951
for _ in $(seq 1 420); do [ -e "$RC" ] && break; sleep 10; done
[ -e "$RC" ] || { echo "after-send: the sender still runs after 70 min"; exit 3; }
echo "after-send: sender rc file: $(head -c 80 "$RC")"
[ -s "$D/timed.final" ] || { echo "after-send: no timed.final (no timed job result)"; tail -n 5 "$D/chain-steps.log"; exit 4; }
F=$(head -n 1 "$D/timed.final")
[ -d "$F" ] || { echo "after-send: timed.final names no folder: $F"; exit 5; }
timeout 900 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python \
  "$D/job/rows1951.py" "$F" > "$D/rows-table.log" 2>&1
echo "after-send: table rc=$? $(wc -l < "$D/rows-table.log") lines in $D/rows-table.log for $F"
