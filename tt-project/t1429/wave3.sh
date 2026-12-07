#!/bin/bash
# t1429 wave 3: start one more chain when a chain in blx04's line has ended, so this task never has more than 3 jobs
# in the line. Usage: wave3.sh <chain to wait for> <new chain>
# The new chain's plan is read at its start from tt-project/t1429/wave3.plan (a line: <chain> <plan> <optional
# plan or -> <max jobs>), so a later run of the task can change it or drop it: no line, nothing starts. No device
# here: the chain submits through blx04-submit.sh (600 s, preemptable).
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1429
W=${1:?chain to wait for}; N=${2:?new chain}
while [ ! -e "$D/$W.done" ]; do sleep 60; done
line=$(grep -E "^$N " "$D/wave3.plan" 2>/dev/null | head -1)
[ -n "$line" ] || { echo "wave3: no plan line for $N in $D/wave3.plan: nothing starts"; exit 0; }
set -- $line
echo "wave3: $W ended ($(cat "$D/$W.done")); starting chain $1 $(TZ=America/Los_Angeles date '+%H:%M PST')"
cd /home/smarton/fasth3/tt-metal && exec bash "$D/chain1429.sh" "$1" "$1" "$2" "${3:--}" "${4:-1}"
