#!/bin/bash
# waitchain1280.sh <first chain> <name> <label> <plan file> [<max jobs, default 1>]: task #1280, arm S.
# Waits for the chain <first chain> to end, then runs chain1280.sh <name> <label> <plan> - <max jobs>, so the ex4
# chains (job A) go to blx04's line before the ex2 chains (job B), as RULE-EULER.txt (1) orders them. If the first
# chain did not keep its whole plan (its .done is not 0) nothing is submitted here: the cut order puts the second
# scene last, and the next run decides with what is left of the job cap.
# Run: ttp detach --idle-ok "waits on the blx04 broker" s-ex2 -- bash tt-project/t1280/waitchain1280.sh s-ex4 s-ex2 v1te tt-project/t1280/plan-s-ex2.txt 1
T=/home/smarton/fasth3/tt-metal/tt-project/t1280
F=${1:?first chain}; N=${2:?name}; L=${3:?label}; PF=${4:?plan file}; MAX=${5:-1}
PLAN=$(cat "$PF") || exit 2
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
while [ ! -e "$T/$F.done" ]; do sleep 30; done
rc=$(cat "$T/$F.done")
if [ "$rc" != 0 ]; then
  echo "$N: chain $F ended $rc (not its whole plan): nothing submitted for $N $(now)" >> "$T/$N.results"
  echo 20 > "$T/$N.done"
  exit 0
fi
exec bash "$T/chain1280.sh" "$N" "$L" "$PLAN" - "$MAX"
