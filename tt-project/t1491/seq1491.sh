#!/bin/bash
# seq1491.sh <after-name> <after-label> <name> <block> [<block> ...]
# Task 1491: one job of ours in blx04's line at a time. Waits for chain <after-name> to end and starts chain <name>
# only when that job ended 0 or 7 (run1491.sh: done or resumable) and left a non-empty ops CSV and a prof json in
# out/<after-label>; else it stops and says why. Launch:
#   ttp detach <tag> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1491/seq1491.sh prof1 pr1 prof3 pr3=...
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); Q=/home/smarton/fasth3/data/t1491
A=${1:?after-name}; AL=${2:?after-label}; N=${3:?name}; shift 3
while [ ! -e "$D/$A.done" ]; do sleep 15; done
rc=$(cat "$D/$A.done")
case $rc in 0|7) ;; *) echo "seq1491: $A ended $rc: $N not started"; exit 3 ;; esac
csv=$(ls -S $Q/out/$AL/ops.*.csv 2>/dev/null | head -1); js=$(ls $Q/out/$AL/prof.*.json 2>/dev/null | head -1)
[ -s "$csv" ] && [ -s "$js" ] || { echo "seq1491: $A left no ops csv or no prof json in out/$AL: $N not started"; exit 4; }
exec bash "$D/chain1491.sh" "$N" "$@"
