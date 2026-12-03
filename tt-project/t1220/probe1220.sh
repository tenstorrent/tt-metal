#!/bin/bash
# Wait probe of task #1220 (read only, model-free). Exit 0 once task #1205 has kept at least KEPT chain clips and none of
# its broker jobs is running (CHAIN-INTERIM.txt), or once the time BOUND (epoch s) has passed; 1 until then.
# usage: probe1220.sh KEPT BOUND
KEPT=${1:?clips kept to wait for}; BOUND=${2:?epoch bound}
F=/home/smarton/fasth3/private/lx-fl-pops/repro/CHAIN-INTERIM.txt
now=$(date +%s)
kept=$(grep -m1 -E '^CHAIN CLIPS KEPT' "$F" 2>/dev/null | grep -o -E '[0-9]+' | head -n1)
kept=${kept:-0}
running=$(grep -c -E '^[0-9]+ +\|.*\| *running *$' "$F" 2>/dev/null)
last=$(grep -E '^[0-9]+ +\|' "$F" 2>/dev/null | tail -n1 | tr -s ' ')
hf=$(ls /home/smarton/fasth3/private/hyperflow-chain8/clips 2>/dev/null | grep -c -E '^c[0-9]+\.mp4$')
state="task 1205 clips kept $kept (want $KEPT), jobs running ${running:-0}, last job row: ${last:-none}; task 1216 clips $hf"
if [ "$kept" -ge "$KEPT" ] && [ "${running:-0}" -eq 0 ]; then echo "task 1220: new rows are in. $state"; exit 0; fi
if [ "$now" -ge "$BOUND" ]; then echo "task 1220: time bound passed. $state"; exit 0; fi
echo "task 1220: waits on task 1205's and task 1216's jobs in blx04's line. $state; bound in $(( (BOUND-now)/60 )) min"; exit 1
