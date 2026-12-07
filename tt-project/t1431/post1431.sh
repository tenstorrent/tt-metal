#!/usr/bin/env bash
# READY1431
# post1431.sh <label>: after a job of task #1431. measure1431.py post (raw exports, the colour-over-diff videos,
# stills, one rows file a clip), then the model's table (RULE.txt R1-R8 of every arm against S and P). Run through
# harness/bin/fasth3-cpu (one process at a time for the task, nice 19, CPUs 16-23). A clip that has its rows is skipped.
set -u
L=${1:?label}
D=$(cd "$(dirname "$0")" && pwd)
R=${T1431_R:-/home/smarton/fasth3/data/t1431}
T=${T1431_X:-/home/smarton/fasth3/private/head-dip/t1431}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
O=$R/out/$L
case "$L" in v1td) echo "POST1431 $L: motion-scene clips (ex2), measured by motion1431.py at the worker's wake"; exit 0 ;; v1t | v1tb | v1tc) M=ErosMax ;; mys | mysb) M=Mystic ;; *) echo "POST1431 unknown label $L"; exit 3 ;; esac
[ -d "$O" ] || { echo "POST1431 no folder $O"; exit 3; }
# while a job of this task is on the device this waits (at most 20 minutes): its load is kept out of that job's
# seconds per clip (R8 reads them)
n=0
while [ $n -lt 40 ] && [ -z "${T1431_NOWAIT:-}" ] && tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r' | grep -q 't1431/run1431'; do
  n=$((n + 1)); sleep 30
done
"$PY" -I "$D/measure1431.py" post "$O" || { echo "POST1431 post failed for $L"; exit 1; }
n=$(ls "$T"/rows/*.json 2>/dev/null | grep -c . || true)
echo "POST1431 rows ok $L: $n clips"
"$PY" -I "$D/measure1431.py" table $M > "$T/table-$M.log" 2>&1 || { echo "POST1431 table $M: rc $? ($(tail -1 "$T/table-$M.log" | cut -c1-200))"; exit 1; }
echo "POST1431 table $M: $T/rows-$M.txt"
# a short automatic note of the table's R1 column and verdict lines (the worker reads and judges the rows at its wake)
if [ -z "${T1431_NONOTE:-}" ]; then
  r1=$(awk '/^R1 dip/ { r = 1; next } /^$/ { r = 0 } r && !/^  arm/' "$T/rows-$M.txt" | awk -F '   +' '{ printf "%s: %s; ", $1, $2 }' | tr -s ' ')
  vd=$(awk '/^Verdict lines/ { r = 1; next } /^$/ { r = 0 } r' "$T/rows-$M.txt" | tr -s ' ' | tr '\n' ';')
  sd=$(head -1 "$T/rows-$M.txt" | sed -n 's/.*seeds \([0-9 ]*\);.*/\1/p')
  msg="ROWS head-dip $M auto (1/1): automatic, after job label $L, not yet read by the worker of [task #1431](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1431). R1 dip D, px down in frames 1-8, seeds $sd (raw export | lossless | against the start picture):$r1 Verdict lines:${vd:- none yet} Table: $T/rows-$M.txt"
  if [ -n "${T1431_NOTE_DRY:-}" ]; then printf '%s\n' "$msg" | head -c 1090; echo; else ttp note "$(printf '%s' "$msg" | head -c 1090)" > /dev/null 2>&1 || true; fi
fi
ttp progress report result --key "post-$L-$n" "task 1431 post step $L: $n clips measured, table $T/rows-$M.txt" > /dev/null 2>&1 || true
exit 0
