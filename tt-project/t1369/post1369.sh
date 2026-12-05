#!/usr/bin/env bash
# post1369.sh <label>: after a job of task #1369. measure1369.py post (raw exports, lossless frames 0-16 kept, the
# head rows), then rows1369.py for each sampler block (RULE-HOLD.txt R1-R7 of arm A against off). Run it through
# harness/bin/fasth3-cpu (one process at a time for the task, nice 19, CPUs 16-23). A step is skipped for a clip
# that has it. The FIRST: note of a block goes out once, from here, when both arms have the five seeds; then
# pairs1369.sh makes that block's pairs.
set -u
L=${1:?label}
D=$(cd "$(dirname "$0")" && pwd)
R=/home/smarton/fasth3/data/t1369
T=/home/smarton/fasth3/private/head-dip-rate/hold-A
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
O=$R/out/$L
[ -d "$O" ] || { echo "POST1369 no folder $O"; exit 3; }
# while a job of this task is on the device this waits (at most 20 minutes): its load is kept out of that job's
# seconds per clip (R6 reads them)
n=0
while [ $n -lt 40 ] && tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r' | grep -q 't1369/run1369'; do
  n=$((n + 1)); sleep 30
done
"$PY" -I "$D/measure1369.py" post "$O" || { echo "POST1369 post failed for $L"; exit 1; }
n=$(ls "$T"/rows/*.json 2>/dev/null | grep -c . || true)
echo "POST1369 head rows ok $L: $n clips"
[ -e "$D/rows1369.py" ] || { echo "POST1369 no rows1369.py yet: head rows only"; exit 0; }
for b in euler lcm; do
  "$PY" -I "$D/rows1369.py" $b > "$T/rows-$b.log" 2>&1 || { echo "POST1369 rows $b: rc $? ($(tail -1 "$T/rows-$b.log" | cut -c1-200))"; continue; }
  echo "POST1369 rows $b: $(tail -1 "$T/rows-$b.log" | cut -c1-200)"
  [ -s "$T/first-$b.txt" ] && [ ! -e "$D/first-note.$b.sent" ] || continue
  if ttp note "FIRST: [task #1369](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1369) $(head -c 3200 "$T/first-$b.txt") Rows: $T/rows-$b.txt"; then
    date -u +%FT%TZ > "$D/first-note.$b.sent"; echo "POST1369 FIRST note sent ($b)"
  fi
done
# playable pairs and opening sheets of a block that has its five seeds (kept when they exist), after the notes
for b in euler lcm; do
  [ -s "$T/first-$b.txt" ] || continue
  bash "$D/pairs1369.sh" $b > "$T/pairs-$b.log" 2>&1 || echo "POST1369 pairs $b: rc $? ($(tail -1 "$T/pairs-$b.log" | cut -c1-200))"
done
ttp progress report result --key "post-$L-$n" "task 1369 post step $L: $n clips measured, rows under $T" > /dev/null 2>&1 || true
exit 0
