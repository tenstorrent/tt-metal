#!/bin/bash
# Task 1895 wait probe (read only, model-free): exit 0 once an author render has ended (done or dead)
# or the clock reaches the epoch given as $1; exit 1 while neither. An ssh that fails counts as not ended.
ROOT=/home/smarton/fasth3/tt-metal
R=$ROOT/tt-project/state/runs
D=/mnt/raid/smarton/fasth3-t1895/detach
ended=""
while read -r box run name; do
  timeout 40 "$ROOT/tt-project/harness/bin/ttp" detach --check --host "$box" --mirror "$R/$run" "$D/$name" >/dev/null 2>&1
  rc=$?; { [ $rc -eq 0 ] || [ $rc -eq 4 ]; } && ended="$ended $name@$box"   # 0 ended, 4 failed or gone (a reboot)
done <<'LIST'
yyz2-c21u08 7405 ref-ex4-s45
yyz2-c21u08 7498 ref-ex4-s46c
yyz2-d30u08 7526 ref-ex2-s45r
yyz2-d30u08 7526 ref-ex2-s46r
yyz2-c31u02 7447 ref-ex5-s45b
yyz2-c31u02 7447 ref-ex5-s46b
LIST
if [ -n "$ended" ]; then echo "task 1895: author render ended:$ended"; exit 0; fi
if [ -n "$1" ] && [ "$(date +%s)" -ge "$1" ]; then echo "task 1895: time reached, read the renders and move the ex2 pair"; exit 0; fi
echo "task 1895: waits on the author fp32 renders (six running; the first to end is ex4 s45 on yyz2-c21u08, about 00:15-04:30 PST 12-15)"
exit 1
