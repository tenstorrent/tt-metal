#!/bin/bash
# look1513.sh (task 1513): the look sheets of every arm per seed and of decode A's 49 frames. CPU only, through fasth3-cpu.
ROOT=/home/smarton/fasth3/tt-metal; P=/home/smarton/fasth3/private/mystic-ref; O=$P/t1513/look; mkdir -p "$O"
PY=$ROOT/python_env/bin/python; CPU=$ROOT/tt-project/harness/bin/fasth3-cpu; export TTP_TASK_ID=1513; rc=0
for s in 44 42 43; do
  args=(); [ $s = 44 ] && args+=("ref=$P/clips/ref-s44.mp4")
  for a in O S SS SA SF; do args+=("$a=$P/clips/t13-$a-s$s.mp4"); done
  [ $s = 44 ] && args+=("B=$P/clips/t13-B-s44.mp4")
  "$CPU" "$PY" -I "$ROOT/tt-project/t1513/look1513.py" "$O" "s$s" 8,24,96 "${args[@]}" < /dev/null || { echo "FAILED look s$s"; rc=1; }
done
A=/home/smarton/fasth3/data/t1513/A/A-s44-f0-48.mp4
[ ! -s "$A" ] || "$CPU" "$PY" -I "$ROOT/tt-project/t1513/look1513.py" "$O" s44-A 8,24,48 "ref=$P/clips/ref-s44.mp4" "A=$A" "O=$P/clips/t13-O-s44.mp4" "B=$P/clips/t13-B-s44.mp4" < /dev/null || { echo "FAILED look A"; rc=1; }
echo "look1513 over rc $rc"; exit $rc
