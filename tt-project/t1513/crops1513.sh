#!/bin/bash
# crops1513.sh (task 1513): the 4x crops (frames 0, 8, 24, 96) and difference stills of every arm, one folder per seed,
# with 1437's crops1437.py; and the same for the 49 fetched frames of decode A (frames 0, 8, 24, 48). CPU only, through fasth3-cpu.
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1437; P=/home/smarton/fasth3/private/mystic-ref
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; CHILI=$CHAT/cb/chstill/chlk-s44.mp4
PY=$ROOT/python_env/bin/python; CPU=$ROOT/tt-project/harness/bin/fasth3-cpu; export TTP_TASK_ID=1513
rc=0
for s in 44 42 43; do
  O=$P/t1513/s$s; mkdir -p "$O/crops" "$O/diff"
  args=(); [ $s = 44 ] && args+=("ref=$P/clips/ref-s44.mp4")
  for a in S O SS SA SF; do args+=("$a=$P/clips/t13-$a-s$s.mp4"); done
  [ $s = 44 ] && args+=("B=$P/clips/t13-B-s44.mp4")
  "$CPU" "$PY" -I "$T/crops1437.py" "$PIC" "$O" "$CHILI" "${args[@]}" > "$O/crops.out" 2>&1 < /dev/null || { echo "FAILED crops s$s"; rc=1; }
done
A=/home/smarton/fasth3/data/t1513/A/A-s44-f0-48.mp4
if [ -s "$A" ]; then
  O=$P/t1513/s44-A-f0-48; mkdir -p "$O/crops" "$O/diff"
  "$CPU" "$PY" -I -c "
import sys
sys.path.insert(0, '$T')
import crops1437 as c
c.FR = [0, 8, 24, 48]; c.DFR = [8, 24, 48]
sys.argv = ['crops1437.py', '$PIC', '$O', '$CHILI', 'ref=$P/clips/ref-s44.mp4', 'O=$P/clips/t13-O-s44.mp4', 'A=$A', 'B=$P/clips/t13-B-s44.mp4']
c.main()" > "$O/crops.out" 2>&1 < /dev/null || { echo "FAILED crops A"; rc=1; }
fi
echo "crops1513 over rc $rc"; exit $rc
