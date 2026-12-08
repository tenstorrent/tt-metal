#!/bin/bash
# Task 1495: the wait probe of a hand-off (model-free, read-only, no ssh).
# Exit 0 when a marker in /home/smarton/fasth3/data/t1495 asks for a model run, 1 while none does.
# A marker a run has dealt with is listed in <data>/handled (one "<ARM>/<name>" a line) and is skipped.
D=${T1495_DATA:-/home/smarton/fasth3/data/t1495}
skip() { [ -e "$D/handled" ] && grep -qxF "$1" "$D/handled"; }
for f in W/CLIP W/FAILED W/EXIT W/P1-FRAMES N/CLIP N/FAILED N/EXIT N/P1-FRAMES; do
  skip "$f" && continue
  if [ -e "$D/$f" ]; then
    echo "task 1495: $f is there ($(head -c 120 "$D/$f" 2> /dev/null | tr '\n' ' '))"
    exit 0
  fi
done
# a chain that is gone without its exit code (a reboot, a kill) is a wake too
for a in W N; do
  skip "$a/chain" && continue
  [ -e "$D/$a/CLIP" ] && continue
  p=$(cat "$D/$a/chain.pid" 2> /dev/null)
  if [ -z "$p" ] || ! kill -0 "$p" 2> /dev/null; then
    echo "task 1495: the chain of arm $a is not running and left no exit code"
    exit 0
  fi
done
echo "task 1495: waits on a Beanfield host and on the renders (markers in $D)"
exit 1
