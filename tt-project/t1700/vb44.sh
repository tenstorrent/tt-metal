#!/bin/bash
# vb44.sh <chain log> <rc file of the first scoring list>: the VBench rows of seed 44 (task 1700).
# Waits until the chain's pic stage has written the rows of pair F with seed 44 (the pair folders then hold the three
# seed-44 scoring clips) and until the first scoring list (seeds 42, 43) has ended, then copies the three clips beside
# the others and scores them with fasth3-score --list (never by hand, one list at a time). A run again resumes: the
# tool skips rows whose log has a VB line. Exit: the tool's exit; 1 no clips or the wait ran out (WAIT1700V, 3 h).
set -u
LOG=${1:?the chain log}; RC=${LOG%.log}.rc; VA=${2:?the rc file of the first scoring list}
P=/home/smarton/fasth3/data/t1700/post
HERE=$(cd "$(dirname "$0")" && pwd); G=$(git -C "$HERE" rev-parse --show-toplevel) || exit 1
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S') EST vb44: $*"; }
t0=$(date +%s)
late() { [ $(($(date +%s) - t0)) -ge "${WAIT1700V:-10800}" ]; }
until grep -qE 'pic: .*rows1700\.sh fl1700a-lofi-3456 .*seeds 44' "$LOG" 2> /dev/null; do
  if [ -e "$RC" ]; then say "the chain ended without the rows line of pair F with seed 44"; break; fi
  if late; then say "VB44_FAIL the rows of pair F with seed 44 are not there after ${WAIT1700V:-10800} s"; exit 1; fi
  sleep 30
done
until [ -e "$VA" ]; do
  if late; then say "VB44_FAIL the first scoring list has not ended after ${WAIT1700V:-10800} s"; exit 1; fi
  sleep 30
done
L=$P/vb/vb-list-b.txt; : > "$L.tmp"
for lab in fl1700a-stock fl1700a-lofi-456 fl1700a-lofi-3456; do
  pair=fl1700a-lofi-456-vs-fl1700a-stock; [ $lab != fl1700a-lofi-3456 ] || pair=fl1700a-lofi-3456-vs-fl1700a-stock
  n=$lab-mos-n243-fx-t-s44-raw.mp4; src=$P/$pair/clips/$n
  [ -s "$src" ] || { say "VB44_FAIL no scoring clip $src"; exit 1; }
  cp -p "$src" "$P/vbclips/$n" || { say "VB44_FAIL copy of $src"; exit 1; }
  echo "$P/vbclips/$n $lab-s44-fast subject_consistency,background_consistency,imaging_quality $P/vb/$lab-s44-fast.log" >> "$L.tmp"
  echo "$P/vbclips/$n $lab-s44-ms motion_smoothness $P/vb/$lab-s44-ms.log" >> "$L.tmp"
  echo "$P/vbclips/$n $lab-s44-dd dynamic_degree $P/vb/$lab-s44-dd.log" >> "$L.tmp"
done
mv "$L.tmp" "$L"
say "scoring $(wc -l < "$L") rows of seed 44 ($L)"
"$G/tt-project/harness/bin/fasth3-score" --list "$L"; r=$?
say "VB44_END rc=$r, rows with a VB line: $(grep -l '^VB ' $P/vb/*-s44-*.log 2> /dev/null | wc -l) of 9"
exit $r
