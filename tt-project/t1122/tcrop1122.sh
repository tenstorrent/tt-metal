#!/bin/bash
# tcrop1122.sh <set> <clip name>...: the chat agent's tcrop.py (read only, run with -I from another directory) on a start-frame set:
# its two windows of the hedgehog start frame (1150,300,192 and 0,270,192), 8 frames from frame 0 (the first frames) and from frame
# 121 (mid clip), every clip of the set in one sheet. Writes crops/tcrop-<set>-<window>-f<start>.jpg and their printed rows to
# measures/tcrop-<set>.txt. CPU only, one process at a time (fasth3-cpu).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
O=/home/smarton/fasth3/private/served-vs-dense
S=$1; shift
clips=()
for n in "$@"; do
  case $n in /*) c=$n ;; *) c=$O/clips/$n.mp4 ;; esac
  [ -s "$c" ] && clips+=("$c") || echo "tcrop1122: no clip $c" >&2
done
[ ${#clips[@]} -gt 0 ] || exit 1
mkdir -p $O/measures
cd /home/smarton/fasth3/data/t1122/tmp || exit 1
: > $O/measures/tcrop-$S.txt.tmp
for win in 1150,300,192 0,270,192; do
  for start in 0 121; do
    out=$O/crops/tcrop-$S-w${win//,/_}-f$start.jpg
    echo "== $(basename $out): window $win, 8 frames from frame $start; clips in sheet order: $*" >> $O/measures/tcrop-$S.txt.tmp
    $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/chat-run/tcrop.py $out $win $start "${clips[@]}" >> $O/measures/tcrop-$S.txt.tmp 2>> $O/measures/tcrop.err || exit 1
  done
done
mv $O/measures/tcrop-$S.txt.tmp $O/measures/tcrop-$S.txt
cat $O/measures/tcrop-$S.txt
