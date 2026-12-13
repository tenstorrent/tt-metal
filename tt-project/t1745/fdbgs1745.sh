#!/bin/bash
# fdbgs1745.sh: line C of the stock twin (fl1736-stock, text) against Console, the context row beside the first-dense text arm (same script as fdbg1745.sh, other clip).
# Console's text `mo` clip (one encode, crf 17) as the reference and the arm's delivered crf 17 clip of task 1736 as the
# arm, seeds 42, 43, 44, one pair after the other at nice 19 through fasth3-cpu. CPU only, read only. Prints FDBGS-END.
set -u
R=/home/smarton/fasth3/tt-metal/tt-project; CPU=$R/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
M=/home/smarton/fasth3/data/console-lines/measures; E=/home/smarton/fasth3/data/console-lines/enc
A=/home/smarton/fasth3/data/flash-sol/post/fl1736-sol5d1-vs-fl1736-stock/clips
for s in 42 43 44; do
  label=stockt-vs-ttc-s$s
  [ -s $M/bg-$label.jsonl ] && continue
  echo "$label $E/ttc-lx-mos-t-s$s.mp4 $A/fl1736-stock-mos-n243-fx-t-s$s-raw.mp4" > $M/bg-$label.pairs
  $CPU $PY -I $R/t990/bgstab.py --pairs $M/bg-$label.pairs --out $M/bg-$label.tmp --viz $M/bgviz > $M/bg-$label.log 2>&1 && mv $M/bg-$label.tmp $M/bg-$label.jsonl
  echo "fdbgs1745: $label rc=$? $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
done
echo "FDBGS-END $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
