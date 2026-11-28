#!/bin/bash
# t914: VBench for the arms on blx04's scoring places, the 10 s 10Eros arms first (list a), then the rest (list b).
# Clips whose log has a VB line are skipped, so a relaunch resumes. Markers: vb/list-a.done, vb/list-b.done (the rc).
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t914; V=/home/smarton/fasth3/data/t914/vb
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
rcall=0
for l in a b; do
  $P/harness/bin/fasth3-score --local --list $D/vb914.$l.list; rc=$?
  n=$(grep -ls '^VB ' $V/*.log | wc -l)
  echo "list $l rc=$rc, $n of 56 clips scored, $(now)"; echo $rc > $V/list-$l.done
  ttp progress report result --key vb914-list-$l "list $l rc=$rc, $n of 56 clips scored, $(now)" || true
  [ $rc = 0 ] || rcall=$rc
done
exit $rcall
