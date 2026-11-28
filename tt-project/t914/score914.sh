#!/bin/bash
# t914: VBench for the arms, the 10 s 10Eros arms first (list a), then the rest (list b), in chunks of 5 clips:
# fasth3-score picks each chunk's route itself (exabox when its connection is up, else blx04's places).
# Clips whose log has a VB line are skipped, so a relaunch resumes. Marker: vb/all.done (the rc).
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t914; V=/home/smarton/fasth3/data/t914/vb
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
rcall=0; T=$(mktemp -d); rm -f $V/all.done
cat $D/vb914.a.list $D/vb914.b.list | while read -r clip tag dims log; do
  grep -qs '^VB ' "$log" || echo "$clip $tag $dims $log"
done | split -l 5 - $T/c.
for c in $T/c.*; do
  [ -s "$c" ] || continue
  $P/harness/bin/fasth3-score --list $c; rc=$?
  n=$(grep -ls '^VB ' $V/*.log | wc -l)
  echo "chunk $(basename $c) rc=$rc, $n of 56 clips scored, $(now)"
  ttp progress report result --key vb914-$(basename $c) "chunk $(basename $c) rc=$rc, $n of 56 clips scored, $(now)" || true
  [ $rc = 0 ] || rcall=$rc
done
echo $rcall > $V/all.done
exit $rcall
