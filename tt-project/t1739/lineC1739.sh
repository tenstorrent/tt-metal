#!/bin/bash
# lineC1739.sh <list>: line C against TT Console read as t1745/fdbg1745.sh and fdbgs1745.sh read it (bgstab.py --pairs,
# Console's clip as the reference, one pair after the other through fasth3-cpu). A list line is
#   <label> <Console clip, the reference> <the row's clip>
# Writes /home/smarton/fasth3/data/t1739/measures/console/bg-<label>.jsonl; a pair that is there is skipped. CPU only.
set -u
R=/home/smarton/fasth3/tt-metal/tt-project; CPU=$R/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
M=/home/smarton/fasth3/data/t1739/measures/console; mkdir -p $M/bgviz
while read -r label ref clip; do
  [ -n "$label" ] || continue
  [ -s $M/bg-$label.jsonl ] && continue
  [ -s "$ref" ] && [ -s "$clip" ] || { echo "lineC1739: $label: a clip is missing"; continue; }
  echo "$label $ref $clip" > $M/bg-$label.pairs
  $CPU $PY -I $R/t990/bgstab.py --pairs $M/bg-$label.pairs --out $M/bg-$label.tmp --viz $M/bgviz > $M/bg-$label.log 2>&1 < /dev/null && mv $M/bg-$label.tmp $M/bg-$label.jsonl
  echo "lineC1739: $label rc=$? $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
done < "$1"
echo "LINEC-END $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
