#!/bin/bash
# t1081: posts each cell's `result:` note the moment its verdict is final (spec step 7), without a model run.
# A cell is final when judge calls it PASS or MISS with nothing pending and no interim label (all its VBench rows in,
# the CPU measures done, the look in look.json). Read-only on the scoring: starts, stops and touches no scorer.
# Ends when the four cells are sent, or at 08:30 PST 12-01. Markers: data/t1081/<cell>.sent, notes in <cell>.note.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1081; P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; T=$P/harness/bin/ttp; V=/home/smarton/fasth3/private/streaming/vae-cuts
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
vb() { local n=0 f; for f in $R/vb/$1-*.log; do grep -q '^VB ' "$f" 2>/dev/null && n=$((n + 1)); done; echo $n; }
rows() { case $1 in overlap32-10s-20seeds) echo $(( $(vb fl4-o32-10s) + $(vb fl4-o64-10s) )) 40 ;; overlap32-4s-20seeds) echo $(( $(vb fl4-o32-4s) + $(vb fl4-o64-4s) )) 40 ;;
  lofi-10s) echo $(( $(vb fl4-lofi-10s) + $(vb fl4-def-10s) )) 8 ;; lofi-4s) echo $(( $(vb fl4-lofi-4s) + $(vb fl4-def-4s) )) 8 ;; esac; }
CELLS="overlap32-10s-20seeds overlap32-4s-20seeds lofi-10s lofi-4s"
echo "cells1081 starts $(now)"
while [ "$(date +%s)" -lt 1796142600 ]; do
  left=0
  for c in $CELLS; do
    [ ! -e $R/$c.sent ] || continue
    left=$((left + 1)); set -- $(rows $c); [ "$1" -ge "$2" ] || continue
    [ -e $D/look.json ] || continue
    $P/harness/bin/fasth3-cpu $PY -I $D/score1081.py judge > $R/judge.out 2>&1 || { echo "judge failed $(now): $(tail -1 $R/judge.out)"; continue; }
    line=$($PY -I $D/score1081.py brief $c 2> /dev/null)
    case $line in
      *"not yet measured"* | *interim* | "") echo "$c not final yet $(now): ${line:0:160}" ;;
      *": PASS on "* | *": MISS on "*)
        note="result: t1081 cell $c, judged $(now) (blx04 jobs 834, 843, 860, 867; export x264 veryfast crf 17, no sharpen; look by AI on stills): ${line#- } Table: $V/TABLE.txt; pairs: $V/pairs/."
        echo "$note" > $R/$c.note
        if $T note "$note" > /dev/null 2>&1; then touch $R/$c.sent; $T obligation progress o350 "t1081: result note of cell $c sent $(now)" > /dev/null 2>&1 || true; echo "sent $c $(now)"
        else echo "note of $c failed $(now)"; fi ;;
      *) echo "$c: no call in the brief $(now): ${line:0:160}" ;;
    esac
  done
  [ $left -gt 0 ] || break
  sleep 120
done
echo "cells1081 ends $(now): $(ls $R/*.sent 2>/dev/null | wc -l) markers"
