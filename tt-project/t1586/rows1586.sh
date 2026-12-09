#!/bin/bash
# rows1586.sh <label>: after a split job of task 1586, write the rows (rows1586.py, CPU only) and post the ROWS line as
# a task note, with the progress lines of orders o634 and o636 (and o636's split-rows receipt on the first rows).
# Called by chain1586.sh after each job; a rerun by hand posts again only with POST=1.
set -u
D=$(cd "$(dirname "$0")" && pwd); L=$1; R=/home/smarton/fasth3/data/t1586
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
$PY $D/rows1586.py "$L" > $R/rows-$L.txt.tmp 2> $R/rows-$L.err || { echo "rows1586.py $L failed: $(tail -2 $R/rows-$L.err | cut -c1-300)"; exit 1; }
mv $R/rows-$L.txt.tmp $R/rows-$L.txt
[ ! -e $D/rows-$L.posted ] || [ "${POST:-}" = 1 ] || { echo "rows of $L written again, not posted again"; exit 0; }
now=$(TZ=America/Toronto date '+%H:%M EST')
ttp note "$(cat $R/rows-$L.txt)" || { echo "the ROWS note of $L was not taken"; exit 1; }
echo "$now" > $D/rows-$L.posted
ev="ROWS line of the $L job posted as a note of task 1586 at $now: $(head -c 600 $R/rows-$L.txt | tr '\n' ' ')"
ttp obligation progress o634 "$ev" || true
ttp obligation progress o636 "$ev" || true
if [ ! -e $D/rows.receipt ] && grep -q "s warm, mean of" $R/rows-$L.txt; then
  ttp obligation receipt o636 "$ev" --milestone split-rows && echo "$now $L" > $D/rows.receipt
fi
exit 0
