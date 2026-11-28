#!/bin/bash
# t939: read the re-check of the fixed head b87c0f5f5f0 (chain939b; output /home/smarton/fasth3/data/t903/out/fix<sec>).
# check939b.sh [10 6]: per clip length one line `fix<sec> PASS|FAIL|NOT YET ...`, then the table of its records.
# PASS: both processes ended with rc 0 (the head before the fix aborted at the mesh close, rc 134, with TT_FATAL
# `cq_id 0 is out of range`), both passed (`done`), every decode's frames equal the whole clip's, no error record.
# Read-only. Exit 0: every length passed; 1: one is not there yet; 2: one failed.
R=/home/smarton/fasth3/data/t903/out; D=$(cd "$(dirname "$0")" && pwd); RC=0
for sec in ${@:-10 6}; do
  O=$R/fix$sec; L=$O/run.log; J=$O/results.jsonl
  if [ ! -e $O/done ] && ! grep -qs '^T903_EXIT=' $L && ! grep -qs "^fix$sec failed" $D/chain939b.results; then
    echo "fix$sec NOT YET (no done file; chain: $(grep -s "^fix$sec" $D/chain939b.state | tail -1 | tr '\t' ' '))"; [ $RC = 2 ] || RC=1; continue; fi
  rcs=$(grep -s '^\[t903\] first=' $L | sed 's/ lines=.*//' | tr '\n' ';')
  fatal=$(grep -cs 'TT_FATAL' $L); differ=$(grep -cs '"same": false' $J); same=$(grep -cs '"same": true' $J)
  bad=$(grep -csE '"kind": "(error|failed)"' $J)
  if [ -e $O/done ] && [ "$(grep -cs '^\[t903\] first=[a-z]* rc=0 ok=1' $L)" -ge 2 ] && ! grep -qs '^\[t903\] first=[a-z]* rc=[1-9]' $L \
     && [ "$fatal" = 0 ] && [ "$differ" = 0 ] && [ "$bad" = 0 ] && [ "$same" -gt 0 ]; then v=PASS; else v=FAIL; RC=2; fi
  echo "fix$sec $v: $rcs TT_FATAL lines=$fatal, decodes with identical frames=$same, differing=$differ, error records=$bad"
  [ $v = PASS ] || { echo "first error line: $(grep -nsE 'TT_FATAL|Traceback|FAILED|Error' $L | head -1 | cut -c1-300)"; tail -20 $L | cut -c1-300; }
  python3 -I $D/tab939.py fix$sec 2>&1 | cut -c1-400
done
exit $RC
