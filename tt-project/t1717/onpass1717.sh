#!/bin/bash
# onpass1717.sh: after probe1717p.sh passes: judge every pair folder of this evening (blx04: out/j*/, f201: c3f/out/*/)
# that has both arms' rows, with judge1717.py; the verdicts go to c4-verdict.txt (newest last). Reads files only.
D=/home/smarton/fasth3/data/t1717; J=$D/job; V=$D/c4-verdict.txt
{
  echo "onpass1717 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): marker '$(cat $D/pair-c4.sent 2> /dev/null)', f201 chain '$(cat $D/c3f/CHAIN-END 2> /dev/null)', c4 rc '$(cat $D/chain-c4.done 2> /dev/null)'"
  for d in $(ls -dtr $D/out/j*/ $D/c3f/out/*/ 2> /dev/null); do
    [ $d -nt $J/pair-submit.sh ] && [ -s $d/before/results.jsonl ] && [ -s $d/after/results.jsonl ] || continue
    case $d in */c3f/*) b=f201 ;; *) b=blx04 ;; esac
    echo "== $d ($b)"; python3 $J/judge1717.py $d $b | cut -c1-400
  done
} > $V.tmp 2>&1; mv $V.tmp $V; grep -a 'VERDICT1717\|^== \|^onpass' $V | cut -c1-300
