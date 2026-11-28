#!/bin/bash
# t809: the tables once the chain ended. No device.
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t809; R=/home/smarton/fasth3/data/t809
echo "chain.done: $(cat $R/chain.done 2>&1)"; cat $D/chain809.jobs 2>/dev/null; cat $R/fail-* 2>/dev/null
python3 $D/quality809.py
for f in 158 243; do
  [ -s $R/out/f$f/results.jsonl ] || continue
  echo "== f$f, fasth3_ab table =="
  python3 $D/fasth3_ab.py table $R/out/f$f/results.jsonl
  python3 $D/fasth3_ab.py table $R/out/f$f/results.jsonl --reconcile off on forwards | $P/harness/bin/fasth3-reconcile
done
