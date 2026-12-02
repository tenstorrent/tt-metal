#!/bin/bash
# probe1117.sh: task #1117's retry_when (read only, seconds). Exit 0 when a clause-test label is over and not yet read
# (a label is over when its chain wrote its end mark: exports and strips written, or the chain failed; it is read once
# read1117.sh bgkept wrote out/read-<label>.done), or when a label's chain is gone with no end mark (killed, a reboot:
# no end mark would ever come), or when both labels are read; else 1.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1117; RUN=$D/../state/runs/4077
open=0; due=; gone=; unread=0
for L in s025nc s000nc; do
  [ -e $R/out/read-$L.done ] && continue
  unread=$((unread + 1))
  if [ -s $D/chain1117-$L.done ]; then due="$due $L=$(cat $D/chain1117-$L.done)"; continue; fi
  rc=0; ttp detach --check $RUN/chain1117-$L.rc > /dev/null 2>&1 || rc=$?
  if [ $rc = 1 ]; then open=$((open + 1)); else gone="$gone $L(detach check $rc)"; fi
done
[ $unread -gt 0 ] || { echo "both labels read"; exit 0; }
[ -z "$due" ] || { echo "over and not read (chain ends):$due; still open: $open"; exit 0; }
[ -z "$gone" ] || { echo "chain gone with no end mark:$gone"; exit 0; }
echo "waits on the blx04 broker: $open labels open; $(tail -qn 1 $D/chain1117-s025nc.log $D/chain1117-s000nc.log 2>/dev/null | cut -c1-100 | tr '\n' ';')"; exit 1
