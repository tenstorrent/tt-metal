#!/bin/bash
# t1916: waits for the chain started at 14:00 PST (its try of cell lxvs is in the broker queue), then runs the chain
# again while cells are left and it stopped on a failed job (rc 6: a cold kernel cache); a cell that is not
# byte-equal (rc 9) or any other code ends it.
R=$1; D=$(cd "$(dirname "$0")" && pwd)
while [ ! -s $R/t1916-chain2.rc ]; do sleep 20; done
rc=$(cat $R/t1916-chain2.rc)
for n in 1 2 3; do
  [ "$rc" = 6 ] || break
  bash $D/chain.sh; rc=$?
done
echo "chain-sup: ends rc $rc at $(TZ=America/Los_Angeles date +%H:%M) PST"; exit $rc
