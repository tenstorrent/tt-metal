#!/bin/bash
# readafter1487r.sh <chain name>: waits for the done marker of that chain (the off-arm rerun of the second commit),
# then runs the read. Launched detached. (readafter1487q.sh with the chain's name as an argument: blx04 job 070 of
# chain p0d1487 hung at load, so the same spec ran again as chain p0e1487.)
N=${1:?chain name}; D=$(cd "$(dirname "$0")" && pwd); TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
while [ ! -e $D/$N.done ]; do sleep 30; done
echo "chain marker $(cat $D/$N.done)"; tail -2 $D/$N.log
if [ "$(cat $D/$N.done)" != 0 ]; then
  echo "the device job did not end 0: no read"
  $TTP progress report failure --key readr1487 "task 1487: the second commit's device job ($N) ended $(cat $D/$N.done): no read" || true
  exit 4
fi
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu bash $D/readp1487.sh; rc=$?
$TTP progress report result --key readr1487 "task 1487: the read of the second commit's device job ($N) ended rc $rc (device-p0c/read.txt)" || true
exit $rc
