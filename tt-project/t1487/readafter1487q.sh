#!/bin/bash
# readafter1487q.sh: waits for the done marker of the off-arm rerun (chain p0d1487), then runs the read. Launched detached.
D=$(cd "$(dirname "$0")" && pwd); TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
while [ ! -e $D/p0d1487.done ]; do sleep 30; done
echo "chain marker $(cat $D/p0d1487.done)"; tail -2 $D/p0d1487.log
if [ "$(cat $D/p0d1487.done)" != 0 ]; then
  echo "the device job did not end 0: no read"
  $TTP progress report failure --key readq1487 "task 1487: the second commit's device job ended $(cat $D/p0d1487.done): no read" || true
  exit 4
fi
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu bash $D/readp1487.sh; rc=$?
$TTP progress report result --key readq1487 "task 1487: the read of the second commit's device job ended rc $rc (device-p0c/read.txt)" || true
exit $rc
