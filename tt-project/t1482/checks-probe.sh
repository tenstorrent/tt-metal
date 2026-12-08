#!/bin/bash
# t1482: retry_when of the wait on the detached `ttp checks` of the landing head; $1 is <run dir>/checks.rc.
# Exit 0: the checks ended (passed, failed, stopped, dropped or died), or task 1476's spill proof appeared after
# they started while they still sit at blx04's load gate (coordinator, 06:18 PST 12-08: restart such a one).
# Exit 1: not yet. Read-only.
R=$(dirname "$1")
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp checks --result "$R" > /dev/null 2>&1; rc=$?
[ $rc = 0 ] && { echo "the checks of the landing head ended, rc $(cat "$R/checks.rc" 2>/dev/null)"; exit 0; }
[ $rc = 1 ] || { echo "ttp checks --result $R: rc $rc"; exit $rc; }
P=/home/smarton/fasth3/data/t1476/spill-proved
if [ -e $P ] && [ $P -nt "$R/checks.pid" ] && tail -1 "$R/checks.out" | grep -q "no test slots free"; then
  echo "spill proved after the checks started and they still sit at the load gate"; exit 0
fi
echo "waiting on ttp checks of the landing head 7e2d14559ea1"; exit 1
