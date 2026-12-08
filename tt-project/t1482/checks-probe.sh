#!/bin/bash
# t1482: retry_when of the wait on the detached `ttp checks` of the landing head and on blx04 job 148 (chain jo,
# detached in run folder 5658) on it; $1 is <run dir>/checks.rc.
# Passed checks: exit 0 only once chain jo ended (jo.done) or its driver is gone.
# Exit 0: the checks ended (passed, failed, stopped, dropped or died), or task 1476's spill proof appeared after
# they started while they still sit at blx04's load gate (coordinator, 06:18 PST 12-08: restart such a one).
# Exit 1: not yet. Read-only.
R=$(dirname "$1")
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp checks --result "$R" > /dev/null 2>&1; rc=$?
D=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1482/tt-project/t1482
WAIT="waiting on ttp checks and blx04 job 148 (chain jo) of the landing head 3d4f3384d7bf"
if [ $rc = 0 ]; then
  [ "$(cat "$R/checks.rc" 2>/dev/null)" = 0 ] || { echo "the checks of the landing head ended, rc $(cat "$R/checks.rc" 2>/dev/null)"; exit 0; }
  [ -e $D/jo.done ] && { echo "the checks passed and chain jo ended, rc $(head -c 3 $D/jo.done)"; exit 0; }
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5658/jo.rc > /dev/null 2>&1; j=$?
  [ $j = 1 ] || { echo "the checks passed; chain jo's driver ended without jo.done (detach check rc $j)"; exit 0; }
  echo "$WAIT"; exit 1
fi
[ $rc = 1 ] || { echo "ttp checks --result $R: rc $rc"; exit $rc; }
P=/home/smarton/fasth3/data/t1476/spill-proved
if [ -e $P ] && [ $P -nt "$R/checks.pid" ] && tail -1 "$R/checks.out" | grep -q "no test slots free"; then
  echo "spill proved after the checks started and they still sit at the load gate"; exit 0
fi
echo "$WAIT"; exit 1
