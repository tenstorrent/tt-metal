#!/bin/bash
# t1482, cell fast-landing: one step of a worker run (needs $TTP_RUN_DIR) while `ttp checks` of the landing head
# (LAND.sha) is the gate of `ttp push`. Reads the checks' state (their run dir is in checks.run) and does what
# follows: passed -> next1482.sh (starts the push) and the waiting hand-off on the push; still running or parked ->
# the waiting hand-off on them; stopped, dropped or died (they say nothing) -> starts them again, at most 3 times;
# parked at blx04's load gate since before task 1476's spill proof -> stops them (my own pid) and starts them again.
# It writes $TTP_RUN_DIR/result.json itself. Last line: HANDOFF <what was written>, or JUDGE <what to read>: a
# failed check is judged by a standard run (on the other host: change no code, note the test ids, ttp notify normal).
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t1482; D=$W/tt-project/t1482; S=/home/smarton/fasth3/data/t1482
LAND=$P/tt-project/worktrees/t1482-land; TTP=$P/tt-project/harness/bin/ttp; PY=/usr/bin/python3
[ -n "$TTP_RUN_DIR" ] && [ -d "$TTP_RUN_DIR" ] || { echo "JUDGE no TTP_RUN_DIR: run this in a worker run"; exit 2; }
HEAD=$(head -c 40 $D/LAND.sha)
R=$(cat $S/checks.run 2>/dev/null)

start() {
  n=$(cat $S/checks.starts 2>/dev/null || echo 0)
  [ "$n" -lt 3 ] || { echo "JUDGE the checks were started $n times and never ran to an end: read $R/checks.out"; exit 7; }
  [ "$(git -C $LAND rev-parse HEAD)" = "$HEAD" ] && [ -z "$(git -C $LAND status --porcelain)" ] \
    || { echo "JUDGE the land worktree is not clean on $HEAD"; exit 2; }
  (cd $LAND && $TTP checks --target origin/ltx-rt --detach) > "$TTP_RUN_DIR/checks-start.out" 2>&1 \
    || { tail -5 "$TTP_RUN_DIR/checks-start.out" | cut -c1-300; echo "JUDGE ttp checks --detach did not start"; exit 4; }
  echo "$TTP_RUN_DIR" > $S/checks.run.new && mv $S/checks.run.new $S/checks.run
  echo $((n + 1)) > $S/checks.starts
  echo "ttp checks of ${HEAD:0:12} started again in $TTP_RUN_DIR"
  $PY $D/wait_handoff.py checks "$TTP_RUN_DIR" && echo "HANDOFF waiting on the checks" && exit 0
  echo "JUDGE wait_handoff.py failed"; exit 8
}

[ -n "$R" ] && [ -e "$R/checks.pid" ] || start
$TTP checks --result "$R" > /dev/null 2>&1; rc=$?
if [ $rc = 1 ]; then
  PROOF=/home/smarton/fasth3/data/t1476/spill-proved
  if [ -e $PROOF ] && [ $PROOF -nt "$R/checks.pid" ] && tail -1 "$R/checks.out" | grep -q "no test slots free"; then
    pid=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['pid'])" "$R/checks.pid")
    if grep -qa "ttp" /proc/$pid/cmdline 2>/dev/null && grep -qa "checks" /proc/$pid/cmdline; then
      kill -TERM "$pid"
      for i in 1 2 3 4 5 6; do [ -d /proc/$pid ] || break; sleep 5; done
      echo "stopped my parked ttp checks (pid $pid): the spill proof is newer than its start"
    fi
    start
  fi
  echo "the checks of ${HEAD:0:12} still run or wait for a slot ($R)"
  $PY $D/wait_handoff.py checks "$R" && echo "HANDOFF waiting on the checks" && exit 0
  echo "JUDGE wait_handoff.py failed"; exit 8
fi
[ $rc = 0 ] || { echo "JUDGE ttp checks --result $R: rc $rc"; exit 9; }
crc=$(cat "$R/checks.rc" 2>/dev/null)
if [ "$crc" = 0 ]; then
  if [ ! -e $D/jo.done ]; then
    $TTP detach --check $P/tt-project/state/runs/5658/jo.rc > /dev/null 2>&1; j=$?
    [ $j = 1 ] || { tail -5 $D/jo.log 2>/dev/null | cut -c1-300; echo "JUDGE chain jo's driver ended without jo.done (detach check rc $j): read $D/jo.log and $D/jo.state"; exit 5; }
    echo "the checks of ${HEAD:0:12} passed; blx04 job 148 (chain jo) on it has not ended"
    $PY $D/wait_handoff.py checks "$R" && echo "HANDOFF waiting on chain jo" && exit 0
    echo "JUDGE wait_handoff.py failed"; exit 8
  fi
  bash $D/next1482.sh; n=$?
  [ $n = 0 ] || { echo "JUDGE next1482.sh rc $n (3: chain jo or the compare failed, read $S/rebase.out and $D/jo.results before any push; 75: GitHub ssh down; 2: a gate of ttp push, read its message above)"; exit 5; }
  $PY $D/wait_handoff.py push && echo "HANDOFF waiting on the push" && exit 0
  echo "JUDGE wait_handoff.py failed"; exit 8
fi
# Ended without a pass. Stopped, dropped or died checks say nothing about the commit: run them again.
if tail -5 "$R/checks.out" | grep -q "stopped before they finished\|dropped from the checks queue\|checks --detach. again"; then start; fi
tail -15 "$R/checks.out" | cut -c1-300
echo "JUDGE the checks ended with rc $crc: read the failing check in $R/checks.out and the base line of $R/checks.log"
exit 6
