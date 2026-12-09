#!/bin/bash
# Task 1574: the one mechanical step once blx04's submit path carries the turn check (coordinator, 00:13 EST 12-09).
# Brings the land branch (two code commits, H1 the text rung 73728 and H2 the first-keyframe rung 75776 on it,
# worktree t1574-land) onto origin/ltx-rt's tip if that moved (and reruns the CPU test file then), makes the tree
# copies of the tip, H1 and H2, then starts chain1574b.sh detached on those exact commits.
# Exit 0: chain started, running or ended. 3: a standard-tier run must judge (rebase conflict, a failing CPU test,
# another build key, a dirty land worktree). 75: the turn check, the build or the box is not ready yet.
# Run it from a worker run of task 1574 (ttp detach needs its run folder).
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1574; WT=$P/worktrees/t1574-land; KEY=f1d42f712847
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
cd $P/.. || exit 2
pid=$(cat $D/chain1574b.pid 2>/dev/null || true)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "GO1574B chain already runs (pid $pid)"; exit 0; fi
if [ -e $D/chain1574b.done ] && [ "$(head -1 $D/chain1574b.done)" != 75 ]; then echo "GO1574B chain already ended: rc $(head -1 $D/chain1574b.done)"; exit 0; fi
[ -x $P/harness/bin/fasth3-blx04-turn ] || { echo "GO1574B TURN_CHECK_NOT_THERE: harness/bin/fasth3-blx04-turn"; exit 75; }
[ -z "$(git -C $WT status --porcelain)" ] || { echo "GO1574B the land worktree $WT is not clean"; exit 3; }
[ "$(git -C $WT rev-list --count origin/ltx-rt..HEAD)" = 2 ] || { echo "GO1574B the land branch does not hold exactly the two code commits"; exit 3; }
git -C $WT fetch -q origin ltx-rt || { echo "GO1574B fetch of origin/ltx-rt failed"; exit 75; }
REBASED=0
if [ "$(git -C $WT rev-parse origin/ltx-rt)" != "$(git -C $WT rev-parse HEAD~2)" ]; then
  git -C $WT rebase -q origin/ltx-rt >/dev/null 2>&1 || { git -C $WT rebase --abort; echo "GO1574B REBASE_CONFLICT on $(git -C $WT rev-parse origin/ltx-rt)"; exit 3; }
  REBASED=1; echo "GO1574B rebased onto $(git -C $WT rev-parse --short=12 origin/ltx-rt)"
fi
H=$(git -C $WT rev-parse HEAD); H1=$(git -C $WT rev-parse HEAD~1); BASE=$(git -C $WT rev-parse HEAD~2)
set -- $($P/harness/bin/fasth3-build --key $H | tail -1); B=$2
[ "$1" = "$KEY" ] || { echo "GO1574B BUILD_KEY_CHANGED: head $H needs build $1, run1574.sh names $KEY"; exit 3; }
[ -e "$B/.fh-build-ok" ] || { echo "GO1574B BUILD_NOT_DONE: $B"; exit 75; }
if [ $REBASED = 1 ]; then
  ( cd $WT && TT_METAL_HOME=$B PYTHONPATH=$WT:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib \
      $P/harness/bin/fasth3-cpu $PY -m pytest -q models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py -p no:cacheprovider > $D/go1574b.pytest.log 2>&1 ) \
    || { echo "GO1574B CPU_TEST_FAILED after the rebase: $(tail -1 $D/go1574b.pytest.log)"; exit 3; }
fi
timeout 50 $P/harness/bin/fasth3-box-health blx04 >/dev/null 2>&1 || { echo "GO1574B BOX_NOT_READY: fasth3-box-health blx04 fails (pause or broker)"; exit 75; }
for c in $BASE $H1 $H; do
  [ -e /home/smarton/fasth3/data/t1526/tree-${c:0:12}/COMMIT ] || bash $D/mktree1574.sh $c | tail -1
  [ -e /home/smarton/fasth3/data/t1526/tree-${c:0:12}/COMMIT ] || { echo "GO1574B tree copy of $c failed"; exit 3; }
done
echo "GO1574B tip $BASE H1 $H1 H2 $H"; echo "$BASE $H1 $H" > $D/go1574b.head
exec ttp detach chain1574b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1574/chain1574b.sh $BASE $H1 $H
