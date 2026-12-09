#!/bin/bash
# Task 1573: the one mechanical step once blx04's pause is off and the shared build is done.
# Brings the land branch (code commit only, worktree t1573-land) onto origin/ltx-rt's tip if that moved, makes
# the tree copy of the head, then starts the device chain detached on that exact head.
# Exit 0: chain started, running or ended. 3: a standard-tier run must judge (rebase conflict, another build key,
# a dirty land worktree). 4: the shared build ended without its marker (start it as the line says, wait on its
# marker). 75: the build or the box is not ready yet.
# Run it from a worker run of task 1573 (ttp detach needs its run folder).
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1573; WT=$P/worktrees/t1573-land; KEY=f1d42f712847
cd $P/.. || exit 2
pid=$(cat $D/chain1573.pid 2>/dev/null || true)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "GO1573 chain already runs (pid $pid)"; exit 0; fi
if [ -e $D/chain1573.done ]; then echo "GO1573 chain already ended: rc $(head -1 $D/chain1573.done)"; exit 0; fi
[ -z "$(git -C $WT status --porcelain)" ] || { echo "GO1573 the land worktree $WT is not clean"; exit 3; }
[ "$(git -C $WT rev-list --count origin/ltx-rt..HEAD)" = 1 ] || { echo "GO1573 the land branch holds more than the one code commit"; exit 3; }
git -C $WT fetch -q origin ltx-rt || { echo "GO1573 fetch of origin/ltx-rt failed"; exit 75; }
if [ "$(git -C $WT rev-parse origin/ltx-rt)" != "$(git -C $WT rev-parse HEAD^)" ]; then
  git -C $WT rebase -q origin/ltx-rt >/dev/null 2>&1 || { git -C $WT rebase --abort; echo "GO1573 REBASE_CONFLICT on $(git -C $WT rev-parse origin/ltx-rt)"; exit 3; }
  echo "GO1573 rebased onto $(git -C $WT rev-parse --short=12 origin/ltx-rt)"
fi
H=$(git -C $WT rev-parse HEAD)
set -- $($P/harness/bin/fasth3-build --key $H | tail -1); B=$2
[ "$1" = "$KEY" ] || { echo "GO1573 BUILD_KEY_CHANGED: head $H needs build $1, run1573.sh names $KEY"; exit 3; }
if [ ! -e "$B/.fh-build-ok" ]; then
  flock -n $B.lock true 2>/dev/null || { echo "GO1573 BUILD_NOT_DONE: $B"; exit 75; }
  echo "GO1573 BUILD_ENDED_WITHOUT_MARKER: start it with: ttp detach build1573 --cores 8 -- tt-project/harness/bin/fasth3-build --tree $H"; exit 4
fi
timeout 50 $P/harness/bin/fasth3-box-health blx04 >/dev/null 2>&1 || { echo "GO1573 BOX_NOT_READY: fasth3-box-health blx04 fails (pause or broker)"; exit 75; }
[ -e /home/smarton/fasth3/data/t1526/tree-${H:0:12}/COMMIT ] || bash $P/t1526/mktree1526.sh $H | tail -1 || { echo "GO1573 tree copy of $H failed"; exit 3; }
echo "GO1573 head $H"; echo $H > $D/go1573.head
exec ttp detach chain1573 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1573/chain1573.sh $H
