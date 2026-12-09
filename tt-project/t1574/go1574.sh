#!/bin/bash
# Task 1574: the one mechanical step once blx04's pause is off and the shared build is done.
# Brings the land branch (two code commits, H1 the text rung and H2 the first-keyframe rung on it, worktree
# t1574-land) onto origin/ltx-rt's tip if that moved, makes the tree copies of the base, H1 and H2, then starts
# the device chain detached on those exact commits.
# Exit 0: chain started, running or ended. 3: a standard-tier run must judge (rebase conflict, another build key,
# a dirty land worktree). 4: the shared build ended without its marker (start it as the line says, wait on its
# marker). 75: the build or the box is not ready yet.
# Run it from a worker run of task 1574 (ttp detach needs its run folder).
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1574; WT=$P/worktrees/t1574-land; KEY=f1d42f712847
cd $P/.. || exit 2
pid=$(cat $D/chain1574.pid 2>/dev/null || true)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "GO1574 chain already runs (pid $pid)"; exit 0; fi
if [ -e $D/chain1574.done ]; then echo "GO1574 chain already ended: rc $(head -1 $D/chain1574.done)"; exit 0; fi
[ -z "$(git -C $WT status --porcelain)" ] || { echo "GO1574 the land worktree $WT is not clean"; exit 3; }
[ "$(git -C $WT rev-list --count origin/ltx-rt..HEAD)" = 2 ] || { echo "GO1574 the land branch does not hold exactly the two code commits"; exit 3; }
git -C $WT fetch -q origin ltx-rt || { echo "GO1574 fetch of origin/ltx-rt failed"; exit 75; }
if [ "$(git -C $WT rev-parse origin/ltx-rt)" != "$(git -C $WT rev-parse HEAD~2)" ]; then
  git -C $WT rebase -q origin/ltx-rt >/dev/null 2>&1 || { git -C $WT rebase --abort; echo "GO1574 REBASE_CONFLICT on $(git -C $WT rev-parse origin/ltx-rt)"; exit 3; }
  echo "GO1574 rebased onto $(git -C $WT rev-parse --short=12 origin/ltx-rt)"
fi
H=$(git -C $WT rev-parse HEAD); H1=$(git -C $WT rev-parse HEAD~1); BASE=$(git -C $WT rev-parse HEAD~2)
set -- $($P/harness/bin/fasth3-build --key $H | tail -1); B=$2
[ "$1" = "$KEY" ] || { echo "GO1574 BUILD_KEY_CHANGED: head $H needs build $1, run1574.sh names $KEY"; exit 3; }
if [ ! -e "$B/.fh-build-ok" ]; then
  flock -n $B.lock true 2>/dev/null || { echo "GO1574 BUILD_NOT_DONE: $B"; exit 75; }
  echo "GO1574 BUILD_ENDED_WITHOUT_MARKER: start it with: ttp detach build1574 --cores 8 -- tt-project/harness/bin/fasth3-build --tree $H"; exit 4
fi
timeout 50 $P/harness/bin/fasth3-box-health blx04 >/dev/null 2>&1 || { echo "GO1574 BOX_NOT_READY: fasth3-box-health blx04 fails (pause or broker)"; exit 75; }
for c in $BASE $H1 $H; do
  [ -e /home/smarton/fasth3/data/t1526/tree-${c:0:12}/COMMIT ] || bash $D/mktree1574.sh $c | tail -1
  [ -e /home/smarton/fasth3/data/t1526/tree-${c:0:12}/COMMIT ] || { echo "GO1574 tree copy of $c failed"; exit 3; }
done
echo "GO1574 base $BASE H1 $H1 H2 $H"; echo "$BASE $H1 $H" > $D/go1574.head
exec ttp detach chain1574 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1574/chain1574.sh $BASE $H1 $H
