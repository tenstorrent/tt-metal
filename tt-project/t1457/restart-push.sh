#!/bin/bash
# t1457, model-free: start the push of the reviewed HyperFlow Flash land head again (on_pass_cmd of spill-probe.sh).
# The push of 08:25 EST 12-08 died at 09:10 EST on a harness TypeError (the harness library was updated under it)
# after it had rebased the land branch and before any check ran. It left the branch at TWIN: the same six patches
# (git range-diff: all "=") on 15bb9b9ec960. The lean lane's verdict and push.sh name the reviewed head, so the
# branch goes back to it and `ttp push` rebases again itself. Changes no file of the change.
# Exit 0: a new push runs (marker in push.marker). 7: no proof file. 2: the land worktree is not where it was left.
# 5: no new push started. Other: push.sh's exit (75: GitHub ssh refuses).
set -u
ROOT=/home/smarton/fasth3/tt-metal
W=$ROOT/tt-project/worktrees/t1456-land
S=/home/smarton/fasth3/data/t1457
RUN=$ROOT/tt-project/state/runs/5634
REVIEWED=297e7379abb5fa9e4d31004895664834fcf8151a
TWIN=71319025351c0ebe1d8ad233c79a876de65d42c1
P=/home/smarton/fasth3/data/t1476/spill-proved
[ -s $S/restart.started ] && { echo "restart-push: already started ($(cat $S/restart.started))"; exit 0; }
[ -e $P ] || { echo "restart-push: $P is not there (the wait's deadline passed): a model run judges"; exit 7; }
[ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { echo "restart-push: the land worktree has uncommitted changes"; exit 2; }
h=$(git -C $W rev-parse HEAD) || exit 2
if [ "$h" = $TWIN ]; then
  git -C $W reset -q --hard $REVIEWED || { echo "restart-push: could not put the land branch back on $REVIEWED"; exit 2; }
  h=$(git -C $W rev-parse HEAD)
fi
[ "$h" = $REVIEWED ] || { echo "restart-push: the land branch is on $h, not on the reviewed head or its rebased twin"; exit 2; }
old=$(cat $S/push.marker 2>/dev/null)
TTP_RUN_DIR=$RUN TTP_RUN_ID=5634 bash $ROOT/tt-project/t1457/push.sh; rc=$?
[ $rc = 0 ] || { echo "restart-push: push.sh exit $rc"; exit $rc; }
new=$(cat $S/push.marker 2>/dev/null)
[ -n "$new" ] && [ "$new" != "$old" ] || { echo "restart-push: push.sh started no new push (marker: $new)"; exit 5; }
echo "$new" > $S/restart.started
echo "restart-push: push started, marker $new"
