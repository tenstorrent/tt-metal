#!/bin/bash
# t1457: start the push of the reviewed Flash land head 297e7379abb5 to ltx-rt (ttp push only; it rebases and runs
# the checks itself). Run by a worker run, not as an on_pass_cmd: the push gate reads the lean lane's verdict from
# $TTP_RUN_DIR, and this copies the lane's file (run 5514's, unedited) there. Safe to run twice.
# Exit 0: push started (marker in /home/smarton/fasth3/data/t1457/push.marker) or a push of this head is recorded.
# 2: the land worktree is not clean or not on the reviewed head. 5: ttp push refused or printed no marker.
# 6: no $TTP_RUN_DIR. 75: GitHub ssh from blx04 still refuses.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t1457; S=/home/smarton/fasth3/data/t1457
WT=$P/tt-project/worktrees/t1456-land; TTP=$P/tt-project/harness/bin/ttp
REVIEWED=297e7379abb5fa9e4d31004895664834fcf8151a
[ -n "$TTP_RUN_DIR" ] || { echo "no \$TTP_RUN_DIR: run this from a worker run"; exit 6; }
mkdir -p $S; cd $WT || exit 2
H=$(git rev-parse HEAD)
[ "$H" = $REVIEWED ] || { echo "the land worktree is on $H, not on the reviewed head $REVIEWED: no push"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the land worktree has uncommitted changes"; exit 2; }
if [ -s $S/push.marker ]; then
  $TTP push --result "$(cat $S/push.marker)" --pushed; rc=$?
  [ $rc = 0 ] || [ $rc = 1 ] && { echo "a push of this head is already recorded ($(cat $S/push.marker), probe rc $rc)"; exit 0; }
  echo "the recorded push ended without landing (probe rc $rc): starting another"
fi
bash $D/gh-ssh.sh || exit 75
[ -e "$TTP_RUN_DIR/ponytail.json" ] || cp $D/ponytail-297e7379abb5.json "$TTP_RUN_DIR/ponytail.json" || exit 6
out=$($TTP push --detach 2>&1); rc=$?
echo "$out" | tail -12
m=$(echo "$out" | sed -n 's/^marker: //p' | tail -1)
[ $rc = 0 ] && [ -n "$m" ] || { echo "ttp push --detach rc $rc, no marker"; exit 5; }
echo "$m" > $S/push.marker.new && mv $S/push.marker.new $S/push.marker
echo "pushing $H; wait on: bash $D/push-probe.sh"
