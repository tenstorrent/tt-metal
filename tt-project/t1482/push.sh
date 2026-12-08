#!/bin/bash
# t1482: start the push of the landing commit fa1194d1e2ca (colour mode const for the ErosMax fast stream cell)
# to ltx-rt (ttp push only; it rebases and runs the checks itself). Run by a worker run, not as an on_pass_cmd:
# the push gate reads the lean lane's verdict from $TTP_RUN_DIR, and this copies the lane's file (run 5533's,
# unedited) there. Safe to run twice.
# SKIP names one pre-commit hook, the one the commit itself was made under: it fails on ltx-rt's own
# models/tt_dit/tools/diffvae_bench.py:756, an LTX file this task does not touch. It skips none of ttp push's checks.
# Exit 0: push started (marker in /home/smarton/fasth3/data/t1482/push.marker) or a push of this head is recorded.
# 2: the land worktree is not clean or not on the tested head. 5: ttp push refused or printed no marker.
# 6: no $TTP_RUN_DIR. 75: GitHub ssh from blx04 still refuses.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/worktrees/t1482/tt-project/t1482; S=/home/smarton/fasth3/data/t1482
WT=$P/tt-project/worktrees/t1482-land; TTP=$P/tt-project/harness/bin/ttp
TESTED=fa1194d1e2ca39bfb6d9d1f4c8fa1359a9c4a7cf
[ -n "$TTP_RUN_DIR" ] || { echo "no \$TTP_RUN_DIR: run this from a worker run"; exit 6; }
mkdir -p $S; cd $WT || exit 2
H=$(git rev-parse HEAD)
[ "$H" = $TESTED ] || { echo "the land worktree is on $H, not on the tested head $TESTED: no push"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the land worktree has uncommitted changes"; exit 2; }
if [ -s $S/push.marker ]; then
  $TTP push --result "$(cat $S/push.marker)" --pushed; rc=$?
  if [ $rc = 0 ] || [ $rc = 1 ]; then
    echo "a push of this head is already recorded ($(cat $S/push.marker), probe rc $rc)"; exit 0
  fi
  echo "the recorded push ended without landing (probe rc $rc): starting another"
fi
bash $D/gh-ssh.sh || exit 75
[ -e "$TTP_RUN_DIR/ponytail.json" ] || cp $D/ponytail-fa1194d1e2ca.json "$TTP_RUN_DIR/ponytail.json" || exit 6
out=$(SKIP=check-models-do-not-import-tests $TTP push --detach 2>&1); rc=$?
echo "$out" | tail -12
m=$(echo "$out" | sed -n 's/^marker: //p' | tail -1)
[ $rc = 0 ] && [ -n "$m" ] || { echo "ttp push --detach rc $rc, no marker"; exit 5; }
# ttp prints the marker relative to the project root: keep it absolute, the probes run from other folders.
case "$m" in /*) ;; *) if [ -f "$P/$m" ]; then m=$P/$m; else m=$WT/$m; fi;; esac
[ -f "$m" ] || { echo "no push record at $m"; exit 5; }
echo "$m" > $S/push.marker.new && mv $S/push.marker.new $S/push.marker
echo "pushing $H; wait on: bash $D/push-probe.sh"
