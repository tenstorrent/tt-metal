#!/bin/bash
# t1482: start the push of the landing commit 3d4f3384d7bf (colour mode const for the ErosMax fast stream cell)
# to ltx-rt (ttp push only; it rebases and runs the checks itself). It is the commit fa1194d1e2ca (blx04 jobs 012
# and 015, the lean lane's pass in ponytail-fa1194d1e2ca.json) rebased by hand, clean and with the same patch id,
# onto task 1487's 15bb9b9ec960 (7e2d14559ea1, blx04 job 111), then, after that push's rebase conflict, onto ltx-rt
# 74111facfc6f with one side-by-side hunk; blx04 job 148 ran on it, and the push starts only after comparerebase2_1482.py
# passed on that job's clips (rebase.pass holds the head). 174 added lines: under the 400 of the size check.
# Run by a worker run. Safe to run twice.
# SKIP names one pre-commit hook, the one the commit itself was made under: it fails on ltx-rt's own
# models/tt_dit/tools/diffvae_bench.py:756, an LTX file this task does not touch. It skips none of ttp push's checks.
# Exit 0: push started (marker in /home/smarton/fasth3/data/t1482/push.marker) or a push of this head is recorded.
# 2: the land worktree is not clean, not on the tested head, or the job's compare has not passed on it.
# 5: ttp push refused or printed no marker. 6: no $TTP_RUN_DIR. 75: GitHub ssh from blx04 still refuses.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/worktrees/t1482/tt-project/t1482; S=/home/smarton/fasth3/data/t1482
WT=$P/tt-project/worktrees/t1482-land; TTP=$P/tt-project/harness/bin/ttp
TESTED=3d4f3384d7bf4431e6dc62d26c05b6cd48e325a1
[ -n "$TTP_RUN_DIR" ] || { echo "no \$TTP_RUN_DIR: run this from a worker run"; exit 6; }
mkdir -p $S; cd $WT || exit 2
H=$(git rev-parse HEAD)
[ "$H" = $TESTED ] || { echo "the land worktree is on $H, not on the tested head $TESTED: no push"; exit 2; }
[ "$(head -c 40 $S/rebase.pass 2>/dev/null)" = $TESTED ] || { echo "no pass of comparerebase2_1482.py on $TESTED ($S/rebase.pass): no push"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the land worktree has uncommitted changes"; exit 2; }
if [ -s $S/push.marker ]; then
  $TTP push --result "$(cat $S/push.marker)" --pushed; rc=$?
  if [ $rc = 0 ] || [ $rc = 1 ]; then
    echo "a push of this head is already recorded ($(cat $S/push.marker), probe rc $rc)"; exit 0
  fi
  echo "the recorded push ended without landing (probe rc $rc): starting another"
fi
bash $D/gh-ssh.sh || exit 75
# The lean lane's verdict on this exact head (run 5658, pass, no finding), for a later run's folder.
[ -e "$TTP_RUN_DIR/ponytail.json" ] || cp $D/ponytail-${TESTED:0:12}.json "$TTP_RUN_DIR/ponytail.json"
out=$(SKIP=check-models-do-not-import-tests $TTP push --detach 2>&1); rc=$?
echo "$out" | tail -12
m=$(echo "$out" | sed -n 's/^marker: //p' | tail -1)
[ $rc = 0 ] && [ -n "$m" ] || { echo "ttp push --detach rc $rc, no marker"; exit 5; }
# ttp prints the marker relative to the project root: keep it absolute, the probes run from other folders.
case "$m" in /*) ;; *) if [ -f "$P/$m" ]; then m=$P/$m; else m=$WT/$m; fi;; esac
[ -f "$m" ] || { echo "no push record at $m"; exit 5; }
echo "$m" > $S/push.marker.new && mv $S/push.marker.new $S/push.marker
echo "pushing $H; wait on: bash $D/push-probe.sh"
