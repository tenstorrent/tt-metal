#!/bin/bash
# push1487.sh 1|2: start the push to ltx-rt of task 1487's first commit (1: land head 15bb9b9ec960, the per-clip ramp
# trim) or second commit (2: head e1004b93bcb6, the picture gain, form p0c), with `ttp push --detach` only (it rebases
# and runs the checks itself). Run by a worker run: the push gate reads $TTP_RUN_DIR. Safe to run twice.
# 2 is refused until the first commit's subject is on origin/ltx-rt.
# Exit 0: push started (marker in push<N>.marker beside this script) or a push of this head is recorded.
# 2: the worktree is not clean or not on the reviewed head. 4: (2 only) the first commit is not on origin/ltx-rt.
# 5: ttp push refused or printed no marker. 6: no $TTP_RUN_DIR. 75: GitHub from blx04 still refuses.
set -o pipefail
N=$1; D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; TTP=$P/tt-project/harness/bin/ttp
case "$N" in
  1) WT=$P/tt-project/worktrees/t1487-land; REVIEWED=15bb9b9ec9601964cb74102a7e5b4be672dc876e;;
  2) WT=$P/tt-project/worktrees/t1487-p0c; REVIEWED=e1004b93bcb6bb60cd945812fe8f9bcea51da18b;;
  *) echo "usage: push1487.sh 1|2"; exit 2;;
esac
[ -n "$TTP_RUN_DIR" ] || { echo "no \$TTP_RUN_DIR: run this from a worker run"; exit 6; }
cd $WT || exit 2
H=$(git rev-parse HEAD)
[ "$H" = $REVIEWED ] || { echo "the worktree is on $H, not on the reviewed head $REVIEWED: no push"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the worktree has uncommitted changes"; exit 2; }
M=$D/push$N.marker
if [ -s $M ]; then
  $TTP push --result "$(cat $M)" --pushed; rc=$?
  [ $rc = 0 ] || [ $rc = 1 ] && { echo "a push of this head is already recorded ($(cat $M), probe rc $rc)"; exit 0; }
  echo "the recorded push ended without landing (probe rc $rc): starting another"
fi
bash $D/gh1487.sh || exit 75
if [ "$N" = 2 ]; then
  git fetch -q origin ltx-rt || exit 75
  # no grep -q here: it ends at the first match, git log then dies of SIGPIPE and pipefail calls that a miss (run 5601)
  git log origin/ltx-rt -200 --format=%s | grep -Fx "$(git log -1 --format=%s 15bb9b9ec9601964cb74102a7e5b4be672dc876e)" >/dev/null \
    || { echo "the first commit is not on origin/ltx-rt yet: no push of the second"; exit 4; }
fi
# always this head's verdict: one run may start both pushes, and push 1's file must not stand for push 2 (run 5601)
grep -q "${REVIEWED:0:12}" "$TTP_RUN_DIR/ponytail.json" 2>/dev/null || cp $D/ponytail-${REVIEWED:0:12}.json "$TTP_RUN_DIR/ponytail.json" || exit 6
out=$($TTP push --detach 2>&1); rc=$?
echo "$out" | tail -12
m=$(echo "$out" | sed -n 's/^marker: //p' | tail -1)
[ $rc = 0 ] && [ -n "$m" ] || { echo "ttp push --detach rc $rc, no marker"; exit 5; }
echo "$m" > $M.new && mv $M.new $M
echo "pushing $H; wait on: bash $D/pushed1487.sh $N"
