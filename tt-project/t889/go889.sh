#!/bin/bash
# t889: wait for build889 to end, bring the landing head onto a moved ltx-rt when the move is models/tt_dit only (no
# rebuild needed), then run the chain on the exact head. Writes chain889.done on every exit.
# Exit 3: build failed or not done in 1 h. 4: rebase conflict. 5: ltx-rt moved outside models/tt_dit (rebase, rebuild, relaunch).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t889
rm -f $D/chain889.done
trap 'rc=$?; [ -e $D/chain889.done ] || echo "go:$rc" > $D/chain889.done' EXIT
for _ in $(seq 1 240); do [ -e $D/build889.done ] && break; sleep 15; done
[ "$(cat $D/build889.done 2>/dev/null)" = 0 ] || { echo "[go889] build not done after 1 h or failed: '$(cat $D/build889.done 2>/dev/null)'"; exit 3; }
echo "[go889] $(date '+%F %T %Z') build done, built commit $(cat $D/COMMIT.build)"
cd $W
if timeout 120 git fetch -q origin ltx-rt; then
  tip=$(git rev-parse FETCH_HEAD)
  if ! git merge-base --is-ancestor $tip HEAD; then
    echo "[go889] ltx-rt moved to $tip"
    git diff --quiet "$(git merge-base $tip HEAD)" $tip -- . ':!models/tt_dit' || { echo "[go889] the move touches more than models/tt_dit: rebase, rebuild, relaunch"; exit 5; }
    git rebase $tip || { git rebase --abort || true; echo "[go889] rebase conflict"; exit 4; }
  fi
else echo "[go889] fetch failed: running on the current head"; fi
[ "$(git rev-list --count FETCH_HEAD..HEAD 2>/dev/null)" = 1 ] || echo "[go889] note: head is not one commit over the fetched tip"
SNAP=$(git rev-parse HEAD | cut -c1-11); echo "[go889] head $(git rev-parse HEAD)"
rc=0; bash $D/chain889.sh $SNAP || rc=$?
exit $rc
