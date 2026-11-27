#!/bin/bash
# t856: publish the reviewed landing head on ltx-rt, fast-forward only. It pushes only while ltx-rt's tip is the
# commit the e2e-checked head sits on: `ttp push` would rebase onto a moved tip, and a rebased head has no e2e.
# Run by a worker run once chain856 ended with exit 0, not as an on_pass_cmd: the push gate reads the ponytail lane verdict
# from $TTP_RUN_DIR, which an on_pass_cmd does not have. This copies the lane verdict of this head (ponytail.json here,
# unedited) into the run folder first. Safe to run twice (a recorded push is not started again).
# Exit 0: the push started (its marker is saved in push.marker for pushed856.sh) or ltx-rt already has the head.
# 3: ltx-rt moved (rebase, and a new e2e unless the new commits miss the H3 path, come first).
# 75: GitHub ssh fails. 2: the worktree is not at the head. 4: e2e.verdict does not start with "PASS <head>".
# 5: ttp push refused or printed no marker. 6: no $TTP_RUN_DIR.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t856; WT=$P/tt-project/worktrees/t848; TTP=$P/tt-project/harness/bin/ttp
HEAD_SHA=3f6678aa7edfa52e92c6cf85cb1bfc0150b96b29; BASE=aedc35557784238aa69aff8a268a50590595d18d
cd $WT || exit 2
[ -n "$TTP_RUN_DIR" ] || { echo "no \$TTP_RUN_DIR: run this from a worker run"; exit 6; }
[ -e "$TTP_RUN_DIR/ponytail.json" ] || cp $D/ponytail.json "$TTP_RUN_DIR/ponytail.json" || exit 6
V=$D/e2e.verdict
head -1 "$V" 2>/dev/null | grep -q "^PASS $HEAD_SHA" || { echo "no e2e pass recorded for $HEAD_SHA in $V: $(head -1 "$V" 2>/dev/null | cut -c1-300)"; exit 4; }
[ "$(git rev-parse HEAD)" = $HEAD_SHA ] || { echo "worktree head is $(git rev-parse HEAD), not $HEAD_SHA"; exit 2; }
if [ -s $D/push.marker ]; then
  $TTP push --result "$(cat $D/push.marker)" --pushed; rc=$?
  [ $rc = 0 ] || [ $rc = 1 ] && { echo "a push of this head is already recorded ($(cat $D/push.marker), probe rc $rc)"; exit 0; }
  echo "the recorded push ended without landing (probe rc $rc): starting another"
fi
timeout 120 git fetch origin ltx-rt 2>&1 | tail -2 || { echo "fetch failed: GitHub ssh"; exit 75; }
tip=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor $HEAD_SHA $tip && { echo "already on ltx-rt: $tip contains $HEAD_SHA"; echo "$tip" > $D/push.already; exit 0; }
[ "$tip" = $BASE ] || { echo "ltx-rt moved to $tip (the e2e ran on $BASE): rebase, and rerun the e2e if the new commits touch the H3 path"; exit 3; }
out=$($TTP push --detach 2>&1); rc=$?
echo "$out" | tail -8
m=$(echo "$out" | sed -n 's/^marker: //p' | tail -1)
[ $rc = 0 ] && [ -n "$m" ] || { echo "ttp push --detach rc $rc, no marker"; exit 5; }
echo "$m" > $D/push.marker.new && mv $D/push.marker.new $D/push.marker
