#!/bin/bash
# t744: publish the reviewed landing head on ltx-rt once GitHub ssh works again. It pushes only while ltx-rt's tip is
# the commit the e2e-checked head sits on: `ttp push` would rebase onto a moved tip, and a rebased head has no e2e.
# Exit 0: the push started (its marker and retry_when lines are printed) or ltx-rt already has the head.
# 3: ltx-rt moved (rebase and a new e2e come first). 75: GitHub ssh still fails. 2: the worktree is not at the head.
set -o pipefail
WT=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t731
HEAD_SHA=f4651b300963c0528e14bceaed4a00034667ed1d; BASE=e6de7f07de245f7d989cf8791633c572f1e4787b
cd $WT || exit 2
[ "$(git rev-parse HEAD)" = $HEAD_SHA ] || { echo "worktree head is $(git rev-parse HEAD), not $HEAD_SHA"; exit 2; }
timeout 120 git fetch origin ltx-rt 2>&1 | tail -2 || { echo "fetch failed: GitHub ssh"; exit 75; }
tip=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor $HEAD_SHA $tip && { echo "already on ltx-rt: $tip contains $HEAD_SHA"; exit 0; }
[ "$tip" = $BASE ] || { echo "ltx-rt moved to $tip: rebase and rerun the e2e before any push"; exit 3; }
ttp push --detach
