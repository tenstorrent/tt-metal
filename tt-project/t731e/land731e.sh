#!/bin/bash
# t731 landing step, run inside a #731 run from its worktree's project root: pushes the stacked head in COMMIT (the
# 8-thread cap under the LoFi default) to ltx-rt only when chain731e.sh ended 0 on that exact head.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t731e; wt=$P/tt-project/worktrees/t731
[ "$(cat $D/chain731e.done 2>/dev/null)" = 0 ] || { echo "land731e: NOT PUSHED: chain731e ended $(cat $D/chain731e.done 2>/dev/null || echo unfinished): $(tail -2 $D/chain731e.results | tr '\n' ' ' | cut -c1-300)"; exit 3; }
[ "$(git -C $wt rev-parse HEAD)" = "$(cat $D/COMMIT)" ] || { echo "land731e: NOT PUSHED: worktree head is not $(cat $D/COMMIT)"; exit 2; }
cd $wt && ttp push --detach --land
