#!/bin/bash
# push the fl10p4 land branch once its checks passed (head 1fc7ecd1a7bc)
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1991-land || exit 1
test "$(git rev-parse --short=12 HEAD)" = 1fc7ecd1a7bc || { echo "head moved"; exit 1; }
test "$(cat /home/smarton/fasth3/tt-metal/tt-project/state/runs/8118/checks.rc)" = 0 || { echo "checks not passed"; exit 1; }
ttp push --detach
