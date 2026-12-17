#!/bin/bash
# push the fl15 land branch once its checks passed (head b583dde65f83)
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1991-land || exit 1
test "$(git rev-parse --short=12 HEAD)" = b583dde65f83 || { echo "head moved"; exit 1; }
test "$(cat /home/smarton/fasth3/tt-metal/tt-project/state/runs/8164/checks.rc)" = 0 || { echo "checks not passed"; exit 1; }
ttp push --detach
