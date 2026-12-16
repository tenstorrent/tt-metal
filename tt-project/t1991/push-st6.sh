#!/bin/bash
# push the st6 land branch once its checks passed (head a24e689d67af)
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1991-land || exit 1
test "$(git rev-parse --short=12 HEAD)" = a24e689d67af || { echo "head moved"; exit 1; }
test "$(cat /home/smarton/fasth3/tt-metal/tt-project/state/runs/8141/checks.rc)" = 0 || { echo "checks not passed"; exit 1; }
ttp push --detach
