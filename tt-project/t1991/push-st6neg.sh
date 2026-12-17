#!/bin/bash
# push the test-only commit (st6 negatives) once run 8170's checks passed
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1991-land || exit 1
test "$(git rev-parse --short=12 HEAD)" = 02218692c3c6 || { echo "head moved"; exit 1; }
test "$(cat /home/smarton/fasth3/tt-metal/tt-project/state/runs/8170/checks.rc)" = 0 || { echo "checks not passed"; exit 1; }
ttp push --detach
