#!/bin/bash
# next_step of task 1510: start the checks on the land head, then write the hand-off that waits on them.
set -u
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1510
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
cd "$W" || exit 1
H=$(git rev-parse HEAD)
[ "$H" = 9b31af855a61af4680374709cde9ef9da45046f4 ] || { echo "HEAD is $H, not 9b31af855a61: stop"; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo "worktree not clean: stop"; exit 2; }
"$T" checks --target origin/ltx-rt --detach || { echo "ttp checks did not start"; exit 3; }
python3 /home/smarton/fasth3/data/t1510/drv-e/handoff1510e.py checks
