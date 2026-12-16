#!/bin/bash
# Task 1954: land cut A (the head of ttp/t1954-land, 69838b46eec4's code picked onto origin/ltx-rt) once its
# checks pass: ttp checks, ttp push, the landed note, the gap row. One log line a step in <data>/land.log.
# Exit 0: landed. Any other exit: the step named in the log's last line did not pass; nothing after it ran.
set -uo pipefail
L=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1954-land
H=/home/smarton/fasth3/tt-metal/tt-project/harness; Q=/home/smarton/fasth3/data/t1954
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') land: $*" | tee -a $Q/land.log; }
cd $L || exit 2
HEAD=$(git rev-parse --short=12 HEAD)
[ -z "$(git status --porcelain)" ] || { say "the land worktree is not clean"; exit 2; }
$H/bin/ttp checks --target origin/ltx-rt; c=$?
say "checks on $HEAD: exit $c"
[ $c = 0 ] || exit $c
$H/bin/ttp push; p=$?
say "push of $HEAD: exit $p"
[ $p = 0 ] || exit $p
git fetch -q origin ltx-rt
SHA=$(git log origin/ltx-rt -n 40 --format='%H %s' | grep -F "the LCM step's noise is drawn while the device computes the forward" | head -n 1 | cut -c1-12)
[ -n "$SHA" ] || { say "pushed, but the commit is not on origin/ltx-rt"; exit 3; }
say "landed $SHA"
$H/bin/ttp note "landed: [$SHA](https://github.com/tenstorrent/tt-metal/commit/$SHA) minimax_h3: the LCM step's noise is drawn while the device computes the forward (task #1954 cut A: byte-identical on 6 of 6 pairs, 0.03 s a 10 s ErosMax first + last clip, box not clean)" > /dev/null 2>&1
$H/bin/fasth3-gap-row beyond-list 0.03 $SHA 1954 >> $Q/land.log 2>&1 || say "gap row: exit $?"
exit 0
