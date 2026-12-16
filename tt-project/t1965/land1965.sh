#!/bin/bash
# Task 1965: land the head of ttp/t1965-land (the switch MINIMAX_H3_LCM_DEVICE_STEP, off by default) once its
# checks passed: ttp push, then the landed note. One log line a step in <data>/land.log.
# Exit 0: landed. Any other exit: the step named in the log's last line did not pass; nothing after it ran.
# No gap row here: the switch is off by default, so served clips do not have the saving yet.
set -uo pipefail
L=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1965-land
H=/home/smarton/fasth3/tt-metal/tt-project/harness; Q=/home/smarton/fasth3/data/t1965
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') land: $*" | tee -a $Q/land.log; }
cd $L || exit 2
HEAD=$(git rev-parse --short=12 HEAD)
[ -z "$(git status --porcelain)" ] || { say "the land worktree is not clean"; exit 2; }
$H/bin/ttp push; p=$?
say "push of $HEAD: exit $p"
[ $p = 0 ] || exit $p
git fetch -q origin ltx-rt
SHA=$(git log origin/ltx-rt -n 40 --format='%H %s' | grep -F "MINIMAX_H3_LCM_DEVICE_STEP=1 steps an untraced LCM job on the device" | head -n 1 | cut -c1-12)
[ -n "$SHA" ] || { say "pushed, but the commit is not on origin/ltx-rt"; exit 3; }
say "landed $SHA"
$H/bin/ttp note "landed: [$SHA](https://github.com/tenstorrent/tt-metal/commit/$SHA) minimax_h3: MINIMAX_H3_LCM_DEVICE_STEP=1 (off by default) steps an untraced LCM job on the device (task #1965: 0.275 s a clip on ErosMax plain fast first + last 10 s with the switch on; off is byte-identical)"
exit 0
